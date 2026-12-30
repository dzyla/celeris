# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris command line: RELION particles.star in, classes + aligned particles.star out."""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # cuda:i == nvidia-smi index i (NVIDIA)

import numpy as np
import pandas as pd

from .engine import Classifier2D, Params, speed_preset
from .maputil import write_mrc
from .sources import load_particles, open_source  # noqa: F401  (load_particles re-exported for scripts)
from .plots import gallery, stats
from .star import write_star

# internal model: particle = shift_t(rot_psi(class)), psi counter-clockwise in (x=col, y=row).
# RELION: psi_relion = -psi, origin = -t (verified by rebuilding RELION Class2D averages).
# cryoSPARC alignments2D: pose = CS_POSE_SIGN * psi [rad], shift = CS_SHIFT_SIGN * t [px]
# (verified by rebuilding cryoSPARC 2D class averages, see README).
CS_POSE_SIGN = -1.0
CS_SHIFT_SIGN = -1.0


def write_outputs(outdir, clf: Classifier2D, src, in_path, particles: str = "slim"):
    """particles: 'slim' (cryoSPARC: uid + alignments only, linked to the input metadata; RELION: star),
    'full' (complete .cs copy + particles.star), 'none' (classes and statistics only)."""
    os.makedirs(outdir, exist_ok=True)
    is_cs = getattr(src, "kind", "") == "cryosparc"
    K = clf.p.n_classes
    imgs = clf.class_images()
    apix_out = clf.box_a / clf.bmax
    write_mrc(os.path.join(outdir, "classes.mrcs"), imgs, apix_out)

    cls = clf.cls.numpy()
    pops = np.bincount(cls, minlength=K)
    if particles == "full" or (particles == "slim" and not is_cs):
        write_relion_particles(outdir, clf, src)
    _write_rest(outdir, clf, src, in_path, imgs, pops, cls, apix_out, K, particles, is_cs)


def snapshot(clf, idx=None) -> dict:
    """Per-particle alignment state for particles idx (default: all)."""
    idx = np.arange(clf.N) if idx is None else np.asarray(idx)
    half = clf._half(idx) if hasattr(clf, "_half") else idx % 2      # the engine's half sets (by filament for segments)
    return dict(idx=idx, cls=clf.cls.numpy()[idx].copy(), psi=clf.psi.numpy()[idx].copy(),
                offsets=clf.offsets.numpy()[idx].copy(), maxprob=clf.maxprob.numpy()[idx].copy(),
                nsig=clf.nsig.numpy()[idx].copy(), loglik=clf.loglik.numpy()[idx].copy(),
                half=np.asarray(half, np.int64) % 2)


def write_relion_particles(outdir, clf, src, st=None, name="particles"):
    st = st or snapshot(clf)
    if getattr(src, "mixed_sign", False) and not getattr(src, "_mixed_sign_said", False):
        src._mixed_sign_said = True       # (sources.CryosparcSource: rows of the other sign negated as read, not on disk)
        print("[out] the particles have both contrast signs (cryoSPARC blob/sign): the STAR file names the original "
              "images, whose rows of the other sign keep their own contrast; import the file with ImportParticles to "
              "write stacks of one contrast")
    df = src.parts.iloc[st["idx"]].reset_index(drop=True)
    df["rlnClassNumber"] = (st["cls"] + 1).astype(int)
    # internal model: particle = shift_t(rot_psi(class)); RELION aligns by translating the image
    # by +origin and its projector convention gives psi_relion = -psi (validated, see README)
    df["rlnAnglePsi"] = (-st["psi"] + 180.0) % 360.0 - 180.0
    # an input from a 3D refinement has its rlnAngleRot / Tilt: beside the new in-plane angle and shifts they are no
    # pose of anything, and a reader took the three for 3D poses (sources.RelionSource.poses: a 2D classification's
    # star has rot = tilt = 0, as RELION's Class2D writes it)
    for c in ("rlnAngleRot", "rlnAngleTilt"):
        if c in df:
            df[c] = 0.0
    df["rlnOriginXAngst"] = -st["offsets"][:, 0]
    df["rlnOriginYAngst"] = -st["offsets"][:, 1]
    # a RELION 3.0 input's own shifts (rlnOriginX / Y, pixels) are not these: left in, a reader that takes a file
    # without an optics table as 3.0 pairs the new angle with the old shift. They are written again from the new
    # shifts (a 3.0 reader knows no rlnOriginXAngst); without a pixel size they are left out
    apix = float(getattr(src, "apix", 0) or 0)
    for ax in ("X", "Y"):
        if f"rlnOrigin{ax}" in df and apix > 0:
            df[f"rlnOrigin{ax}"] = df[f"rlnOrigin{ax}Angst"] / apix
    df = df.drop(columns=[c for c in ("rlnOriginX", "rlnOriginY", "rlnOriginZ") if c in df and (c[-1] == "Z" or apix <= 0)])
    df["rlnMaxValueProbDistribution"] = st["maxprob"]
    df["rlnNrOfSignificantSamples"] = st["nsig"].astype(int)
    df["rlnLogLikeliContribution"] = st["loglik"]
    from .particlestore import image_names_as_mrc, is_compact
    if "rlnImageName" in df and any(is_compact(f) for f in getattr(src, "file_list", ())):   # compact stacks: RELION
        df["rlnImageName"] = image_names_as_mrc(df["rlnImageName"], os.path.join(outdir, "stacks_mrc"),   # reads MRC
                                                getattr(src, "root", ""))
    if "rlnImageName" in df:                    # a .mrc stack (cryoSPARC's, read in place) as n@file.mrc:mrcs
        from .star import relion_stack_names
        df["rlnImageName"] = relion_stack_names(df["rlnImageName"])
    out_blocks = {k: v for k, v in src.blocks.items() if k != "particles"}
    out_blocks["particles"] = df
    write_star(os.path.join(outdir, f"{name}.star"), out_blocks)


def _write_rest(outdir, clf, src, in_path, imgs, pops, cls, apix_out, K, particles, is_cs):
    model = pd.DataFrame({
        "rlnReferenceImage": [f"{k + 1:06d}@{os.path.join(outdir, 'classes.mrcs')}" for k in range(K)],
        "rlnClassDistribution": pops / pops.sum(),
        "rlnClassParticles": pops.astype(int),
        # RELION's rlnAccuracyRotations is an estimated angular accuracy, not the search step: not written. The class
        # resolution is RELION's rlnEstimatedResolution by its rule (engine.class_resolution)
        "rlnEstimatedResolution": np.asarray(clf.class_res, np.float64),
    })
    write_star(os.path.join(outdir, "model.star"), {"model_classes": model})
    with open(os.path.join(outdir, "history.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(input=in_path, params=vars(clf.p), total_time=clf.total_time, history=clf.history), fh, indent=1)
    conf = np.bincount(cls, weights=clf.maxprob.numpy(), minlength=K) / np.maximum(pops, 1)
    gallery(os.path.join(outdir, "classes.png"), imgs, pops, apix_out, conf,
            title=f"Celeris · {os.path.basename(os.path.abspath(outdir))}")
    stats(os.path.join(outdir, "stats.png"), clf.history, pops, conf,
          title=f"{os.path.basename(os.path.abspath(outdir))}: {clf.N} particles, K={K}, "
                f"{clf.total_time:.0f} s on {len(clf.devs)} GPU(s)")
    pd.DataFrame({"class": np.arange(1, K + 1), "particles": pops, "fraction": pops / pops.sum(),
                  "mean_max_posterior": conf, "resolution_A": clf.class_res.numpy()}).to_csv(
        os.path.join(outdir, "class_stats.csv"), index=False)
    if is_cs:
        write_cryosparc(outdir, clf, src, imgs, apix_out, particles)


_A2D = [("alignments2D/split", "<u4"), ("alignments2D/shift", "<f4", (2,)), ("alignments2D/pose", "<f4"),
        ("alignments2D/psize_A", "<f4"), ("alignments2D/error", "<f4"), ("alignments2D/error_min", "<f4"),
        ("alignments2D/resid_pow", "<f4"), ("alignments2D/slice_pow", "<f4"), ("alignments2D/image_pow", "<f4"),
        ("alignments2D/cross_cor", "<f4"), ("alignments2D/alpha", "<f4"), ("alignments2D/alpha_min", "<f4"),
        ("alignments2D/weight", "<f4"), ("alignments2D/pose_ess", "<f4"), ("alignments2D/shift_ess", "<f4"),
        ("alignments2D/class_posterior", "<f4"), ("alignments2D/class", "<u4"), ("alignments2D/class_ess", "<f4")]


def _write_csg(path, name, title, gtype, links, n):
    """links: {result group: metafile path (relative to the .csg, or absolute)}"""
    import datetime
    lines = [f"created: {datetime.datetime.now(datetime.timezone.utc)}", "group:",
             f"  description: {title} (Celeris)", f"  name: {name}", f"  title: {title}", f"  type: {gtype}",
             "results:"]
    for g, mf in sorted(links.items()):
        lines += [f"  {g}:", f"    metafile: '>{mf}'", f"    num_items: {n}", f"    type: {gtype}.{g}"]
    lines.append("version: v5.0.6")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def write_cryosparc(outdir, clf, src, imgs, apix_out, particles="slim"):
    """class_averages.mrc/.cs/.csg and particles.cs/.csg with alignments2D.
    slim: particles.cs holds uid + alignments2D only; particles.csg links blob/ctf/... to the input metafiles
    (absolute paths), so nothing is duplicated. full: a complete copy of every input field."""
    if particles == "slim" and src.subsetted:
        particles = "full"  # input metafiles hold all rows; a subset needs its own copy
    if particles != "none":
        _write_cs_particles(outdir, clf, src, particles)
    _write_cs_classes(outdir, clf, imgs, apix_out)


def _write_cs_particles(outdir, clf, src, particles, st=None, name="particles"):
    st = st or snapshot(clf)
    if len(st["idx"]) != src.N:
        particles = "full"  # a subset cannot be linked row-for-row to the input metafiles
    cs = src.cs[st["idx"]]
    keep = [d for d in cs.dtype.descr if not d[0].startswith("alignments2D/")]
    if particles == "slim":
        keep = [d for d in keep if d[0] == "uid"]
    out = np.zeros(len(cs), dtype=keep + _A2D)
    for d in keep:
        out[d[0]] = cs[d[0]]
    psize = float(src.apix)
    out["alignments2D/class"] = st["cls"].astype(np.uint32)
    out["alignments2D/pose"] = CS_POSE_SIGN * np.deg2rad(st["psi"])
    out["alignments2D/shift"] = CS_SHIFT_SIGN * st["offsets"] / psize
    out["alignments2D/psize_A"] = psize
    out["alignments2D/class_posterior"] = st["maxprob"]
    out["alignments2D/class_ess"] = st["nsig"]
    out["alignments2D/error"] = -st["loglik"]
    out["alignments2D/alpha"] = 1.0
    # the half sets the classification used (of the particles' indices: a subset's rows are not its indices; filament
    # segments by filament), not the output rows' parity
    out["alignments2D/split"] = (np.asarray(st["half"]) if "half" in st else np.asarray(st["idx"]) % 2).astype(np.uint32)
    with open(os.path.join(outdir, f"{name}.cs"), "wb") as fh:
        np.save(fh, out)
    if particles == "slim":
        links = {g: mf for g, mf in src.cs_groups.items() if g != "alignments2D"}
        links["alignments2D"] = f"{name}.cs"
    else:
        links = {g: f"{name}.cs" for g in {n.split("/")[0] for n in out.dtype.names if "/" in n}}
    _write_csg(os.path.join(outdir, f"{name}.csg"), name, name.replace("_", " ").capitalize(), "particle", links,
               len(out))


def _write_cs_classes(outdir, clf, imgs, apix_out):

    K, b = imgs.shape[0], imgs.shape[1]
    write_mrc(os.path.join(outdir, "class_averages.mrc"), imgs, apix_out)
    p = os.path.join(os.path.abspath(outdir), "class_averages.mrc").encode()     # (field sized from it: |S truncates)
    ca = np.zeros(K, dtype=[("uid", "<u8"), ("blob/path", f"|S{len(p)}"), ("blob/idx", "<u4"),
                            ("blob/shape", "<u4", (2,)), ("blob/psize_A", "<f4"), ("blob/res_A", "<f4")])
    ca["uid"] = np.random.default_rng(0).integers(1, 2 ** 63, K, dtype=np.uint64)
    ca["blob/path"] = p
    ca["blob/idx"] = np.arange(K)
    ca["blob/shape"] = (b, b)
    ca["blob/psize_A"] = apix_out
    ca["blob/res_A"] = clf.est_res
    with open(os.path.join(outdir, "class_averages.cs"), "wb") as fh:
        np.save(fh, ca)
    _write_csg(os.path.join(outdir, "class_averages.csg"), "class_averages", "2D class averages", "template",
               {"blob": "class_averages.cs"}, K)


def pick_devices(spec: str, n_particles: int, box: int = 64, apix: float = 0.0, max_res: float = 0.0) -> list[str]:
    """auto: one GPU for small jobs, all GPUs once the work is worth splitting. Work ~ particles x working
    box^2 (the box after binning to max_res), so 72k particles at 320 px count like ~370k at 64 px."""
    from . import gpu
    n = gpu.count()
    if n == 0:
        raise SystemExit("no GPU visible (NVIDIA CUDA, AMD ROCm or Intel XPU build of PyTorch)")
    mem = {i: gpu.total_memory(gpu.device(i)) for i in range(n)}
    if spec == "auto":
        ids = sorted(range(n), key=lambda i: -mem[i])
        wbox = min(box, 2 * box * apix / max_res) if apix > 0 and max_res > 0 else min(box, 64)
        one = n_particles * (wbox / 64.0) ** 2 < 100_000
        got = _hold_gpus(ids, 1 if one else None)     # the machine's GPU ledger: the ones free, waiting if none is
        ids = got if got is not None else ids[:1] if one else ids
    elif gpu.named(spec) is None:                     # "all", "any:n": a job from the queue sees just the GPUs it was given
        ids = sorted(range(n), key=lambda i: -mem[i])
        k = gpu.wanted(spec)
        got = _hold_gpus(ids, k)
        ids = got if got is not None else ids[:k] if k else ids
    else:
        ids = sorted((gpu.local(x) for x in gpu.named(spec)), key=lambda i: -mem[i])
        _hold_gpus(ids, len(ids), every=True)
    ids = ids[:len(gpu.one_gpu_if_broken([gpu.device(i) for i in ids]))]    # (copies between them that fail: one)
    names = ", ".join(f"{i}:{gpu.name(i)}" for i in ids)
    print(f"[gpu] using {names} (master = first){'' if gpu.vendor().startswith('NVIDIA') else ', ' + gpu.vendor()}")
    # the master the caller's current device for the whole run: Triton (splat.py) launches on the current device, and
    # with GPU 0 current a run on GPU 2 had every fused kernel refused ("Pointer argument cannot be accessed from
    # Triton") - or, where peer access let the check pass, run on GPU 0's stream against GPU 1's memory
    gpu.set_device(gpu.device(ids[0]))
    return [gpu.device(i) for i in ids]


def _hold_gpus(ids: list[int], count: int | None, every: bool = False) -> list[int] | None:
    """Slots in the machine's GPU ledger (gpulock.py) for this process's GPUs ids, waited for: all of them (every), or
    the first `count` free (None: all that are free). The GPUs held, or None when nothing was taken (the ledger is off,
    a job's process holds its own, or this process has them already). Held until the process ends."""
    from . import gpu, gpulock
    if gpulock.ledger() is None or gpulock.held_by_job() or not gpu.available():
        return None
    table = gpulock.gpu_table()
    vis = gpulock.visible_indices(table)
    name = {i: gpu.uuid(i) or gpulock.uuid_of_index(vis[i] if vis and i < len(vis) else i, table) for i in ids}
    mine = [i for i in ids if i in set(gpulock.held_local())]
    if mine and not every:                         # the GPUs this process holds (a script's eval_gpu.held_gpu): the run
        return mine if count is None else mine[:count]     # goes there, not to GPUs no hold covers
    hold = gpulock.process_hold(uuids=[name[i] for i in ids] if every else None,
                                candidates=None if every else [name[i] for i in ids], count=count)
    if hold is None:
        return None
    return [i for i in ids if gpulock.number_of(name[i], table) in hold.gpus]


def flag_duplicates(a, clf, src, st=None):
    """Write duplicates.star/.cs for picks whose aligned centres coincide with a better-scoring pick."""
    from .sources import find_duplicates
    dist = a.diameter / 4 if a.dup_dist < 0 else a.dup_dist
    pos = src.pick_positions()
    if dist <= 0 or pos is None:
        return None
    st = st or snapshot(clf)
    mic, xy = pos
    idx = st["idx"]
    dup = find_duplicates(mic[idx], xy[idx], st["offsets"], st["loglik"], dist)
    print(f"[dup] {dup.sum()} of {len(idx)} particles are duplicates (aligned centres < {dist:.0f} A apart)")
    if dup.any() and a.particles != "none":
        sd = {k: v[dup] for k, v in st.items()}
        if getattr(src, "kind", "") == "cryosparc":
            _write_cs_particles(a.o, clf, src, "full", sd, "duplicates")
        else:
            write_relion_particles(a.o, clf, src, sd, "duplicates")
    return dup


def run_deep(a, clf, src, t0):
    from .deep2d import run_deep2d
    sets = run_deep2d(
        clf, a.K, a.o, max_rounds=a.deep_rounds, tol=a.deep_tol, seed=a.seed, diameter_a=a.diameter,
        sel_kw=dict(min_conf=a.good_min_conf, max_res=a.good_max_res),
        good_classes=[int(x) for x in a.good_classes.split(",") if x.strip()], max_flips=a.max_flips)
    if a.particles != "none":
        is_cs = getattr(src, "kind", "") == "cryosparc"
        for name, st in sets.items():
            if len(st["idx"]) == 0:
                continue
            if not is_cs or a.particles == "full":
                write_relion_particles(a.o, clf, src, st, f"{name}_particles")
            if is_cs:
                _write_cs_particles(a.o, clf, src, "full", st, f"{name}_particles")
    print(f"[out] deep2D results in {a.o}: " + ", ".join(f"{len(v['idx'])} {k}" for k, v in sets.items())
          + f" (total wall time {time.time() - t0:.1f}s)")


def cite(argv) -> int:
    """`celeris cite [JOB_TYPE ...] [--bibtex]` (or `celeris --cite ...`): the references to cite - every one, or those
    the given job types rest on."""
    from . import citations as cit
    ap = argparse.ArgumentParser(prog="celeris cite", description="References of the methods Celeris builds on")
    ap.add_argument("types", nargs="*", help="job types (e.g. Refine3D Polish); none: every reference")
    ap.add_argument("--bibtex", action="store_true", help="BibTeX entries instead of text")
    a = ap.parse_args(argv)
    try:
        refs = cit.for_jobs([(cit._canon(t), None) for t in a.types]) if a.types else None
    except ValueError as e:
        print(e)
        return 2
    if a.types and len(refs) == 1:                     # only Celeris itself: the types rest on nothing published
        print(f"{', '.join(a.types)}: no published method beyond Celeris itself")
    print(cit.bibtex(refs) if a.bibtex else cit.text(refs))
    return 0


def version_line() -> str:
    """'Celeris <version>' as the update check describes this installation (release version, or the checkout's
    version and commit)."""
    ver = ""
    try:
        from importlib.metadata import version
        ver = version("celeris")
    except Exception:
        try:                                     # (a checkout on PYTHONPATH: no metadata, the pyproject's version)
            import os
            import re
            txt = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "pyproject.toml"), encoding="utf-8").read()
            ver = (re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M) or [None, ""])[1]
        except Exception:
            pass
    try:
        from .selfupdate import describe_version, install
        label = describe_version(install())["label"]
        return f"Celeris {label}" if not ver or label.startswith(ver) else f"Celeris {ver} ({label})"
    except Exception:                            # (never a traceback for --version)
        try:
            from importlib.metadata import version
            return f"Celeris {version('celeris')}"
        except Exception:
            return "Celeris (version unknown)"


COMMANDS = """commands (each has its own --help):
  web, dashboard      the dashboard (also celeris-web): projects, jobs, results
  tutorial            download a public data set and queue the standard jobs (celeris tutorial list)
  jobs, job           a project's job list / one job, read only
  doctor              the GPU Celeris uses, tested with a short workload
  bug-report          a zip for a bug report (machine, install, failed jobs), scrubbed; nothing is sent
  empiar              files of a public EMPIAR entry
  workflow(s)         saved sets of jobs
  studio, render      figures of maps and models
  report, deposit     a job's report; EMDB / EMPIAR deposition files
  cite                references of the methods behind job types
  version             this installation's version (also --version, -V)
  update              update this installation (a Git checkout updates itself; a release install is told how)
  config              the administrator's machine-wide configuration and each setting in effect, with its source
  lanes               compute lanes (clusters)
  audit, sign, finalise (finalize), users, handover, group, report-issue,
  check-catalog, backup-catalog, repair-catalog, rebuild-catalog, copy-project, claim-storage, uninstall

examples:
  celeris tutorial betagal -o ~/bgal_tutorial
  celeris web --project ~/bgal_tutorial --open
  celeris -i particles.star -o runs/k50 --K 50 --diameter 250 --max-res 12
"""


def main(argv=None):
    import sys
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:                                 # a bare `celeris`: what it can do, not "--i is required"
        args = ["--help"]
    if args[0] in ("--version", "-V", "version"):
        print(version_line())
        raise SystemExit(0)
    if not (args and args[0] in ("web", "dashboard")):      # (the dashboard prints it and asks: terms.acknowledge)
        from . import terms
        terms.remind()
    if args and args[0] in ("cite", "--cite"):
        raise SystemExit(cite(args[1:]))
    if args and args[0] in ("web", "dashboard"):
        from . import webapp
        raise SystemExit(webapp.main(args[1:]))
    if args and args[0] == "tutorial":           # public datasets, then an ordinary project (tutorial.py)
        from . import tutorial
        raise SystemExit(tutorial.cli(args[1:]))
    if args and args[0] == "deposit":            # EMDB / EMPIAR deposition files of the final jobs (deposition.py)
        from . import deposition
        raise SystemExit(deposition.cli(args[1:]))
    if args and args[0] == "empiar":             # files of a public EMPIAR entry, no project needed (empiar.py)
        from . import empiar
        raise SystemExit(empiar.cli(args[1:]))
    if args and args[0] in ("workflow", "workflows"):    # saved sets of jobs (jobworkflows.py, docs/workflows.md)
        from . import jobworkflows
        raise SystemExit(jobworkflows.cli(args[1:]))
    if args and args[0] == "studio":             # the Studio: models and maps for figures, in the dashboard (studio.py)
        from . import studio
        raise SystemExit(studio.cli(args[1:]))
    if args and args[0] == "render":             # a PNG of the dashboard's 3D view of maps / models (render.py)
        from . import render
        raise SystemExit(render.cli(args[1:]))
    if args and args[0] == "report":             # a job's report: html / pdf / zip share bundle (jobreport.py)
        from . import jobreport
        raise SystemExit(jobreport.main(args[1:]))
    if args and args[0] in ("audit", "sign", "finalise", "finalize"):   # audit trail, checksums, records (audit.py)
        from . import audit
        audit.set_default("cli")
        raise SystemExit(audit.cli(args))
    if args and args[0] in ("check-catalog", "backup-catalog", "repair-catalog", "rebuild-catalog", "copy-project"):
        from . import catalogdb                  # the project catalog's file: check, back up, repair, rebuild
        raise SystemExit(catalogdb.cli(args[1:], cmd=args[0]))
    if args and args[0] == "claim-storage":      # a project's folders on other disks marked as its own (storage.py)
        from . import storage
        raise SystemExit(storage.cli(args[1:]))
    if args and args[0] in ("users", "handover", "group"):   # a project's people, its handover, its lab group (users.py)
        from . import users
        raise SystemExit(users.cli(args))
    if args and args[0] == "lanes":              # compute lanes; approving a project's lane commands (lanes.py)
        from . import lanes
        raise SystemExit(lanes.cli(args[1:]))
    if args and args[0] == "doctor":             # the device Celeris uses, tested with a short workload (doctor.py)
        from . import doctor
        raise SystemExit(doctor.main(args[1:]))
    if args and args[0] == "uninstall":          # a release install: shortcuts, PATH entries, folder (install_flow.py)
        from . import install_flow, installer, selfupdate
        prefix = os.path.dirname(selfupdate.package_root())     # <prefix>/app is the package root
        if not os.path.isfile(os.path.join(prefix, installer.RECORD)):
            print("This Celeris was not installed by the installer; remove it the way it was installed.")
            raise SystemExit(1)
        raise SystemExit(install_flow.main(["--uninstall", "--prefix", prefix, *args[1:]]))
    if args and args[0] in ("jobs", "job"):      # what was run in a project: the job list / one job, read only (jobhistory.py)
        from . import jobhistory
        raise SystemExit(jobhistory.cli(args[1:], prog=args[0]))
    if args and args[0] == "bug-report":         # a scrubbed zip for a bug report: machine, install, failed jobs (bugreport.py)
        from . import bugreport
        raise SystemExit(bugreport.cli(args[1:]))
    if args and args[0] == "report-issue":       # a job's scrubbed issue report as Markdown (issuereport.py)
        from . import issuereport
        raise SystemExit(issuereport.cli(args[1:]))
    if args and args[0] == "config":             # the administrator's configuration and each setting in effect (siteconfig.py)
        from . import siteconfig
        raise SystemExit(siteconfig.cli(args[1:]))
    if args and args[0] == "update":             # this checkout from its origin (selfupdate.py)
        from . import selfupdate
        raise SystemExit(selfupdate.cli(args[1:]))
    sys.stdout.reconfigure(line_buffering=True)  # stream logs even when redirected to a file
    ap = argparse.ArgumentParser(
        usage="celeris COMMAND ... | celeris -i PARTICLES -o OUTDIR [options]",
        description="Celeris: GPU cryo-EM processing. Without a command, `celeris -i ... -o ...` runs a maximum-likelihood "
                    "2D classification of a particle set (the options below).\n\n" + COMMANDS,
        formatter_class=argparse.RawDescriptionHelpFormatter)     # the commands first: what a new user looks for
    ap.add_argument("--i", "-i", required=True,
                    help="particles: RELION .star, cryoSPARC .cs/.csg, or a plain .mrc/.mrcs stack")
    ap.add_argument("--o", "-o", required=True, help="output directory")
    ap.add_argument("--K", type=int, default=20, help="number of classes")
    ap.add_argument("--iter", type=int, default=-1, help="iterations (-1 = auto: 25, or 40 above 100k particles)")
    ap.add_argument("--diameter", type=float, default=None,
                    help="particle mask diameter (A); default 200, or 1.25 x the particle size of a Celeris Extract job")
    ap.add_argument("--max-res", type=float, default=6.0, help="final resolution limit (A)")
    ap.add_argument("--init-res", type=float, default=30.0)
    ap.add_argument("--max-shift", type=float, default=16.0, help="local translation range per iteration (A)")
    ap.add_argument("--max-offset", type=float, default=-1, help="cap on accumulated particle offset (A; -1 = diameter/4)")
    ap.add_argument("--align", choices=("both", "rotation", "shift", "shift_membrane"), default="both",
                    help="what is aligned: both (angle and shift); rotation (no shifts, particles stay at their picks); "
                         "shift (in-plane angle fixed at 0); shift_membrane (angle fixed so each particle's membrane "
                         "normal points up; needs celMembraneNormalDeg in the particles)")
    ap.add_argument("--trans-far", type=float, default=0.0,
                    help="also search every 2nd shift step out to this distance (A) around each particle's offset, so "
                         "every class reaches its own best shift (0 = off; -1 = 0.12 x diameter; iterations ~1.5-2 x as long at 30)")
    ap.add_argument("--psi-step", type=float, default=2.0, help="finest in-plane angular step (deg)")
    ap.add_argument("--tau2-fudge", type=float, default=2.0,
                    help="multiplies the signal-power estimate of the class averages (regularisation T); used "
                         "only with --no-frc-reg - the default half-set FRC filter does not read it")
    ap.add_argument("--batch-per-class", type=int, default=500, help="online-EM subset per class (0 = full passes)")
    ap.add_argument("--full-iter", type=int, default=-1, help="final iterations over all particles (-1 = auto)")
    ap.add_argument("--anneal", type=float, default=1.0, help="initial likelihood temperature")
    sf = ap.add_mutually_exclusive_group()
    sf.add_argument("--solvent-flatten", dest="solvent_flatten", action="store_true",
                    help="mask each class by a soft envelope of its own density (flat solvent; can help clean, "
                         "well-separated views, harmful on small/low-SNR particles)")
    sf.add_argument("--no-solvent-flatten", dest="solvent_flatten", action="store_false",
                    help="only the circular class mask (default)")
    ap.add_argument("--gold-standard", action="store_true",
                    help="experimental: align each half-set only to its own half-set classes (unbiased FRC; "
                         "over-smooths classes with few particles)")
    ap.add_argument("--polish", action="store_true",
                    help="final pass aligns out to the reconstruction limit with classes locked: sharper on "
                         "high-SNR data, harmful on low-SNR / heavily binned data")
    ap.add_argument("--no-align-cap", dest="align_cap", action="store_false",
                    help="let the final full passes align finer than the online batches did: sharper class averages "
                         "on binned data, ~40%% slower, classes no better")
    ap.add_argument("--notch", type=float, default=2.5,
                    help="zero Fourier pixels with mean power > this x their shell mean (fixed-frame artefacts; 0 = off)")
    ap.add_argument("--noise-model", choices=("coloured", "radial"), default="coloured",
                    help="coloured = per-Fourier-pixel noise (down-weights fixed-frame artefacts); radial = per shell")
    ap.add_argument("--march-margin", type=float, default=0.0,
                    help="alignment may go this many Fourier shells beyond the current SSNR=1 resolution "
                         "(>0 risks fitting noise on low-SNR data); class reconstruction always goes 10 further")
    ap.add_argument("--no-frc-reg", action="store_true", help="regularise classes from their own power instead of the FRC")
    ap.add_argument("--sigma-init-factor", type=float, default=1.0,
                    help="initial noise inflation, annealed to 1 between iterations 2 and 17 (1 = off)")
    ap.add_argument("--no-center", action="store_true")
    ap.add_argument("--speed", choices=("fast", "balanced", "accurate"), metavar="{fast,balanced}", default="balanced",
                    help="sampling preset: balanced = the 2D classification job's sampling (psi_factor 1, trans_div 4); "
                         "fast = coarser angles/shifts and one full pass on big sets (~3x faster)")   # (accurate: retired, = balanced)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--particles", choices=("slim", "full", "none"), default="slim",
                    help="per-particle output: slim = alignments only (cryoSPARC: linked to the input metadata; "
                         "RELION: star), full = complete copies (.cs + .star), none = classes/stats only")
    ap.add_argument("--dup-dist", type=float, default=-1,
                    help="flag duplicate picks whose aligned centres are closer than this (A; -1 = diameter/4, 0 = off)")
    ap.add_argument("--optimize", type=int, default=0, metavar="N",
                    help="before the full run, try a small settings grid on N random particles and keep the most "
                         "reproducible settings (e.g. 20000)")
    ap.add_argument("--deep2d", action="store_true",
                    help="iterative good/bad sorting: re-classify good and bad sets separately until stable")
    ap.add_argument("--deep-rounds", type=int, default=6, help="deep2D: maximum rounds")
    ap.add_argument("--max-flips", type=int, default=3,
                    help="deep2D: particles that move good<->bad this often are set aside as unstable")
    ap.add_argument("--deep-tol", type=float, default=0.02, help="deep2D: stop when < this fraction changes")
    ap.add_argument("--good-classes", default="",
                    help="deep2D: hand-pick round-0 good classes, e.g. '3,5,12' (default: automatic)")
    ap.add_argument("--good-min-conf", type=float, default=None, help="deep2D: fixed confidence cut (default: auto)")
    ap.add_argument("--good-max-res", type=float, default=None, help="deep2D: fixed resolution cut in A (default: auto)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--hard-pose", dest="hard_pose", action="store_const", const=True,
                   help="best pose per class only (maximum over poses); default auto: on for >= 20k particles")
    g.add_argument("--soft-pose", dest="hard_pose", action="store_const", const=False,
                   help="marginalise over all poses (Scheres 2012)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--uniform-prior", dest="class_prior", action="store_const", const=False,
                   help="ignore class populations in assignment; default auto: on for >= 100k particles")
    g.add_argument("--class-prior", dest="class_prior", action="store_const", const=True,
                   help="use class populations as prior (as in Scheres 2012)")
    ap.add_argument("--init-classes", default="", help="start from these class images (.mrc/.mrcs) instead of random")
    ap.add_argument("--init-refs", default="",
                    help="start the first classes from these images, resampled to the particles' pixel size and box: "
                         "'refs.mrcs:2,5 other.mrc' (images counted from 1); the other classes start as usual")
    ap.add_argument("--init-hold", type=int, default=0, metavar="N",
                    help="--init-refs / --init-classes: keep those classes as given for the first N iterations")
    ap.add_argument("--subset", type=int, default=0, help="classify a random subset of N particles (quick tests)")
    ap.add_argument("--project-dir", default=None)
    ap.add_argument("--no-ctf", action="store_true", help="ignore CTF (also automatic if the star has no defocus)")
    ap.add_argument("--apix", type=float, default=None, help="pixel size override (needed for headerless stacks)")
    ap.add_argument("--gpus", default="auto",
                    help="nvidia-smi GPU indices, e.g. '1' or '1,0,2,3'. Auto uses the GPU with most memory below "
                         "100,000 particles at a 64-pixel working box and all available GPUs at or above the "
                         "cutoff. The cutoff scales inversely with the square of the working box size.")
    ap.add_argument("--invert", action="store_true", help="force contrast inversion (default: auto-detect)")
    ap.add_argument("--no-invert", action="store_true", help="never invert contrast (default: auto-detect)")
    ap.add_argument("--param", action="append", default=[], metavar="KEY=VALUE",
                    help="set any engine parameter (engine.Params field), e.g. --param solvent_dilate_a=40; repeatable")
    a = ap.parse_args(args)
    if not os.path.isfile(a.i):                  # one sentence, not a traceback from the reader
        ap.error(f"the particle file {a.i} is not there: give a RELION .star, a cryoSPARC .cs / .csg or a .mrcs stack")

    t0 = time.time()
    src = open_source(a.i, a.project_dir, no_ctf=a.no_ctf, apix=a.apix)
    if a.diameter is None:
        a.diameter = getattr(src, "mask_diameter_a", 200.0)
    print(f"[input] {src.kind}: {src.N} particles {src.box}px @ {src.apix:.4f} A/px, "
          f"{'NO CTF (CTF=1)' if src.optics.no_ctf else 'CTF from metadata'} ({time.time() - t0:.1f}s)")
    if 0 < a.subset < src.N:
        src.subset(np.sort(np.random.default_rng(a.seed).choice(src.N, a.subset, replace=False)))
        print(f"[input] random subset of {src.N} particles")
    devices = pick_devices(a.gpus, src.N, src.box, src.apix, a.max_res)
    a.speed, preset, note = speed_preset(a.speed)
    if note:
        print(f"[speed] {note}")
    if a.speed == "fast" and a.full_iter < 0 and src.N > 500_000:
        a.full_iter = 1
    prm = Params(**preset, n_classes=a.K, n_iter=a.iter, diameter_a=a.diameter, max_res_a=a.max_res, init_res_a=a.init_res,
                 max_shift_a=a.max_shift, max_offset_a=a.max_offset, trans_far_a=a.trans_far, align=a.align, psi_step_min=a.psi_step, tau2_fudge=a.tau2_fudge,
                 batch_per_class=a.batch_per_class, n_full_iter=a.full_iter, anneal_t0=a.anneal,
                 center_classes=not a.no_center, seed=a.seed, init_classes=a.init_classes, init_hold_iter=a.init_hold, frc_reg=not a.no_frc_reg, march_margin=a.march_margin, noise_model=a.noise_model, notch_thresh=a.notch, polish=a.polish, align_cap=a.align_cap, solvent_flatten=a.solvent_flatten, gold_standard=a.gold_standard, sigma_init_factor=a.sigma_init_factor, hard_pose=a.hard_pose, class_prior=a.class_prior,
                 polarity=-1 if a.invert else (1 if a.no_invert else 0))
    for kv in a.param:  # any Params field, typed like its default: --param solvent_dilate_a=40
        k, _, v = kv.partition("=")
        if not hasattr(prm, k):
            raise SystemExit(f"--param: unknown parameter '{k}'")
        cur = getattr(prm, k)
        words = {"true": True, "1": True, "yes": True, "on": True, "false": False, "0": False, "no": False,
                 "off": False, "none": None, "auto": None}
        try:
            if isinstance(cur, bool):
                v = words[v.lower()]
            elif cur is None:                    # (hard_pose, class_prior: on / off / auto - "0.5" was stored as 0.5)
                v = words[v.lower()]
            else:
                v = type(cur)(v)
        except (KeyError, ValueError):
            raise SystemExit(f"--param {k}: cannot parse '{v}' (current value {cur!r})")
        setattr(prm, k, v)
    if a.init_refs:                     # starting classes resampled to the particles, given to the engine as a file
        from . import class2d_seeds as seeds
        if a.init_classes:
            raise SystemExit("--init-refs and --init-classes: one or the other")
        refs = seeds.load(a.init_refs)
        if len(refs) > a.K:
            raise SystemExit(f"--init-refs: {len(refs)} images for {a.K} classes")
        imgs = seeds.prepare(refs, src.box, src.apix, a.diameter)
        os.makedirs(a.o, exist_ok=True)
        prm.init_classes, prm.init_match = os.path.join(a.o, "init_refs.mrcs"), True
        write_mrc(prm.init_classes, imgs, src.apix)
        print(seeds.describe(refs, a.K, src.box, src.apix, a.init_hold))
    clf = Classifier2D(src, prm, devices=devices)
    if a.optimize > 0:
        from .optimize import apply as apply_settings
        from .optimize import optimize
        t_opt = time.perf_counter()
        best, rows = optimize(clf, a.K, subset=a.optimize)
        apply_settings(clf, best)
        print(f"[optimize] best {best} ({time.perf_counter() - t_opt:.0f}s for {len(rows)} trials)")
        os.makedirs(a.o, exist_ok=True)
        with open(os.path.join(a.o, "optimizer.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(best=best, trials=rows, subset=a.optimize), fh, indent=1)
    if a.deep2d:
        return run_deep(a, clf, src, t0)
    clf.run()
    t1 = time.perf_counter()
    write_outputs(a.o, clf, src, a.i, a.particles)
    flag_duplicates(a, clf, src)
    print(f"[out] outputs written in {time.perf_counter() - t1:.1f}s")
    print(f"[out] wrote {a.o} (total wall time {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

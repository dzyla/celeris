# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoAlign against deposited and AreTomo2 alignments on public tilt series, one protocol for every alignment.

Per tilt series (a case folder):
  fetch    a CryoET Data Portal run: the raw tilt stack (+ .rawtlt, .order from the portal's acquisition order), the
           deposited alignment files (IMOD .xf / .tlt or AreTomo .aln) renamed to the case ID, the deposited tomogram
           made from that alignment, and the most numerous point annotation (ribosomes first) at that tomogram
  aretomo  AreTomo2 (BSD-3) on the raw stack: nominal tilt axis, AlignZ = the specimen thickness measured on the
           deposited tomogram -> aretomo/<case>.aln
  run      one project: TomoImport (stack) -> TomoMotionCtf (bin 2, CTF fit) -> TomoAlign per engine (auto and each
           forced engine), the deposited alignment and AreTomo2's imported onto the same tilt images
           (TomoImport tilts + alignments): every arm has the same images and CTF
  score    every arm reconstructed by the same code (tomo_reconstruct.reconstruct, deposited voxel >= 10 Å, weighted
           back-projection), then
             vs_deposited   the deposited tomogram registered onto the deposited alignment's reconstruction (flips x
                            rotation about y x translation); each arm brought into that frame by the affine fit of
                            specimen points triangulated under both alignments; NCC after a 40 Å low-pass and the FSC
                            (first shell below 0.5) against the deposited tomogram
             heldout_cc     reference-free: each tilt against the reprojection of the tomogram made without it (20 Å
                            images, 40-400 Å band)
             referee        tomo_quality feature hold-out (the measure engine auto chooses by: not independent of auto)
             particles      the annotated particles placed in each arm's frame by triangulation, cut from its
                            tomogram, moved <= 3 voxels onto their half set's average: the halves' correlation
                            100-30 Å (mean of 3 splits)
  sta      sub-tomogram averages at the annotated particles (template picks in the deposited alignment's tomogram
           where there are none) placed in every arm's frame by triangulation, TomoExtract at about 7 Å, TomoRefine3D
           with a global orientation search from --reference-map; run it also with the reference's mirror (--tag _mir):
           a mirrored tomogram refines against the mirror, so the arm's map quality is the better of the two and the
           hand a separate result. TomoExtract's max_dose (50 e/Å^2) keeps only the tilts recorded first: on a
           dose-symmetric series of ~3 e/Å^2 per tilt about 16 tilts, |tilt| <~ 24 deg, so this score never sees the
           high tilts' alignment (lift-out case_15: dropping -67 or +44 / +47 / +50 from the deposited alignment left
           its band FSC at 0.1676 exactly). With a global search from a reference it is also unstable on few particles:
           case_15 (182) gave 0.010 / 0.039 / 0.048 / 0.057 / 0.091 for alignments that agree within 3 Å on every
           extracted tilt. Judge high-tilt changes, and series under ~400 particles, by tomogram-level measures
           (score's particles over every tilt; scripts/tomo_pick_weighting.py picking F1)
  hybrid   an arm made from another (one tilt axis, nominal tilt angles, another arm's shifts on a |tilt| band, an
           axis offset): which part of an alignment carries a difference
  table    the scores of several cases as one table (markdown) and one record (JSON, anonymous case IDs)
(Tomograms from even / odd tilts do not measure alignment at 30-80 Å: their central sections do not overlap -
scripts/tomo_align_eval.py.)

usage: python scripts/tomo_align_bench.py fetch --dataset D --run R --case case_01 --dir CASE
       python scripts/tomo_align_bench.py aretomo --dir CASE --bin AreTomo2
       python scripts/tomo_align_bench.py run --dir CASE [--engines auto,contours,...] [--prefix p_ --align-extra JSON]
       python scripts/tomo_align_bench.py score --dir CASE --referee
       python scripts/tomo_align_bench.py sta --dir CASE --reference-map REF [--tag _mir] [--arms deposited,auto]
       python scripts/tomo_align_bench.py hybrid --dir CASE --base deposited --name dep_x --shifts auto --band 0:30
       python scripts/tomo_align_bench.py table CASE... --json R.json --md R.md
A project on a network file system: give --project a local copy (one writer at a time per project).
The case folders and their case.json (portal ids) stay private; records keep case IDs only.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ENGINES = ("auto", "contours", "grouped", "features", "sharpness", "bundle", "reproject", "projection", "progressive")
DIAMETER_A = {"ribosom": 280.0, "ferritin": 130.0, "f1-f0": 250.0, "thyroglobulin": 200.0, "galactosidase": 180.0,
              "amylase": 150.0, "capsid": 300.0, "fatty acid": 270.0, "reductase": 200.0}
VOXEL_MIN_A = 10.0


def _save(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def _load(path, default=None):
    if not os.path.isfile(path):
        return default
    with open(path) as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ fetch
def fetch(args):
    from celeris import czportal as cz
    d = args.dir
    os.makedirs(d, exist_ok=True)
    case = args.case
    rows = cz.query("query($d: Int, $n: String) { runs(where: {datasetId: {_eq: $d}, name: {_eq: $n}}) { id } }",
                    dict(d=int(args.dataset), n=args.run)).get("runs") or []
    if not rows:
        raise SystemExit(f"no run {args.run} in dataset {args.dataset}")
    rid = int(rows[0]["id"])
    det = cz.run_detail(rid)
    ts = [t for t in det["tiltseries"] if not t.get("isAligned")]
    if not ts:
        raise SystemExit("no raw (unaligned) tilt series")
    ts = ts[0]
    al_rows = cz.query("""query($id: Int) { runs(where: {id: {_eq: $id}}) { alignments(first: 20) { edges { node {
        id alignmentMethod alignmentType isPortalStandard httpsAlignmentMetadata tiltseriesId } } } } }""",
                       dict(id=rid))["runs"][0]
    als = [e["node"] for e in al_rows["alignments"]["edges"] if e["node"].get("tiltseriesId") in (None, ts["id"])]
    files_host = "https://files.cryoetdataportal.cziscience.com/"
    chosen = None
    for a in als:
        m = json.load(cz._open(cz.urllib.request.Request(a["httpsAlignmentMetadata"], headers={"User-Agent": cz.UA}),
                               cz.TIMEOUT_S))
        fl = [f for f in (m.get("files") or []) if f]
        if any(f.lower().endswith((".xf", ".aln")) for f in fl):
            tomos = [t for t in det["tomograms"] if t.get("alignmentId") == a["id"] and t.get("httpsMrcFile")]
            if tomos:
                chosen = (a, m, fl, tomos)
                if not a.get("isPortalStandard"):
                    break
    if chosen is None:
        raise SystemExit("no alignment with .xf / .aln files and a tomogram made from it")
    a, meta, fl, tomos = chosen
    rank = {"raw": 0, "filtered": 1, "denoised": 2}
    tomo = sorted(tomos, key=lambda t: (rank.get(t.get("processing"), 3), abs(math.log(t["voxelSpacing"] / 10.0))))[0]
    # tilt series, angles, acquisition order
    stack = os.path.join(d, "ts", f"{case}.mrc")
    cz.fetch(ts["httpsMrcFile"], stack, int(ts["fileSizeMrc"]) if ts.get("fileSizeMrc") else None)
    tsm_url = ts["httpsMrcFile"].rsplit("/", 1)[0] + "/tiltseries_metadata.json"
    tsm = json.load(cz._open(cz.urllib.request.Request(tsm_url, headers={"User-Agent": cz.UA}), cz.TIMEOUT_S))
    ang_path = os.path.join(d, "ts", "angles.txt")
    cz.fetch(ts["httpsAngleList"], ang_path)
    ang = np.loadtxt(ang_path, ndmin=1).ravel()
    import mrcfile
    with mrcfile.mmap(stack, permissive=True, mode="r") as mm:
        n = int(mm.data.shape[0])
    if len(ang) != n:
        secs = sorted(tsm.get("per_section_parameter") or [], key=lambda s: s["z_index"])
        ang = np.array([s["raw_angle"] for s in secs], float)
    if len(ang) != n:
        raise SystemExit(f"{n} images, {len(ang)} angles")
    np.savetxt(os.path.join(d, "ts", f"{case}.rawtlt"), ang, fmt="%.4f")
    dose = float(ts["totalFlux"]) / n if ts.get("totalFlux") else 0.0
    secs = {int(s["z_index"]): s for s in tsm.get("per_section_parameter") or []}
    order = [secs.get(z, {}).get("frame_acquisition_order") for z in range(n)]
    order_ok = all(o is not None for o in order) and len(set(order)) == n
    if order_ok and dose > 0:
        rk = np.argsort(np.argsort(order))
        np.savetxt(os.path.join(d, "ts", f"{case}.order"), np.c_[ang, rk * dose], fmt="%.4f")
    # deposited alignment files, renamed to the case
    for f in fl:
        ext = os.path.splitext(f)[1].lower()
        name = os.path.basename(f) if ext == ".com" else f"{case}{ext}"
        cz.fetch(files_host + f, os.path.join(d, "dep_al", name))
    _save(os.path.join(d, "dep_al_meta.json"), meta)
    angles_from = "portal"
    tlt = os.path.join(d, "dep_al", f"{case}.tlt")
    if os.path.isfile(tlt):                          # the portal's angle list in another order than the stack: the
        dt = np.loadtxt(tlt, ndmin=1).ravel()        # deposited .tlt (stack order) ranks like the sorted angles
        if len(dt) == n:
            rk = lambda v: np.argsort(np.argsort(v[1:-1]))           # (end views may be excluded placeholders)
            if np.mean(rk(dt) == rk(np.sort(ang))) > 0.9 > np.mean(rk(dt) == rk(ang)):
                ang = np.sort(ang)
                np.savetxt(os.path.join(d, "ts", f"{case}.rawtlt"), ang, fmt="%.4f")
                angles_from = "sorted (the deposited .tlt's order)"
    # deposited tomogram
    cz.fetch(tomo["httpsMrcFile"], os.path.join(d, "ref", "tomo.mrc"), int(tomo["fileSizeMrc"]) if tomo.get("fileSizeMrc") else None)
    # points: ribosomes first, ground truth first, then the most numerous object
    best = None
    for an in det["annotations"]:
        for f in an["files"]:
            if f["shape"] not in cz.POINT_SHAPES or f.get("format") != "ndjson":
                continue
            if f.get("alignmentId") not in (None, a["id"]):
                continue
            key = ("ribosom" in an["objectName"].lower(), bool(an.get("groundTruthStatus")), an.get("objectCount") or 0,
                   f.get("voxel_spacing") == tomo["voxelSpacing"])
            if best is None or key > best[0]:
                best = (key, an, f)
    pts = None
    if best is not None:
        _, an, f = best
        p = cz.fetch(f["httpsPath"], os.path.join(d, "ref", "points.ndjson"))
        X, _ = cz.read_points(p)
        vs = float(f.get("voxel_spacing") or tomo["voxelSpacing"])
        X = X * vs / float(tomo["voxelSpacing"])                   # in the deposited tomogram's voxels
        np.savetxt(os.path.join(d, "ref", "points_vox.txt"), X, fmt="%.2f")
        dia = next((v for k, v in DIAMETER_A.items() if k in an["objectName"].lower()), 250.0)
        pts = dict(object=an["objectName"], n=int(len(X)), ground_truth=bool(an.get("groundTruthStatus")),
                   voxel_a=vs, diameter_a=dia)
    # specimen thickness on the deposited tomogram (AreTomo2's AlignZ)
    thick = specimen_thickness(os.path.join(d, "ref", "tomo.mrc"))
    info = dict(case=case, dataset=int(args.dataset), run=args.run, run_id=rid, tiltseries_id=ts["id"],
                alignment_id=a["id"], alignment_method=a.get("alignmentMethod"), alignment_type=a.get("alignmentType"),
                alignment_format=meta.get("format"), alignment_files=[os.path.basename(f) for f in fl],
                tomogram_id=tomo["id"], tomogram_voxel_a=float(tomo["voxelSpacing"]),
                tomogram_processing=tomo.get("processing"), tomogram_software=tomo.get("reconstructionSoftware"),
                tomogram_shape=[tomo["sizeZ"], tomo["sizeY"], tomo["sizeX"]],
                apix=float(ts["pixelSpacing"]), tilt_axis_deg=float(ts["tiltAxis"]), dose_per_tilt=dose,
                order_from_portal=bool(order_ok), kv=float(ts.get("accelerationVoltage") or 300e3) / 1e3,
                cs_mm=float(ts.get("sphericalAberrationConstant") or 2.7), tilts=n,
                tilt_min=float(np.min(ang)), tilt_max=float(np.max(ang)), points=pts, specimen_thickness_a=thick,
                angles_from=angles_from)
    _save(os.path.join(d, "case.json"), info)
    print(json.dumps(info, indent=1))


def specimen_thickness(path: str) -> float:
    """The specimen slab's thickness (Å) in a tomogram: tomo_engines.specimen_slab on a 20 Å copy."""
    import torch
    from celeris import tomo_engines as te
    from tomo_external_eval import load, rebin
    v, a = load(path)
    v = rebin(v, a, max(a, 20.0))
    a = max(a, 20.0)
    try:
        return round(float(te.specimen_slab(torch.as_tensor(v), a)[1]), 1)
    except Exception as e:                                            # noqa: BLE001
        print("thickness:", e)
        return 0.0


# ------------------------------------------------------------------------------------------------ AreTomo2
def aretomo(args):
    info = _load(os.path.join(args.dir, "case.json"))
    case = info["case"]
    out = os.path.join(args.dir, "aretomo")
    os.makedirs(out, exist_ok=True)
    stack = os.path.abspath(os.path.join(args.dir, "ts", f"{case}.mrc"))
    thick = info.get("specimen_thickness_a") or 2000.0
    alignz = int(round(min(max(thick, 1000.0), 4000.0) / info["apix"]))
    cmd = [args.bin, "-InMrc", stack, "-OutMrc", os.path.join(out, f"{case}_vol.mrc"),
           "-AngFile", os.path.abspath(os.path.join(args.dir, "ts", f"{case}.rawtlt")),
           "-TiltAxis", f"{info['tilt_axis_deg']:.2f}", "-AlignZ", str(alignz), "-VolZ", str(int(alignz * 1.5)),
           "-OutBin", "8", "-Gpu", "0", "-FlipVol", "1", "-PixSize", f"{info['apix']:.4f}"]
    t0 = time.time()
    with open(os.path.join(out, "aretomo.log"), "w") as lg:
        r = subprocess.run(cmd, cwd=out, stdout=lg, stderr=subprocess.STDOUT)
    alns = [p for p in glob.glob(os.path.join(out, "*.aln")) + glob.glob(os.path.join(args.dir, "ts", "*.aln"))
            if os.path.abspath(p) != os.path.abspath(os.path.join(out, f"{case}.aln"))]
    if alns:
        shutil.move(alns[0], os.path.join(out, f"{case}.aln"))
    _save(os.path.join(out, "aretomo.json"), dict(returncode=r.returncode, seconds=round(time.time() - t0, 1),
                                                   align_z_px=alignz, args=cmd[3:]))
    print("aretomo", r.returncode, round(time.time() - t0, 1), "s", os.path.isfile(os.path.join(out, f"{case}.aln")))


# ------------------------------------------------------------------------------------------------ run
def run(args):
    from celeris import tomojobs
    from celeris.project import Project
    info = _load(os.path.join(args.dir, "case.json"))
    case = info["case"]
    P = Project(args.project or os.path.join(args.dir, "project"))
    reg = tomojobs.tomo_registry()
    rec_path = os.path.join(args.dir, "run.json")
    rec = _load(rec_path, {})

    def job(t, inputs, st, label):
        key = f"{t}:{label}"
        if key in rec and rec[key].get("status") == "finished":
            return P.job(rec[key]["id"])
        t0 = time.time()
        j = tomojobs.new_job(P, t, inputs, st, label)
        try:
            reg[t].run(P, j)
            st_ = P.job(j).status
        except Exception as e:                                        # noqa: BLE001
            st_ = f"failed: {type(e).__name__}: {e}"[:400]
        jj = P.job(j)
        rec[key] = dict(id=jj.id, status=jj.status if st_ == jj.status else st_, seconds=round(time.time() - t0, 1),
                        summary={k: v for k, v in (P.summary_of(jj) or {}).items() if not isinstance(v, (list, dict))})
        _save(rec_path, rec)
        print(key, rec[key]["status"], rec[key]["seconds"], "s", flush=True)
        return jj
    imp = job("TomoImport", {}, dict(stacks=os.path.abspath(os.path.join(args.dir, "ts", f"{case}.mrc")),
                                      apix=info["apix"], dose_per_tilt=info["dose_per_tilt"] or 3.0,
                                      tilt_axis_deg=info["tilt_axis_deg"], kv=info["kv"], cs_mm=info["cs_mm"],
                                      amp_contrast=0.07), "stack")
    mc = job("TomoMotionCtf", dict(tilts=imp.id), dict(bin=2), "bin2")
    if mc.status != "finished":
        raise SystemExit("TomoMotionCtf failed")
    arms = {}
    dep_st = dict(alignments=os.path.abspath(os.path.join(args.dir, "dep_al")), alignment_apix=info["apix"])
    if args.dep_exclude:                             # views the deposited alignment left out without saying so
        dep_st["exclude"] = tuple(f"{case}:{z}" for z in args.dep_exclude.split(","))
    job("TomoImport", dict(tilts=mc.id), dep_st, "deposited")
    arms["deposited"] = rec["TomoImport:deposited"]
    aln = os.path.join(args.dir, "aretomo", f"{case}.aln")
    if os.path.isfile(aln):
        job("TomoImport", dict(tilts=mc.id), dict(alignments=os.path.abspath(aln), alignment_apix=info["apix"]),
            "aretomo2")
        arms["aretomo2"] = rec["TomoImport:aretomo2"]
    for e in args.engines.split(","):
        extra = dict(json.loads(args.align_extra) if args.align_extra else {}, engine=e)
        job("TomoAlign", dict(tilts=mc.id), extra, f"{args.prefix}{e}")
        arms[f"{args.prefix}{e}"] = rec[f"TomoAlign:{args.prefix}{e}"]
    print(json.dumps({k: (v["id"], v["status"], v["seconds"]) for k, v in arms.items()}, indent=0))


# ------------------------------------------------------------------------------------------------ score
def _geometry(P, job):
    from tomo_align_engines import geometry_of
    from celeris.tomo_io import TiltSeriesSet
    src = TiltSeriesSet.load(P, job)
    if not src.series[0].get("aligned"):
        return None
    rows, A, sh, w, shape, apix_img = geometry_of(P, job, 0)
    tilt = np.asarray(src.tilts["tilt_deg"], np.float64)[rows]
    al = src.series[0].get("alignment") or {}
    brief = {k: v for k, v in al.items() if isinstance(v, (str, int, float, bool)) or v is None}
    return dict(rows=rows, A=A, s=sh, warps=w, shape=shape, apix_img=apix_img, tilt=tilt, src=src, alignment=brief)


def _recon(images, g, shape, apix, dev, offset=(0.0, 0.0, 0.0)):
    from celeris import tomo_reconstruct as tr
    filt = tr.TiltFilter(thickness_a=shape[0] * apix)
    return tr.reconstruct([images[r] for r in g["rows"]], g["apix_img"], g["A"], g["s"], shape, apix, filt=filt,
                          device=dev, warps=g["warps"], warp_shape=g["shape"] if g["warps"] is not None else None,
                          offset_a=tuple(float(x) for x in offset))


def _map(X, gr, ga):
    """Points X (n, 3) Å of gr's frame -> ga's frame by projecting with gr and triangulating with ga (common tilts)."""
    from celeris import tomo_quality as tq
    from celeris.tomo_warp import evaluate
    common = np.intersect1d(gr["rows"], ga["rows"])
    kr, ka = np.searchsorted(gr["rows"], common), np.searchsorted(ga["rows"], common)
    u = tq.tilt_positions(gr["A"][kr], gr["s"][kr], X, None if gr["warps"] is None else [gr["warps"][k] for k in kr],
                          gr["shape"], gr["apix_img"])
    if ga["warps"] is not None:
        cpx = np.array([ga["shape"][1] // 2, ga["shape"][0] // 2])
        for j, k in enumerate(ka):
            if ga["warps"][k] is not None:
                u[j] = u[j] - evaluate(ga["warps"][k], u[j] / ga["apix_img"] + cpx, ga["shape"])
    return tq.triangulate(ga["A"][ka], ga["s"][ka], u)


def _fsc_first_below(a, b, apix, level=0.5):
    from tomo_external_eval import fsc
    curve = fsc(a, b, apix, nbins=24)
    res = None
    for r, v in curve:
        if v < level:
            break
        res = r
    return res, curve


def score(args):
    import torch
    import torch.nn.functional as Fn
    import tomo_align_eval as tae
    from celeris import gpu
    from celeris import tomo_align as ta
    from celeris.project import Project
    from tomo_external_eval import lowpass as lp_np
    from tomo_external_eval import ncc as ncc_np
    from tomo_external_eval import load, rebin
    dev = gpu.default()
    tae.DEV = dev
    info = _load(os.path.join(args.dir, "case.json"))
    runrec = _load(os.path.join(args.dir, "run.json"))
    P = Project(args.project or os.path.join(args.dir, "project"))
    out_path = args.out or os.path.join(args.dir, "score.json")
    res = _load(out_path, {}) if not args.fresh else {}
    res["case"] = info["case"]
    arms = {}
    for key, r in runrec.items():
        t, label = key.split(":", 1)
        if t in ("TomoAlign", "TomoImport") and label != "stack" and str(r["status"]) == "finished":
            arms[label] = r
    if args.arms:
        arms = {k: v for k, v in arms.items() if k in args.arms.split(",") or k == "deposited"}
    geos = {}
    for k, r in arms.items():
        g = _geometry(P, P.job(r["id"]))
        if g is not None:
            geos[k] = g
    ref_name = "deposited" if "deposited" in geos else next(iter(geos))
    gr = geos[ref_name]
    src = gr["src"]
    from celeris.tomo_align import _mic_loader
    n_all = len(src.tilts["ts"])
    images = {r: _mic_loader(src.file(P, 0, "micrograph", r)) for r in range(n_all)}
    # the deposited tomogram at the common voxel
    dep, dva = load(os.path.join(args.dir, "ref", "tomo.mrc"))
    v = max(dva, VOXEL_MIN_A)
    dep = rebin(dep, dva, v)
    dep = np.clip(dep, *np.percentile(dep[::4, ::4, ::4], [0.1, 99.9]))
    from celeris import tomo_engines as te
    zc, th = te.specimen_slab(torch.as_tensor(dep), v)                 # only the specimen's slab (+ margins) compared
    keep = int(min(dep.shape[0], round(max(th + args.margin_a, args.min_slab_a) / v)))
    z0 = int(np.clip(round(dep.shape[0] // 2 + zc / v - keep / 2), 0, dep.shape[0] - keep))
    dep = np.ascontiguousarray(dep[z0:z0 + keep])
    shape = dep.shape
    dz, dy, dx = shape
    cen = np.array([dx // 2, dy // 2, dz // 2])
    f = 2
    t0 = time.time()
    vol_ref = _recon(images, gr, shape, v, dev)
    o_ref = tae.lowpass(tae.downsample(vol_ref, f), v * f, 60.0)
    dl = tae.lowpass(tae.downsample(dep, f), v * f, 60.0)
    reg = tae.register(o_ref, dl, v * f, np.arange(-20, 21, 2.0))
    fine = tae.register(o_ref, dl, v * f, reg["angle"] + np.arange(-1.5, 1.6, 0.5))
    reg = fine if fine["ncc"] > reg["ncc"] else reg
    res["registration"] = dict(reference=ref_name, ncc_60a=round(reg["ncc"], 4), flips=np.diag(reg["F"]).tolist(),
                               angle_y=reg["angle"], tau_vox=(reg["tau"] * f).tolist(), voxel_a=v, shape=list(shape), slab=[z0, keep],
                               seconds=round(time.time() - t0, 1))
    print("registration", res["registration"], flush=True)
    # the deposited tomogram in the reference's frame, at v
    dep_t = torch.as_tensor(dep, device=dev).float()
    dep_t = (dep_t - dep_t.mean()) / dep_t.std()
    dv, _ = tae.resample(dep_t, reg["F"], reg["angle"], shape, v)
    dv = torch.roll(dv, tuple(int(-x) * f for x in reg["tau"]), (0, 1, 2)).cpu().numpy()
    del dep_t
    pts = None
    pinfo = info.get("points")
    if pinfo and os.path.isfile(os.path.join(args.dir, "ref", "points_vox.txt")):
        p0 = np.loadtxt(os.path.join(args.dir, "ref", "points_vox.txt"), ndmin=2)[:, :3]           # x y z voxels
        pv = p0 * dva / v                                              # at v (a Fourier crop keeps voxel 0 in place)
        pv[:, 2] -= z0
        pts = (np.einsum("ij,nj->ni", np.linalg.inv(reg["R"]), pv - cen) - (reg["tau"] * f)[::-1]) * v   # Å, ref frame
        box = int(round(1.4 * pinfo["diameter_a"] / v / 2)) * 2
        np.save(os.path.join(args.dir, "points_ref_frame.npy"), pts)     # (sta: the picks in the reference's frame)
        res["particles_deposited_tomogram"] = tae.particles_refined3(dep, pv, v, box)
        print("deposited tomogram particles", res["particles_deposited_tomogram"], flush=True)
    grid = np.stack(np.meshgrid(*[np.linspace(-0.4, 0.4, 5) * n for n in (dx, dy, dz)], indexing="ij"), -1).reshape(-1, 3) * v
    inner = tuple(slice(s // 8, s - s // 8) for s in shape)
    res.setdefault("arms", {})
    for name, g in geos.items():
        if name in res["arms"] and not args.fresh and "vs_deposited" in res["arms"][name]:
            continue
        t0 = time.time()
        Ga = _map(grid, gr, g)
        aff = np.linalg.lstsq(np.c_[grid, np.ones(len(grid))], Ga, rcond=None)[0]
        off = np.zeros(3) if name == ref_name else aff[3]                # the ref frame's centre in this arm's frame
        vol = vol_ref if name == ref_name else _recon(images, g, shape, v, dev, off)
        nz, ny, nx = shape
        zs, ys, xs = [(torch.arange(n_, device=dev) - n_ // 2).float() * v for n_ in (nz, ny, nx)]
        Z, Y, X = torch.meshgrid(zs, ys, xs, indexing="ij")
        q = torch.stack([X, Y, Z, torch.ones_like(X)], -1) @ torch.as_tensor(aff, device=dev, dtype=torch.float32)
        q = q - torch.as_tensor(off, device=dev, dtype=torch.float32)
        gq = torch.stack([(q[..., 0] / v + nx // 2) / ((nx - 1) / 2) - 1, (q[..., 1] / v + ny // 2) / ((ny - 1) / 2) - 1,
                          (q[..., 2] / v + nz // 2) / ((nz - 1) / 2) - 1], -1)
        vt = torch.as_tensor(vol, device=dev).float()
        vt = (vt - vt.mean()) / vt.std()
        va = Fn.grid_sample(vt[None, None], gq[None], align_corners=True, padding_mode="zeros")[0, 0].cpu().numpy()
        del q, gq, Z, Y, X, vt
        a_in, d_in = va[inner], dv[inner]
        r05, curve = _fsc_first_below(a_in, d_in, v, 0.5)
        r0143, _ = _fsc_first_below(a_in, d_in, v, 0.143)
        out = dict(vs_deposited=dict(ncc_40a=round(ncc_np(lp_np(a_in, v, 40.0), lp_np(d_in, v, 40.0)), 4),
                                     fsc05_a=None if r05 is None else round(r05, 1),
                                     fsc0143_a=None if r0143 is None else round(r0143, 1),
                                     fsc=[(round(r, 1), round(c, 4)) for r, c in curve]),
                   tilts_used=int(len(g["rows"])), tilts_all=int(n_all), align_seconds=arms[name].get("seconds"),
                   alignment=g["alignment"],
                   align_summary=arms[name].get("summary"))
        if name != ref_name:
            out["vs_deposited_alignment_ncc_40a"] = round(ncc_np(lp_np(a_in, v, 40.0), lp_np(
                _norm(_as_np(vol_ref))[inner], v, 40.0)), 4)
            common = np.intersect1d(gr["rows"], g["rows"])
            kr, ka = np.searchsorted(gr["rows"], common), np.searchsorted(g["rows"], common)
            _, diff = ta.gauge_difference(gr["A"][kr], g["s"][ka], gr["s"][kr])
            e = np.hypot(diff[:, 0], diff[:, 1])
            out["shifts_vs_deposited"] = dict(rms_a=round(float(np.sqrt((e ** 2).mean())), 1),
                                              p90_a=round(float(np.percentile(e, 90)), 1),
                                              z_rot_diff_deg=round(float(np.median(np.degrees(np.arctan2(
                                                  g["A"][ka][:, 1, 0], g["A"][ka][:, 0, 0])) - np.degrees(np.arctan2(
                                                      gr["A"][kr][:, 1, 0], gr["A"][kr][:, 0, 0])))), 2),
                                              per_tilt_a=[round(float(x), 1) for x in e],
                                              tilt_deg=[round(float(x), 1) for x in gr["tilt"][kr]])
        if pts is not None:
            Xa = pts if name == ref_name else _map(pts, gr, g)
            out["particles"] = tae.particles_refined3(_as_np(vol), (Xa - off) / v + cen, v, box)
        # held-out reprojection (reference-free)
        ims20 = [ta.prepare(images[r](), g["apix_img"], 20.0, dev) for r in g["rows"]]
        _, h = ta.projection_match(ims20, 20.0, g["A"], g["s"], g["tilt"], min(args.thickness, shape[0] * v), 1,
                                   update=False)
        cc = np.asarray(h["cc"], float)
        out["heldout_cc"] = dict(mean=round(float(np.mean(cc)), 4),
                                 low=round(float(np.mean(cc[np.abs(g["tilt"]) <= 20])), 4),
                                 high=round(float(np.mean(cc[np.abs(g["tilt"]) > 30])), 4) if (np.abs(g["tilt"]) > 30).any() else None,
                                 per_tilt=[round(float(x), 3) for x in cc])
        del ims20
        if args.referee:
            from celeris import tomo_quality as tq
            try:
                qq = tq.score_alignment([images[r] for r in g["rows"]], g["apix_img"], g["A"], g["s"], g["tilt"],
                                        g["warps"], g["shape"] if g["warps"] is not None else None,
                                        thickness_a=args.thickness, device=dev)
                out["referee"] = tq.brief(qq)
            except Exception as e:                                    # noqa: BLE001
                out["referee"] = dict(error=str(e)[:200])
        out["score_seconds"] = round(time.time() - t0, 1)
        res["arms"][name] = out
        _save(out_path, res)
        print(name, json.dumps({k: (vv if not isinstance(vv, dict) else {a: b for a, b in vv.items()
                                                                       if a not in ("fsc", "per_tilt", "per_tilt_a", "tilt_deg")})
                                for k, vv in out.items() if k not in ("align_summary",)}), flush=True)
        if name != ref_name:
            del vol
        gpu.empty_cache()
    _save(out_path, res)


def _as_np(v):
    try:
        import torch
        if torch.is_tensor(v):
            return v.detach().float().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(v, np.float32)


def _norm(v):
    v = np.asarray(v, np.float32)
    return (v - v.mean()) / (v.std() + 1e-12)


# ------------------------------------------------------------------------------------------------ table
COLS = (("ncc_40a", lambda a, t: (a.get("vs_deposited") or {}).get("ncc_40a")),
        ("fsc05_a", lambda a, t: (a.get("vs_deposited") or {}).get("fsc05_a")),
        ("heldout", lambda a, t: (a.get("heldout_cc") or {}).get("mean")),
        ("particles", lambda a, t: (a.get("particles") or {}).get("half_cc_30_100")),
        ("sta_band", lambda a, t: _sta(t)[0]),
        ("sta_hand", lambda a, t: _sta(t)[1]),
        ("sta_ref", lambda a, t: (t.get("ref") or {}).get("band_fsc")),
        ("sta_mirror", lambda a, t: (t.get("mirror") or {}).get("band_fsc")),
        ("shift_rms_a", lambda a, t: (a.get("shifts_vs_deposited") or {}).get("rms_a")),
        ("engine", lambda a, t: (a.get("alignment") or {}).get("engine")),
        ("tilts", lambda a, t: f"{a.get('tilts_used')} of {a.get('tilts_all')}"),
        ("s", lambda a, t: a.get("align_seconds")))


def _sta(t):
    """(band FSC, hand) of an arm's averages: the better of the reference and its mirror (a mirrored tomogram
    refines against the mirrored reference; the hand itself is reported apart)."""
    r, m = (t.get("ref") or {}).get("band_fsc"), (t.get("mirror") or {}).get("band_fsc")
    if r is None and m is None:
        return None, None
    if m is None or (r is not None and r >= m):
        return r, "ref" + ("" if m is not None else "?")
    return m, "mirror"


def table(args):
    from public_record import public_arguments
    rows, rec = [], dict(record="TomoAlign vs deposited and AreTomo2 alignments (scripts/tomo_align_bench.py)",
                         date=time.strftime("%Y-%m-%d"), cases={}, arguments=public_arguments(args))
    for d in args.dirs:
        info = _load(os.path.join(d, "case.json"))
        sc = _load(os.path.join(d, "score.json"))
        sta_ = _load(os.path.join(d, "sta.json"), {})
        if not sc:
            continue
        c = info["case"]
        cond = dict(camera=_cond(d, "camera"), sample=_cond(d, "sample"), fiducial=_cond(d, "fiducial"),
                    apix=info["apix"], tilt_range=[round(info["tilt_min"]), round(info["tilt_max"])], tilts=info["tilts"],
                    deposited_method=info.get("alignment_method"), deposited_format=info.get("alignment_format"),
                    deposited_tomogram=info.get("tomogram_processing"),
                    particles=(info.get("points") or {}).get("object"))
        arms = {k: {n: fn(a, dict(ref=sta_.get(k), mirror=sta_.get(k + "_mir"))) for n, fn in COLS}
                for k, a in sc.get("arms", {}).items()}
        rec["cases"][c] = dict(conditions=cond, registration=sc.get("registration"),
                               particles_deposited_tomogram=sc.get("particles_deposited_tomogram"),
                               sta_settings=sta_.get("settings"), arms=arms)
        for k, a in arms.items():
            rows.append([c, k] + list(a.values()))
    if args.json:
        _save(args.json, rec)
    lines = ["| case | arm | " + " | ".join(n for n, _ in COLS) + " |", "|" + "---|" * (2 + len(COLS))]
    for r in rows:
        lines.append("| " + " | ".join("" if x is None else str(x) for x in r) + " |")
    txt = "\n".join(lines)
    if args.md:
        open(args.md, "w").write(txt + "\n")
    print(txt)


def _cond(d, key):
    c = _load(os.path.join(d, "conditions.json"), {})
    return c.get(key)


def sta(args):
    """Sub-tomogram averages at the annotated particles: the picks in the deposited alignment's frame (score's
    registration) placed in every arm's frame by triangulation (tomo_align_engines.map_picks), TomoExtract at about
    --pixel Å, TomoRefine3D from --reference-map (low-passed to res_start): resolution and the band FSC."""
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_align import mic_apix
    from celeris.tomo_io import TiltSeriesSet
    from celeris.tomo_pick import picks_table, save_picks
    from tomo_align_engines import band_fsc, map_picks
    info = _load(os.path.join(args.dir, "case.json"))
    runrec = _load(os.path.join(args.dir, "run.json"))
    P = Project(args.project or os.path.join(args.dir, "project"))
    reg = tomojobs.tomo_registry()
    out_path = os.path.join(args.dir, "sta.json")
    out = _load(out_path, {})
    dep = P.job(runrec["TomoImport:deposited"]["id"])
    src = TiltSeriesSet.load(P, dep)
    pfile = os.path.join(args.dir, "points_ref_frame.npy")
    if "base_picks" not in out and not os.path.isfile(pfile):       # no annotations: template picks in the deposited
        jt = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=dep.id), dict(apix=10.0, thickness_a=3000.0, halves=False),
                              "for_picks")                           # alignment's tomogram (EMD map, never the data's)
        reg["TomoReconstruct"].run(P, jt)
        jp = tomojobs.new_job(P, "TomoPick", dict(tomograms=jt), dict(mode="template", reference=args.reference_map,
                                                                      diameter_a=args.diameter or 280.0, pick_apix=20.0,
                                                                      angle_step_deg=20.0), "template")
        reg["TomoPick"].run(P, jp)
        out["base_picks"] = P.job(jp).id
        out["base_picks_from"] = "template"
        _save(out_path, out)
    if "base_picks" not in out:
        X = np.load(pfile)
        j = P.new_job("TomoPick", dict(mode="star", star="", tomograms=dep.id), [dep], "annotated")
        save_picks(P, j, src, {0: picks_table(src.series[0]["name"], X, np.ones(len(X)))})
        P.set_status(j, "finished", dict(picks=int(len(X)), mode="annotations"))
        out["base_picks"] = j.id
        _save(out_path, out)
    base = P.job(out["base_picks"])
    tpx = mic_apix(P, src, 0)
    b = max(1, int(round(args.pixel / tpx)))
    dia = args.diameter or (info.get("points") or {}).get("diameter_a") or 280.0
    crop = int(round(1.5 * dia / (b * tpx) / 2)) * 2
    box = 2 * crop
    out["settings"] = dict(bin=b, pixel_a=round(b * tpx, 3), box=box, crop=crop, diameter_a=dia, band=[args.band_lo, args.band_hi])
    for name in args.arms.split(","):
        key = f"TomoAlign:{name}" if f"TomoAlign:{name}" in runrec else f"TomoImport:{name}"
        okey = name + args.tag
        if key not in runrec or str(runrec[key]["status"]) != "finished" or ("band_fsc" in out.get(okey, {})
                                                                            and not args.redo):
            continue
        t0 = time.time()
        arm = P.job(runrec[key]["id"])
        try:
            prev = out.get(name, {}).get("picks_job") or out.get(okey, {}).get("picks_job")
            mp = base if name == "deposited" else (P.job(prev) if prev else map_picks(P, dep, arm, base, f"picks_{name}"))
            jx = tomojobs.new_job(P, "TomoExtract", dict(picks=mp.id), dict(bin=b, box=box, crop=crop, layout="series"),
                                  f"sta_{okey}")
            reg["TomoExtract"].run(P, jx)
            jr = tomojobs.new_job(P, "TomoRefine3D", dict(stacks=jx), dict(
                sym="C1", n_iter=args.n_iter, res_start_a=args.res_start, min_step_deg=1.0, diameter_a=dia,
                global_iters=args.global_iters, global_cone_deg=180.0,
                sigma_tilt_deg=0.0, duplicate_distance_a=args.dup, reference_map=args.reference_map, sharpen=False),
                f"sta_{okey}")
            reg["TomoRefine3D"].run(P, jr)
            summ = P.summary_of(jr)
            out[okey] = dict(resolution_a=summ.get("resolution_a"), particles=summ.get("particles"),
                             band_fsc=band_fsc(P.job(jr), args.band_lo, args.band_hi), seconds=round(time.time() - t0, 1),
                             extract_job=P.job(jx).id, refine_job=P.job(jr).id, picks_job=mp.id)
        except Exception as e:                                        # noqa: BLE001
            out[okey] = dict(error=f"{type(e).__name__}: {e}"[:400])
        _save(out_path, out)
        print(okey, out[okey], flush=True)


def hybrid(args):
    """An alignment made from another arm's (ablations / hybrids): --base arm; --zrot median (one tilt axis: the
    base's median) or another arm (its per-tilt axis, the base's shifts); --tilt nominal (the base's tilt angles set
    to the nominal ones plus their mean offset) or keep. Written as a finished TomoAlign job (engine input) and listed
    in run.json as TomoAlign:<name>, so score / sta treat it as an arm."""
    from celeris.project import Project
    from tomo_align_engines import write_alignment
    runrec = _load(os.path.join(args.dir, "run.json"))
    P = Project(args.project or os.path.join(args.dir, "project"))

    def key(n):
        return next(k for k in runrec if k.split(":", 1)[1] == n)
    gb = _geometry(P, P.job(runrec[key(args.base)]["id"]))
    A = gb["A"]
    zr = np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
    yt = np.degrees(np.arctan2(A[:, 0, 2] * np.cos(np.radians(zr)) + A[:, 1, 2] * np.sin(np.radians(zr)), A[:, 2, 2]))
    if args.zrot == "median":
        zr = np.full(len(zr), float(np.median(zr)))
    elif args.zrot:
        go = _geometry(P, P.job(runrec[key(args.zrot)]["id"]))
        zo = np.degrees(np.arctan2(go["A"][:, 1, 0], go["A"][:, 0, 0]))
        common, ib, io = np.intersect1d(gb["rows"], go["rows"], return_indices=True)
        dz = (zo[io] - np.median(zo[io]) + 90) % 180 - 90           # the other arm's per-tilt axis about its median
        zr[ib] = np.median(zr) + dz
    zr = zr + args.zrot_add
    shifts = np.asarray(gb["s"], np.float64).copy()
    if args.shifts:                                                    # another arm's shifts (in the base's gauge) on
        from celeris import tomo_align as ta                          # the tilts in --band (|tilt| lo:hi deg)
        go = _geometry(P, P.job(runrec[key(args.shifts)]["id"]))
        common, ib, io = np.intersect1d(gb["rows"], go["rows"], return_indices=True)
        d, _ = ta.gauge_difference(A[ib], go["s"][io], shifts[ib])
        so = go["s"][io] + np.einsum("tij,j->ti", A[ib][:, :2], d)
        lo, hi = (float(x) for x in args.band.split(":"))
        sel = (np.abs(gb["tilt"][ib]) >= lo) & (np.abs(gb["tilt"][ib]) <= hi)
        shifts[ib[sel]] = so[sel]
    if args.tilt == "nominal":
        yt = gb["tilt"] + float(np.mean(yt - gb["tilt"]))
    mc = P.job(runrec["TomoMotionCtf:bin2"]["id"])
    j = write_alignment(P, mc, args.name, {0: dict(rows=gb["rows"], y_tilt=yt, z_rot=zr, shifts=shifts,
                                                    warps=gb["warps"])}, "hybrid")
    from celeris.tomo_io import TiltSeriesSet
    ts = TiltSeriesSet.load(P, j)                                      # tilts the base left out stay out
    keep = np.zeros(len(ts.tilts["ts"]), bool)
    keep[gb["rows"]] = True
    ts.tilts["enabled"] = np.asarray(ts.tilts["enabled"], bool) & keep
    ts.save(j)
    runrec[f"TomoAlign:{args.name}"] = dict(id=j.id, status="finished", seconds=0.0, summary=dict(
        hybrid=dict(base=args.base, zrot=args.zrot, tilt=args.tilt, shifts=args.shifts, band=args.band,
                    zrot_add=args.zrot_add)))
    _save(os.path.join(args.dir, "run.json"), runrec)
    print(args.name, j.id)


def diag(args):
    """Per arm against the deposited alignment: the tilts it kept, its jumps out of line (tomo_align.tilt_jumps, the
    measure TomoAlign leaves tilts out by), the per-tilt shift difference after the gauge split into along / across the
    tilt axis, and the per-tilt rotation left after the best common rotation (a tilt-angle offset is a gauge)."""
    from celeris import gpu
    from celeris import tomo_align as ta
    from celeris.project import Project
    from celeris.tomo_align import _mic_loader
    dev = gpu.default()
    info = _load(os.path.join(args.dir, "case.json"))
    runrec = _load(os.path.join(args.dir, "run.json"))
    P = Project(args.project or os.path.join(args.dir, "project"))
    geos = {}
    for key, r in runrec.items():
        t, label = key.split(":", 1)
        if t in ("TomoAlign", "TomoImport") and label != "stack" and str(r["status"]) == "finished":
            if args.arms and label not in args.arms.split(",") and label != "deposited":
                continue
            g = _geometry(P, P.job(r["id"]))
            if g is not None:
                geos[label] = g
    gr = geos["deposited"]
    src = gr["src"]
    images = {r: _mic_loader(src.file(P, 0, "micrograph", r)) for r in range(len(src.tilts["ts"]))}
    tilt_all = np.asarray(src.tilts["tilt_deg"], np.float64)
    out_path = args.out or os.path.join(args.dir, "diag.json")
    res = dict(case=info["case"], arms={})
    rms = lambda x: round(float(np.sqrt(np.mean(np.square(x)))), 1)                    # noqa: E731
    for name, g in geos.items():
        jm = ta.tilt_jumps([images[r] for r in g["rows"]], g["apix_img"], g["A"], g["s"], g["tilt"], device=dev)
        o = dict(tilts=int(len(g["rows"])), left_out=[round(float(x), 1) for x in tilt_all[np.setdiff1d(
                     np.arange(len(tilt_all)), g["rows"])]],
                 jump_median_a=round(jm["median_a"], 1), jump_p90_a=round(jm["p90_a"], 1),
                 jump_max_a=round(jm["max_a"], 1), jump_a=[round(float(x), 1) for x in np.nan_to_num(jm["jump_a"])],
                 nominal_tilt=[round(float(x), 1) for x in tilt_all[g["rows"]]])
        if name != "deposited":
            common = np.intersect1d(gr["rows"], g["rows"])
            kr, ka = np.searchsorted(gr["rows"], common), np.searchsorted(g["rows"], common)
            _, diff = ta.gauge_difference(gr["A"][kr], g["s"][ka], gr["s"][kr])
            z = np.arctan2(gr["A"][kr][:, 1, 0], gr["A"][kr][:, 0, 0])
            across = diff[:, 0] * np.cos(z) + diff[:, 1] * np.sin(z)
            along = -diff[:, 0] * np.sin(z) + diff[:, 1] * np.cos(z)
            # best common orthogonal R0 (proper, or improper for an arm of the other hand) on the projection rows:
            # [A_arm R0]_xy ~ [A_dep]_xy; per tilt the angle between the two (rows completed by their cross product)
            M = sum(g["A"][ka][i][:2].T @ gr["A"][kr][i][:2] for i in range(len(common)))
            U, _, Vt = np.linalg.svd(M)
            R0 = U @ Vt
            mirror = bool(np.linalg.det(R0) < 0)

            def full(m2):
                return np.vstack([m2, np.cross(m2[0], m2[1])])
            ang = [float(np.degrees(np.arccos(np.clip((np.trace(full((g["A"][ka][i] @ R0)[:2]).T @ full(gr["A"][kr][i][:2]))
                                                        - 1) / 2, -1, 1)))) for i in range(len(common))]
            R0p = R0 if not mirror else -R0
            # the per-tilt rotation left, as a rotation vector in the image frame (deg): about the beam (in-plane
            # axis angle), about the tilt axis (tilt angle) and about the image direction across the axis (x-tilt)
            parts = []
            for i in range(len(common)):
                B, Dm = full((g["A"][ka][i] @ R0)[:2]), full(gr["A"][kr][i][:2])
                W = Dm @ B.T                                                 # image frame: dep = W arm
                rv = np.degrees(np.array([W[2, 1] - W[1, 2], W[0, 2] - W[2, 0], W[1, 0] - W[0, 1]]) / 2)
                ax = np.array([-np.sin(z[i]), np.cos(z[i])])
                parts.append((rv[2], rv[0] * ax[0] + rv[1] * ax[1], rv[0] * ax[1] - rv[1] * ax[0]))
            parts = np.asarray(parts)
            o.update(common=int(len(common)), along_rms_a=rms(along), across_rms_a=rms(across),
                     along_a=[round(float(x), 1) for x in along], across_a=[round(float(x), 1) for x in across],
                     rot_rms_deg=round(float(np.sqrt(np.mean(np.square(ang)))), 3), rot_deg=[round(x, 3) for x in ang],
                     common_rotation_deg=round(float(np.degrees(np.arccos(np.clip((np.trace(R0p) - 1) / 2, -1, 1)))), 2),
                     other_hand=mirror, rot_inplane_deg=[round(float(x), 3) for x in parts[:, 0]],
                     rot_tilt_deg=[round(float(x), 3) for x in parts[:, 1]],
                     rot_xtilt_deg=[round(float(x), 3) for x in parts[:, 2]],
                     inplane_rms_deg=round(float(np.sqrt(np.mean(parts[:, 0] ** 2))), 3),
                     tilt_rms_deg=round(float(np.sqrt(np.mean(parts[:, 1] ** 2))), 3),
                     xtilt_rms_deg=round(float(np.sqrt(np.mean(parts[:, 2] ** 2))), 3),
                     tilt=[round(float(x), 1) for x in tilt_all[common]])
        res["arms"][name] = o
        print(name, {k: v for k, v in o.items() if not isinstance(v, list)}, flush=True)
        _save(out_path, res)
        gpu.empty_cache()


def thickness(args):
    p = os.path.join(args.dir, "case.json")
    info = _load(p)
    info["specimen_thickness_a"] = specimen_thickness(os.path.join(args.dir, "ref", "tomo.mrc"))
    _save(p, info)
    print(info["case"], info["specimen_thickness_a"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--dataset", required=True)
    f.add_argument("--run", required=True)
    f.add_argument("--case", required=True)
    f.add_argument("--dir", required=True)
    a = sub.add_parser("aretomo")
    a.add_argument("--dir", required=True)
    a.add_argument("--bin", required=True)
    r = sub.add_parser("run")
    r.add_argument("--dir", required=True)
    r.add_argument("--engines", default=",".join(ENGINES))
    r.add_argument("--project", default="", help="the project folder (default CASE/project)")
    r.add_argument("--prefix", default="")
    r.add_argument("--align-extra", default="", help="TomoAlign settings for every engine, as JSON")
    r.add_argument("--dep-exclude", default="", help="sections (z) the deposited alignment holds placeholders for")
    s = sub.add_parser("score")
    s.add_argument("--dir", required=True)
    s.add_argument("--out", default="")
    s.add_argument("--project", default="")
    s.add_argument("--arms", default="")
    s.add_argument("--thickness", type=float, default=3000.0)
    s.add_argument("--referee", action="store_true")
    s.add_argument("--margin-a", type=float, default=1500.0, help="slab compared: specimen thickness + this (Å)")
    s.add_argument("--min-slab-a", type=float, default=2500.0)
    s.add_argument("--fresh", action="store_true")
    st = sub.add_parser("sta")
    st.add_argument("--dir", required=True)
    st.add_argument("--project", default="")
    st.add_argument("--arms", default="deposited,aretomo2,auto")
    st.add_argument("--reference-map", required=True)
    st.add_argument("--diameter", type=float, default=0.0)
    st.add_argument("--pixel", type=float, default=7.0, help="extraction pixel (Å, about: a whole binning)")
    st.add_argument("--n-iter", type=int, default=10)
    st.add_argument("--global-iters", type=int, default=2, help="exhaustive orientation search first (picks without poses)")
    st.add_argument("--redo", action="store_true")
    st.add_argument("--tag", default="", help="a repeat: results and jobs under arm + tag")
    st.add_argument("--res-start", type=float, default=40.0)
    st.add_argument("--dup", type=float, default=150.0)
    st.add_argument("--band-lo", type=float, default=60.0)
    st.add_argument("--band-hi", type=float, default=20.0)
    hy = sub.add_parser("hybrid")
    hy.add_argument("--dir", required=True)
    hy.add_argument("--project", default="")
    hy.add_argument("--base", required=True)
    hy.add_argument("--name", required=True)
    hy.add_argument("--zrot", default="")
    hy.add_argument("--tilt", default="keep")
    hy.add_argument("--zrot-add", type=float, default=0.0, help="deg added to every tilt's axis (shifts kept)")
    hy.add_argument("--shifts", default="", help="another arm whose shifts replace the base's")
    hy.add_argument("--band", default="0:90", help="|tilt| range (deg) where --shifts applies")
    dg = sub.add_parser("diag")
    dg.add_argument("--dir", required=True)
    dg.add_argument("--project", default="")
    dg.add_argument("--arms", default="")
    dg.add_argument("--out", default="")
    th = sub.add_parser("thickness")
    th.add_argument("--dir", required=True)
    t = sub.add_parser("table")
    t.add_argument("dirs", nargs="+")
    t.add_argument("--json", default="")
    t.add_argument("--md", default="")
    args = ap.parse_args(argv)
    dict(fetch=fetch, aretomo=aretomo, run=run, score=score, table=table, thickness=thickness, sta=sta, hybrid=hybrid,
         diag=diag)[args.cmd](args)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D class separation scoreboard: the same binned particle
stack for every program, a per-particle truth (real particle or junk, mixture component, deposited 3D pose), and
classifier-independent scores of each program's 2D classes.

usage:
  python scripts/class2d_separation.py prep-panel DIR --panel PANEL_JSON --entry ID --project PRJ --extract N
      [--apix 2.5] [--case c1]        a panel project's Extract (default picks) -> DIR/particles.star + stack +
                                      truth.npz (label 1: within d/4 of a deposited particle placed on our micrograph
                                      as panel_run.place_deposited does, 0: not; its deposited pose when the deposition
                                      has one)
  python scripts/class2d_separation.py prep-star DIR --star STAR [--project-dir D] [--ref-star R] --diameter D
      [--sym C1] [--apix 2.5] [--case c1]   a particle set (every row label 1) binned; poses from R (matched by image)
  python scripts/class2d_separation.py mix DIR --part DIR1:N1 --part DIR2:N2 [--seed 0] [--case m1]
      prepared sets of one pixel size -> one stack (real-space cut to the smallest box), label = 1-based part,
      only label-1 particles of each part are drawn
  python scripts/class2d_separation.py celeris DIR --label L [--k 50] [--engine JSON] [--settings JSON]
  python scripts/class2d_separation.py relion DIR --label L [--k 50] [--relion BIN] [--em] [--seed 1] [--gpu 0]
  python scripts/class2d_separation.py import-cs DIR --label L --cs FILE   (a recorded cryoSPARC 2D on the same
      particles, matched by stack file name and slice)
  python scripts/class2d_separation.py score DIR --label L [--frc]          -> DIR/arms/L.score.json
  python scripts/class2d_separation.py diag DIR --label L1,L2               where the classes lose (see diag)
  python scripts/class2d_separation.py collect CASES_DIR --out RECORD.json     every case and arm, no paths

Every arm writes DIR/arms/L.npz: class (0-based, -1 = not classified), psi (the engine's in-plane angle, deg) and t
(shift, A) per row of DIR/particles.star, in Celeris's convention (cli.py: particle = shift_t(rot_psi(class));
RELION psi = -psi, origin = -t; cryoSPARC pose = -psi rad, shift = -t / pixel).

Scores (score): classes used and effective classes; junk vs particle (label 0 / 1): classes ranked by their share of
label-1 particles (an oracle selection of whole classes) -> best F1, its precision / recall /
classes, average precision; mixture (labels 1..M): adjusted Rand index, purity, and per component its best whole-class
F1 and the recall at >= 0.9 precision; views (deposited poses of label-1 particles, the case's symmetry): per class its
medoid viewing direction and the members within 15 deg of it, the particle-weighted median deviation, the number of
distinct views resolved (medoids of classes with >= 50 % of their posed members within 15 deg, >= 20 of them, merged at
15 deg), the view-faithful share (particles in such a class whose medoid is within 15 deg of their own direction) for
all particles and for the rarest views (directions binned on a 15 deg grid; the least populated bins holding 10 % of
the posed particles); in-plane consistency (class2d_gap's measure: psi2D - psi3D within 10 deg of the class mode, 20 <
tilt < 160); with --frc the per-class half-set FRC 0.143 (evaluate_cs: <= 500 per class, population-weighted, median).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402


def _key(path, idx):
    """(stack file name without cryoSPARC's numeric import prefix, 0-based slice)."""
    p = path.decode() if isinstance(path, bytes) else str(path)
    return f"{re.sub(r'^[0-9]{15,}_', '', os.path.basename(p))}:{int(idx)}"


def _name_key(name):
    i, f = str(name).split("@", 1)
    return _key(f, int(i) - 1)


# ------------------------------------------------------------------------------------------------ prepared sets
def _fourier_crop(img, b):
    """Exact downsampling of square images (n, B, B) to (n, b, b) by cropping the centred spectrum."""
    B = img.shape[-1]
    if b == B:
        return img.astype(np.float32)
    F = np.fft.fftshift(np.fft.fft2(img), axes=(-2, -1))
    c = B // 2
    F = F[:, c - b // 2:c - b // 2 + b, c - b // 2:c - b // 2 + b]
    return (np.fft.ifft2(np.fft.ifftshift(F, axes=(-2, -1))).real * (b * b) / (B * B)).astype(np.float32)


def _normalise(img):
    """RELION's background normalisation: mean 0, sd 1 outside 0.75 x the box radius."""
    b = img.shape[-1]
    r = np.hypot(*np.meshgrid(np.arange(b) - b // 2, np.arange(b) - b // 2, indexing="ij"))
    bg = r > 0.75 * b / 2
    m = img[:, bg].mean(1)[:, None, None]
    s = img[:, bg].std(1)[:, None, None]
    return ((img - m) / np.maximum(s, 1e-6)).astype(np.float32)


def write_prepared(out, src, parts, b_out, keys_orig, truth, meta, chunk_rows=None):
    """Binned, normalised copies of src's images in out/stacks/sNNN.mrcs (5,000 per file) and out/particles.star
    (parts' CTF and micrograph columns, one optics group per input group with the new pixel size and box)."""
    import mrcfile
    from celeris.export import _star
    os.makedirs(os.path.join(out, "stacks"), exist_ok=True)
    N, B = src.N, src.box
    apix_out = src.apix * B / b_out
    per = 5000
    files = {}
    names = np.empty(N, object)
    buf = {}
    for rows, ims in (chunk_rows or src.chunks()):
        ims = _normalise(_fourier_crop(np.asarray(ims, np.float32), b_out))
        for r, im in zip(np.asarray(rows), ims):
            buf[int(r)] = im
        while True:                                  # flush every file whose rows are all read
            f = min((int(r) // per for r in buf), default=None)
            if f is None:
                break
            lo, hi = f * per, min(N, (f + 1) * per)
            if not all(r in buf for r in range(lo, hi)):
                break
            fn = f"stacks/s{f:03d}.mrcs"
            with mrcfile.new(os.path.join(out, fn), overwrite=True) as m:
                m.set_data(np.stack([buf.pop(r) for r in range(lo, hi)]))
                m.voxel_size = apix_out
            files[f] = fn
            for r in range(lo, hi):
                names[r] = f"{r - lo + 1:06d}@{fn}"
    assert not buf, f"{len(buf)} images not written"
    blocks = {k: v for k, v in src.blocks.items() if k != "particles"}
    p = parts.copy().reset_index(drop=True)
    p = p[[c for c in p.columns if not c.startswith(("rlnAngle", "rlnOrigin", "rlnClass", "rlnImageName", "cel",
                                                     "rlnMaxValue", "rlnLogLike", "rlnNrOf", "rlnNormCorr",
                                                     "rlnRandomSubset", "rlnGroup"))]]
    p.insert(0, "rlnImageName", names)
    opt = blocks.get("optics")
    if opt is not None and hasattr(opt, "columns"):
        opt = opt.copy()
        opt["rlnImagePixelSize"] = round(apix_out, 5)
        opt["rlnImageSize"] = b_out
        blocks["optics"] = opt
    else:                                            # RELION 3.0 star: an optics group of its own
        import pandas as pd
        blocks["optics"] = pd.DataFrame(dict(rlnOpticsGroup=[1], rlnOpticsGroupName=["opticsGroup1"],
                                             rlnVoltage=[float(getattr(src.optics, "voltage_kv", 300.0))],
                                             rlnSphericalAberration=[float(getattr(src.optics, "cs_mm", 2.7))],
                                             rlnAmplitudeContrast=[float(getattr(src.optics, "q0", 0.1))],
                                             rlnImagePixelSize=[round(apix_out, 5)], rlnImageSize=[b_out],
                                             rlnImageDimensionality=[2]))
        p = p.drop(columns=[c for c in ("rlnMagnification", "rlnDetectorPixelSize", "rlnVoltage", "rlnSphericalAberration",
                                        "rlnAmplitudeContrast", "rlnImagePixelSize") if c in p])   # (now in optics)
        p["rlnOpticsGroup"] = 1
    _star(os.path.join(out, "particles.star"), dict(blocks, particles=p))
    keys_bin = np.array([_name_key(n) for n in names])
    np.savez(os.path.join(out, "truth.npz"), key_bin=keys_bin, key_orig=np.asarray(keys_orig), **truth)
    meta = dict(meta, n=int(N), box=int(b_out), apix=round(apix_out, 5), box_in=int(B), apix_in=round(src.apix, 5))
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)


def _even_box(B, apix, target):
    b = int(round(B * apix / target / 2)) * 2
    return min(B, max(32, b))


def prep_panel(a):
    from celeris.empiar import deposited_key
    from celeris.jobs import particle_source
    from celeris.project import Project
    import panel_run as pr
    res = json.load(open(a.project.rstrip("/") + ".json"))
    o = res["orientation"]
    cfg = pr.entry_cfg(a.panel, a.entry, a.project)
    d = float(cfg["diameter_a"])
    dep, info = pr.read_deposited(cfg)
    P = Project(a.project)
    ex = P.job(a.extract)
    src = particle_source(P, ex.id)
    parts = src.parts
    pt = P.particles(ex)
    pos = {int(u): (float(x), float(y), int(m)) for u, x, y, m in zip(pt["uid"], pt["x_a"], pt["y_a"], pt["movie_id"])}
    xy = np.array([pos[int(u)][:2] for u in parts["celUid"]])
    mv = np.array([pos[int(u)][2] for u in parts["celUid"]])
    mics = P.micrographs(P.ancestor(ex, "MotionCtf"))
    key2mid = {deposited_key(s): int(m) for s, m in zip(mics["stem"], mics["movie_id"])}
    wh = {int(m): (float(nx) * float(ap), float(ny) * float(ap))
          for m, nx, ny, ap in zip(mics["movie_id"], mics["nx"], mics["ny"], mics["apix"])}
    pts = dep[["x_a", "y_a"]].to_numpy(np.float64)
    mids = np.array([key2mid.get(k, -1) for k in dep["key"]])
    label = np.zeros(len(parts), np.int8)
    drow = np.full(len(parts), -1)
    offs = {}
    for m in set(mids[mids >= 0]):
        m = int(m)
        W, H = wh[m]
        q = pr.apply_map(pts[mids == m] * o["scale"], o["best"], W, H)
        sel = np.flatnonzero(mv == m)
        ia, ib, _ = pr.match(q, xy[sel], d / 4)
        offs[m] = (np.median(xy[sel][ib] - q[ia], 0) if len(ia) >= 10 else None, q, sel)
    allo = [v[0] for v in offs.values() if v[0] is not None]
    g = np.median(np.stack(allo), 0) if allo else np.zeros(2)
    for m, (off, q, sel) in offs.items():
        q = q + (off if off is not None else g)
        ia, ib, _ = pr.match(q, xy[sel], d / 4)
        label[sel[ib]] = 1
        drow[sel[ib]] = np.flatnonzero(mids == m)[ia]
    on = np.isin(mv, list(offs))                      # micrographs with deposited particles: the others are unscored
    label[~on] = -1
    ang = {k: np.full(len(parts), np.nan) for k in ("rot", "tilt", "psi")}
    if info.get("poses"):
        ok = drow >= 0
        for k in ang:
            ang[k][ok] = dep[k].to_numpy(np.float64)[drow[ok]]
    b = _even_box(src.box, src.apix, a.apix)
    keys = np.array([_name_key(n) for n in src.image_names()])
    meta = dict(case=a.case, kind="picks", diameter_a=d, sym=cfg["sym"], orientation=o["best"],
                reflection=bool(o.get("reflection")), labelled=int((label >= 0).sum()), real=int((label == 1).sum()),
                junk=int((label == 0).sum()), posed=int(np.isfinite(ang["rot"]).sum()),
                deposited_on_our_micrographs=int((mids >= 0).sum()))
    write_prepared(a.dir, src, parts, b, keys, dict(label=label, **ang), meta)


def prep_star(a):
    from celeris.sources import open_source
    from celeris.star import read_star
    src = open_source(a.star, a.project_dir or None)
    parts = src.parts
    keys = np.array([_name_key(n) for n in parts["rlnImageName"]])
    ang = {k: np.full(len(parts), np.nan) for k in ("rot", "tilt", "psi")}
    if a.ref_star:
        bl = read_star(a.ref_star)
        ref = bl["particles"] if "particles" in bl else next(v for v in bl.values() if hasattr(v, "columns")
                                                             and "rlnImageName" in v)
        rk = {_name_key(n): i for i, n in enumerate(ref["rlnImageName"])}
        idx = np.array([rk.get(k, -1) for k in keys])
        ok = idx >= 0
        for k, c in (("rot", "rlnAngleRot"), ("tilt", "rlnAngleTilt"), ("psi", "rlnAnglePsi")):
            ang[k][ok] = ref[c].to_numpy(np.float64)[idx[ok]]
    label = np.ones(len(parts), np.int8)
    b = _even_box(src.box, src.apix, a.apix)
    meta = dict(case=a.case, kind="particles", diameter_a=a.diameter, sym=a.sym, posed=int(np.isfinite(ang["rot"]).sum()))
    write_prepared(a.dir, src, parts, b, keys, dict(label=label, **ang), meta)


def mix(a):
    """Label-1 particles of several prepared sets (one pixel size), N_i of each, cut to the smallest box, shuffled."""
    import mrcfile
    import pandas as pd
    from celeris.export import _star
    from celeris.star import read_star
    rng = np.random.default_rng(a.seed)
    os.makedirs(os.path.join(a.dir, "stacks"), exist_ok=True)
    sets = [(s.rsplit(":", 1)[0], int(s.rsplit(":", 1)[1])) for s in a.part]
    metas = [json.load(open(os.path.join(d, "meta.json"))) for d, _ in sets]
    if max(m["apix"] for m in metas) - min(m["apix"] for m in metas) > 0.01 * metas[0]["apix"]:
        raise SystemExit(f"pixel sizes differ: {[m['apix'] for m in metas]}")
    b = min(m["box"] for m in metas)
    tabs, opts, imgs, lab, keys, ang = [], [], [], [], [], {k: [] for k in ("rot", "tilt", "psi")}
    for g, ((d, n), m) in enumerate(zip(sets, metas)):
        t = np.load(os.path.join(d, "truth.npz"), allow_pickle=True)
        bl = read_star(os.path.join(d, "particles.star"))
        p = bl["particles"].reset_index(drop=True)
        take = np.sort(rng.choice(np.flatnonzero(t["label"] == 1), n, replace=False))
        c = (m["box"] - b) // 2
        names = p["rlnImageName"].to_numpy()[take]
        part = np.empty((len(take), b, b), np.float32)
        for f in sorted(set(x.split("@", 1)[1] for x in names)):
            j = np.flatnonzero([x.split("@", 1)[1] == f for x in names])
            sl = [int(names[i].split("@", 1)[0]) - 1 for i in j]
            with mrcfile.mmap(os.path.join(d, f), permissive=True) as mm:
                part[j] = _normalise(np.asarray(mm.data[sl], np.float32)[:, c:c + b, c:c + b])
        imgs.append(part)
        q = p.iloc[take].copy()
        q["rlnOpticsGroup"] = g + 1
        tabs.append(q)
        op = bl["optics"].copy().iloc[:1]
        op["rlnOpticsGroup"], op["rlnOpticsGroupName"], op["rlnImageSize"] = g + 1, f"opticsGroup{g + 1}", b
        opts.append(op)
        lab.append(np.full(len(take), g + 1, np.int8))
        keys.append(t["key_bin"][take])
        for k in ang:
            ang[k].append(t[k][take])
    order = rng.permutation(sum(len(x) for x in lab))      # shuffled, so every stack file holds every component
    allp = pd.concat(tabs, ignore_index=True).iloc[order].reset_index(drop=True)
    stack = np.concatenate(imgs)[order]
    lab, keys = np.concatenate(lab)[order], np.concatenate(keys)[order]
    ang = {k: np.concatenate(v)[order] for k, v in ang.items()}
    per, names = 5000, []
    for f in range(0, len(stack), per):
        fn = f"stacks/s{f // per:03d}.mrcs"
        with mrcfile.new(os.path.join(a.dir, fn), overwrite=True) as mm:
            mm.set_data(stack[f:f + per])
            mm.voxel_size = metas[0]["apix"]
        names += [f"{i + 1:06d}@{fn}" for i in range(len(stack[f:f + per]))]
    allp["rlnImageName"] = names
    _star(os.path.join(a.dir, "particles.star"), dict(optics=pd.concat(opts, ignore_index=True), particles=allp))
    np.savez(os.path.join(a.dir, "truth.npz"), key_bin=np.array([_name_key(n) for n in names]), key_orig=keys,
             label=lab, **ang)
    meta = dict(case=a.case, kind="mixture", parts=[dict(case=m["case"], n=int((lab == g + 1).sum()), sym=m["sym"],
                                                         diameter_a=m["diameter_a"]) for g, m in enumerate(metas)],
                diameter_a=max(m["diameter_a"] for m in metas), sym="C1", n=int(len(lab)), box=int(b),
                apix=metas[0]["apix"])
    json.dump(meta, open(os.path.join(a.dir, "meta.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)


# ------------------------------------------------------------------------------------------------ arms
def _rows_of(dir_, keys):
    t = np.load(os.path.join(dir_, "truth.npz"), allow_pickle=True)
    pos = {k: i for i, k in enumerate(t["key_bin"])}
    pos_o = {k: i for i, k in enumerate(t["key_orig"])}
    r = np.array([pos.get(k, pos_o.get(k, -1)) for k in keys])
    return r, len(t["key_bin"])


def _save_arm(dir_, label, keys, cls, psi, t, rec):
    rows, N = _rows_of(dir_, keys)
    ok = rows >= 0
    C, Ps, T = np.full(N, -1, np.int32), np.zeros(N, np.float32), np.zeros((N, 2), np.float32)
    C[rows[ok]], Ps[rows[ok]], T[rows[ok]] = cls[ok], psi[ok], t[ok]
    os.makedirs(os.path.join(dir_, "arms"), exist_ok=True)
    np.savez(os.path.join(dir_, "arms", f"{label}.npz"), cls=C, psi=Ps, t=T)
    rec = dict(rec, matched=int(ok.sum()), of=int(len(keys)), rows=int(N))
    json.dump(rec, open(os.path.join(dir_, "arms", f"{label}.json"), "w"), indent=1)
    print(json.dumps(rec), flush=True)


def _from_cs(cs_path):
    cs = np.load(cs_path)
    keys = np.array([_key(p, i) for p, i in zip(cs["blob/path"], cs["blob/idx"])])
    ps = cs["blob/psize_A"].astype(np.float64)
    return (keys, cs["alignments2D/class"].astype(np.int32), -np.degrees(cs["alignments2D/pose"]).astype(np.float32),
            (-cs["alignments2D/shift"] * ps[:, None]).astype(np.float32))


def arm_celeris(a):
    import celeris as cel
    from celeris import export, jobs
    from celeris.project import Project
    meta = json.load(open(os.path.join(a.dir, "meta.json")))
    root = os.path.join(a.dir, "arms", f"{a.label}_prj")
    prj = cel.open(root, create=True)
    parts = prj.run("ImportParticles", label="sep_particles", log=False, inline=True,
                    path=os.path.join(os.path.abspath(a.dir), "particles.star"), particle_a=meta["diameter_a"])
    engine = json.loads(a.engine)
    base = jobs.class2d_params
    from celeris import jobs_class2d, jobs_initial  # (split: patched where used)
    jobs.class2d_params = jobs_class2d.class2d_params = \
        jobs_initial.class2d_params = lambda s, src=None: dict(base(s, src), **engine)
    t0 = time.time()
    r = prj.run("Class2D", particles=parts, n_classes=a.k, gpus="auto", label=a.label, log=print, inline=True,
                **json.loads(a.settings))
    wall = time.time() - t0
    from celeris import jobs_class2d, jobs_initial  # (split: patched where used)
    jobs.class2d_params = jobs_class2d.class2d_params = jobs_initial.class2d_params = base
    P = Project(root)
    arr = export.cryosparc_array(P, P.job(int(r.id)))
    cs_path = os.path.join(a.dir, "arms", f"{a.label}.cs")
    export.write_cs(os.path.abspath(cs_path), arr)
    s = r.summary or {}
    keys, cls, psi, t = _from_cs(cs_path)
    _save_arm(a.dir, a.label, keys, cls, psi, t, dict(
        program="Celeris", arguments=public_arguments(a, meta.get("case")), engine=engine,
        settings=json.loads(a.settings), seconds=s.get("seconds"), wall_s=round(wall, 1),
        classes=s.get("classes") or s.get("K"), commit=os.environ.get("CELERIS_COMMIT", ""),
        gpu=os.environ.get("GPU_NAME", "")))


def arm_relion(a):
    """RELION Class2D as its GUI writes it (VDAM, 200 mini-batch iterations; --em: the EM algorithm, 25 iterations),
    psi 6 deg x oversampling, offsets 5 px range / 1 px step (GUI defaults), on the prepared star; mask diameter 1.25 x
    the particle diameter (Class2D's own default mask)."""
    from celeris.star import read_star
    meta = json.load(open(os.path.join(a.dir, "meta.json")))
    out = os.path.join(a.dir, "arms", f"{a.label}_relion")
    os.makedirs(out, exist_ok=True)
    exe = os.path.join(a.relion, "relion_refine") if a.relion else "relion_refine"
    algo = ["--iter", "25"] if a.em else ["--grad", "--class_inactivity_threshold", "0.1", "--grad_write_iter", "10",
                                          "--iter", "200"]
    cmd = [exe, "--o", os.path.join("arms", f"{a.label}_relion", "run"), *algo, "--i", "particles.star",
           "--dont_combine_weights_via_disc", "--preread_images", "--pool", "30", "--pad", "2", "--ctf",
           "--tau2_fudge", "2", "--particle_diameter", str(int(round(meta["diameter_a"] * 1.25))), "--K", str(a.k),
           "--flatten_solvent", "--zero_mask", "--center_classes", "--oversampling", "1", "--psi_step", "12",
           "--offset_range", "5", "--offset_step", "2", "--norm", "--scale", "--j", str(a.threads),
           "--gpu", a.gpu, "--random_seed", str(a.seed)]
    t0 = time.time()
    with open(os.path.join(out, "run.log"), "w") as lg:
        rc = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, cwd=a.dir).returncode   # (image paths: relative)
    wall = time.time() - t0
    its = sorted(int(m.group(1)) for f in os.listdir(out) for m in [re.match(r"run_it(\d+)_data\.star$", f)] if m)
    if rc or not its:
        raise SystemExit(f"relion_refine rc {rc}, iterations {its[-3:]}: see {out}/run.log")
    bl = read_star(os.path.join(out, f"run_it{its[-1]:03d}_data.star"))
    p = bl["particles"]
    keys = np.array([_name_key(n) for n in p["rlnImageName"]])
    cls = p["rlnClassNumber"].to_numpy(np.int32) - 1
    psi = -p["rlnAnglePsi"].to_numpy(np.float32)
    t = -p[["rlnOriginXAngst", "rlnOriginYAngst"]].to_numpy(np.float32)
    ver = subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
    _save_arm(a.dir, a.label, keys, cls, psi, t, dict(
        program="RELION", version=ver[0] if ver else "", algorithm="EM 25" if a.em else "VDAM 200",
        arguments=public_arguments(a, meta.get("case")),
        command=["<out>/run" if c.endswith(f"{a.label}_relion/run") else "<prepared star>" if c == "particles.star"
                 else os.path.basename(c) for c in cmd],
        seconds=round(wall, 1), wall_s=round(wall, 1), iteration=its[-1], gpu=os.environ.get("GPU_NAME", "")))


def import_cs(a):
    meta = json.load(open(os.path.join(a.dir, "meta.json")))
    keys, cls, psi, t = _from_cs(a.cs)
    _save_arm(a.dir, a.label, keys, cls, psi, t, dict(program=a.program, arguments=public_arguments(a, meta.get("case")),
                                                      seconds=a.seconds))


# ------------------------------------------------------------------------------------------------ scores
def oracle(cls, good, K):
    """Classes ranked by their share of good particles -> (F1, precision, recall, classes, AP) of the best prefix."""
    n = np.bincount(cls, minlength=K).astype(float)
    ng = np.bincount(cls, weights=good.astype(float), minlength=K)
    o = np.argsort(-(ng / np.maximum(n, 1)), kind="stable")
    tp, sel = np.cumsum(ng[o]), np.cumsum(n[o])
    G = max(good.sum(), 1)
    prec, rec = tp / np.maximum(sel, 1), tp / G
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1))
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    r90 = float(rec[prec >= 0.9].max()) if (prec >= 0.9).any() else 0.0
    return dict(f1=round(float(f1[i]), 4), precision=round(float(prec[i]), 4), recall=round(float(rec[i]), 4),
                classes=i + 1, ap=round(ap, 4), recall_at_p90=round(r90, 4))


def ari(a, b):
    from math import comb
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    M = np.zeros((len(ua), len(ub)), np.int64)
    np.add.at(M, (ia, ib), 1)
    s = sum(comb(int(x), 2) for x in M.ravel())
    sa = sum(comb(int(x), 2) for x in M.sum(1))
    sb = sum(comb(int(x), 2) for x in M.sum(0))
    tot = comb(int(M.sum()), 2)
    e = sa * sb / max(tot, 1)
    return float((s - e) / max(0.5 * (sa + sb) - e, 1e-12)), float(M.max(1).sum() / M.sum())


def view_dirs(rot, tilt):
    r, t = np.radians(rot), np.radians(tilt)
    return np.stack([np.sin(t) * np.cos(r), np.sin(t) * np.sin(r), np.cos(t)], 1)


def sym_mats(sym):
    from celeris.abinitio import symmetry_ops
    return symmetry_ops(sym).double().numpy()


def sym_angle(U, V, ops):
    """Angle (deg) between each row of U (n, 3) and each row of V (m, 3), minimised over the point group."""
    best = -np.ones((len(U), len(V)))
    for g in ops:
        best = np.maximum(best, U @ (V @ g.T).T)
        best = np.maximum(best, U @ (V @ g).T)
    return np.degrees(np.arccos(np.clip(best, -1, 1)))


def views(cls, rot, tilt, ok, ops, K, thr=15.0, min_n=20, rare_share=0.1, seed=0):
    rng = np.random.default_rng(seed)
    v = view_dirs(rot, tilt)
    med = {}
    within = np.zeros(len(cls), bool)
    spread, wts, pure = [], [], {}
    for k in range(K):
        m = np.flatnonzero(ok & (cls == k))
        if len(m) < 3:
            continue
        s = m if len(m) <= 300 else rng.choice(m, 300, replace=False)
        A = sym_angle(v[s], v[s], ops)
        c = v[s[int(np.argmin(np.median(A, 1)))]]
        dev = sym_angle(v[m], c[None], ops)[:, 0]
        med[k] = c
        within[m] = dev <= thr
        spread.append(float(np.median(dev)))
        wts.append(len(m))
        pure[k] = (float((dev <= thr).mean()), len(m))
    good = [k for k, (f, n) in pure.items() if f >= 0.5 and n >= min_n]
    # distinct views: greedy merge of the good classes' medoids at thr (largest classes first)
    reps = []
    for k in sorted(good, key=lambda k: -pure[k][1]):
        if not reps or sym_angle(med[k][None], np.stack(reps), ops).min() > thr:
            reps.append(med[k])
    faithful = np.zeros(len(cls), bool)
    for k in good:
        m = np.flatnonzero(ok & (cls == k))
        faithful[m] = within[m]
    # rare views: particles binned on a ~thr grid of directions (Fibonacci sphere), least populated bins = 10 %
    n_ref = int(4 * np.pi / np.radians(thr) ** 2)
    i = np.arange(n_ref) + 0.5
    ph, th = np.pi * (1 + 5 ** 0.5) * i, np.arccos(1 - 2 * i / n_ref)
    R = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    idx = np.flatnonzero(ok)
    b = np.empty(len(idx), int)
    for j in range(0, len(idx), 20000):
        b[j:j + 20000] = np.argmin(sym_angle(v[idx[j:j + 20000]], R, ops), 1)
    pop = np.bincount(b, minlength=n_ref)
    occ = np.flatnonzero(pop > 0)
    o = occ[np.argsort(pop[occ], kind="stable")]
    cum = np.cumsum(pop[o])
    rare_bins = o[: int(np.searchsorted(cum, rare_share * len(idx))) + 1]
    rare = np.zeros(len(cls), bool)
    rare[idx[np.isin(b, rare_bins)]] = True
    return dict(posed=int(ok.sum()), spread_deg=round(float(np.average(spread, weights=wts)), 2) if wts else None,
                within15=round(float(within[ok].mean()), 4), view_pure_classes=len(good), distinct_views=len(reps),
                faithful=round(float(faithful[ok].mean()), 4), rare_particles=int(rare.sum()),
                rare_bins=int(len(rare_bins)), rare_faithful=round(float(faithful[rare].mean()), 4) if rare.any() else None,
                occupied_bins=int(len(occ)))


def psi_consistency(cls, psi_int, psi3, tilt, ok, period):
    keep = ok & (tilt % 360 > 20) & (tilt % 360 < 160)
    p2 = -psi_int[keep]                                        # RELION's psi of the 2D alignment
    p3, c = psi3[keep], cls[keep]
    nb = int(round(period))

    def score(sign):
        good = 0
        for k in np.unique(c):
            sel = c == k
            d = (p2[sel] - sign * p3[sel]) % period
            h = np.histogram(d, bins=nb, range=(0, period))[0]
            mode = np.argmax(np.convolve(np.r_[h[-5:], h, h[:5]], np.ones(11), "valid")) + 0.5
            dev = (d - mode + period / 2) % period - period / 2
            good += int(np.sum(np.abs(dev) < 10))
        return good / max(keep.sum(), 1)
    return round(max(score(1), score(-1)), 4)


def frc(dir_, cls, psi, t, diameter, per_class=500, seed=0, dev="cuda"):
    """evaluate_cs's per-class half-set FRC 0.143 on the prepared stack."""
    import torch
    import torch.nn.functional as F
    from celeris.engine import TWO_PI, ctf_2d, freqs, rot_grid, soft_circle, upsample2
    from celeris.sources import open_source
    src = open_source(os.path.join(dir_, "particles.star"))
    rng = np.random.default_rng(seed)
    ks = [k for k in np.unique(cls) if k >= 0 and (cls == k).sum() >= 4]
    sel = np.sort(np.concatenate([rng.choice(np.flatnonzero(cls == k), min(per_class, (cls == k).sum()), replace=False)
                                  for k in ks]))
    src.subset(sel)
    imgs = src.read_all()
    c_sel, ps_all, t_all = cls[sel], psi[sel], t[sel]
    B, box = src.box, src.box * src.apix
    fy, fx = freqs(B, dev)
    r = torch.arange(B, device=dev, dtype=torch.float32) - B // 2
    rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    rad = diameter / 2 / src.apix
    mask = soft_circle(B, rad, 0.05 * B, dev)
    bg = rr > rad
    shell = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().clamp_(max=B // 2)
    res, n = [], []
    for k in ks:
        idx = np.flatnonzero(c_sel == k)
        halves = []
        for h in (idx[0::2], idx[1::2]):
            x = torch.tensor(imgs[h], device=dev)
            xb = x[:, bg]
            x = (x - xb.mean(1)[:, None, None]) / xb.std(1).clamp_min(1e-6)[:, None, None]
            X = torch.fft.rfft2(x * mask, norm="forward")
            ctfp = torch.tensor(src.ctf[h], dtype=torch.float32, device=dev)
            p_ = torch.tensor(ps_all[h], device=dev)
            tt = torch.tensor(t_all[h], device=dev)
            y = ctf_2d(ctfp, src.optics, fy, fx, box) * X * torch.exp(
                1j * TWO_PI / box * (fx[None, None] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
            al = F.grid_sample(upsample2(y, B)[:, None], rot_grid(-p_, B, 2 * B), align_corners=False)[:, 0].sum(0)
            den = (ctf_2d(ctfp, src.optics, fy, fx, box, ang_offset_deg=p_) ** 2).sum(0)
            halves.append(torch.fft.rfft2(al, norm="forward") / (den + 0.1 * den.mean()))
        p, q = halves
        sh = shell.flatten()
        cr = torch.zeros(B // 2 + 1, device=dev).index_add_(0, sh, (p * q.conj()).real.flatten())
        pp = torch.zeros(B // 2 + 1, device=dev).index_add_(0, sh, (p.abs() ** 2).flatten())
        qq = torch.zeros(B // 2 + 1, device=dev).index_add_(0, sh, (q.abs() ** 2).flatten())
        f = (cr / (torch.sqrt(pp) * torch.sqrt(qq)).clamp_min(1e-30)).cpu().numpy()
        below = np.flatnonzero(f[2:] < 0.143)
        res.append(box / (below[0] + 2 if len(below) else B // 2))
        n.append(int((cls == k).sum()))
    res, n = np.array(res), np.array(n)
    return dict(frc_weighted_a=round(float(np.average(res, weights=n)), 2), frc_median_a=round(float(np.median(res)), 2),
                frc_best_a=round(float(res.min()), 2), share_le10=round(float(n[res <= 10].sum() / n.sum()), 4))


def score(a):
    meta = json.load(open(os.path.join(a.dir, "meta.json")))
    t = np.load(os.path.join(a.dir, "truth.npz"), allow_pickle=True)
    arm = np.load(os.path.join(a.dir, "arms", f"{a.label}.npz"))
    rec = json.load(open(os.path.join(a.dir, "arms", f"{a.label}.json")))
    cls, lab = arm["cls"], t["label"].astype(int)
    on = cls >= 0
    K = int(cls.max()) + 1
    pops = np.bincount(cls[on], minlength=K)
    pr = pops[pops > 0] / on.sum()
    out = dict(case=meta.get("case"), label=a.label, program=rec.get("program"), seconds=rec.get("seconds"),
               classified=int(on.sum()), of=int(len(cls)), classes_used=int((pops > 0).sum()),
               classes_ge20=int((pops >= 20).sum()), effective_classes=round(float(np.exp(-(pr * np.log(pr)).sum())), 1))
    sc = on & (lab >= 0)
    if meta["kind"] == "picks":
        out["junk"] = oracle(cls[sc], lab[sc] == 1, K)
        out["junk"]["real_share"] = round(float((lab[sc] == 1).mean()), 4)
    if meta["kind"] == "mixture":
        out["mixture"] = dict(zip(("ari", "purity"), (round(x, 4) for x in ari(cls[on], lab[on]))))
        for g in np.unique(lab[on]):
            out["mixture"][f"part{g}"] = dict(share=round(float((lab[on] == g).mean()), 4), **oracle(cls[on], lab[on] == g, K))
    ok = on & (lab >= 1) & np.isfinite(t["rot"])
    if ok.sum() >= 100 and meta["kind"] != "mixture":
        ops = sym_mats(meta.get("sym") or "C1")
        out["views"] = views(cls, t["rot"], t["tilt"], ok, ops, K)
        per = 180.0 if (meta.get("sym") or "C1").upper().startswith("D") else 360.0
        out["views"]["psi_within10"] = psi_consistency(cls, arm["psi"], t["psi"], t["tilt"], ok, per)
    elif meta["kind"] == "mixture" and ok.sum() >= 100:
        for g in np.unique(lab[on]):
            part = meta["parts"][g - 1]
            okg = ok & (lab == g)
            if okg.sum() >= 100:
                out["mixture"][f"part{g}"]["views"] = views(cls, t["rot"], t["tilt"], okg, sym_mats(part["sym"]), K)
    if a.frc:
        out["frc"] = frc(a.dir, cls, arm["psi"], arm["t"], a.frc_diameter or meta["diameter_a"] * 1.25)
    json.dump(out, open(os.path.join(a.dir, "arms", f"{a.label}.score.json"), "w"), indent=1)
    print(json.dumps(out), flush=True)


def diag(a):
    """Where each arm's classes lose (printed and DIR/arms/L.diag.json): real particles (picks) - the share of them in
    clean classes (>= 50 % real, >= 20 members), the classes that hold 80 % of them, the real share of the class a real
    particle sits in (median); posed real particles - the share in a view-pure class, in a class whose medoid is > 30
    deg from their own direction (merged into another view), and the same for the rarest views."""
    meta = json.load(open(os.path.join(a.dir, "meta.json")))
    t = np.load(os.path.join(a.dir, "truth.npz"), allow_pickle=True)
    lab = t["label"].astype(int)
    for label in a.label.split(","):
        arm = np.load(os.path.join(a.dir, "arms", f"{label}.npz"))
        cls = arm["cls"]
        on = cls >= 0
        K = int(cls.max()) + 1
        out = dict(case=meta.get("case"), label=label)
        if meta["kind"] == "picks":
            sc = on & (lab >= 0)
            n = np.bincount(cls[sc], minlength=K)
            r = np.bincount(cls[sc], weights=(lab[sc] == 1).astype(float), minlength=K)
            share = r / np.maximum(n, 1)
            clean = (share >= 0.5) & (n >= 20)
            o = np.argsort(-r)
            need = int(np.searchsorted(np.cumsum(r[o]) / r.sum(), 0.8) + 1)
            real = sc & (lab == 1)
            out.update(real_in_clean=round(float(r[clean].sum() / r.sum()), 4), clean_classes=int(clean.sum()),
                       classes_for_80pct_real=need, median_real_share_seen=round(float(np.median(share[cls[real]])), 3),
                       max_class_real_share=round(float(share[n >= 20].max()), 3))
        ok = on & (lab >= 1) & np.isfinite(t["rot"])
        if ok.sum() >= 100 and meta["kind"] != "mixture":
            ops = sym_mats(meta.get("sym") or "C1")
            v = view_dirs(t["rot"], t["tilt"])
            rng = np.random.default_rng(0)
            med, pure = {}, {}
            dev = np.full(len(cls), np.nan)
            for k in range(K):
                m = np.flatnonzero(ok & (cls == k))
                if len(m) < 3:
                    continue
                s_ = m if len(m) <= 300 else rng.choice(m, 300, replace=False)
                c = v[s_[int(np.argmin(np.median(sym_angle(v[s_], v[s_], ops), 1)))]]
                dev[m] = sym_angle(v[m], c[None], ops)[:, 0]
                pure[k] = (dev[m] <= 15).mean() >= 0.5 and len(m) >= 20
            vp = np.array([pure.get(int(k), False) for k in cls]) & ok
            far = ok & (dev > 30)
            vv = views(cls, t["rot"], t["tilt"], ok, ops, K)
            # the rare set as views() draws it
            n_ref = int(4 * np.pi / np.radians(15.0) ** 2)
            i = np.arange(n_ref) + 0.5
            ph, th = np.pi * (1 + 5 ** 0.5) * i, np.arccos(1 - 2 * i / n_ref)
            R = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
            idx = np.flatnonzero(ok)
            b = np.concatenate([np.argmin(sym_angle(v[idx[j:j + 20000]], R, ops), 1) for j in range(0, len(idx), 20000)])
            pop = np.bincount(b, minlength=n_ref)
            occ = np.flatnonzero(pop > 0)
            oo = occ[np.argsort(pop[occ], kind="stable")]
            rare_bins = oo[: int(np.searchsorted(np.cumsum(pop[oo]), 0.1 * len(idx))) + 1]
            rare = np.zeros(len(cls), bool)
            rare[idx[np.isin(b, rare_bins)]] = True
            out.update(in_view_pure_class=round(float(vp[ok].mean()), 4), merged_gt30=round(float(far[ok].mean()), 4),
                       rare_in_view_pure=round(float(vp[rare].mean()), 4), rare_merged_gt30=round(float(far[rare].mean()), 4),
                       rare_faithful=vv["rare_faithful"])
        json.dump(out, open(os.path.join(a.dir, "arms", f"{label}.diag.json"), "w"), indent=1)
        print(json.dumps(out), flush=True)


def collect(a):
    """Every case's meta and every arm's record and scores under a.dir (cases/<case>/) -> one JSON (a.out) holding no
    paths: arguments were written through public_record.public_arguments; leftovers() flags anything path-like."""
    from public_record import leftovers
    out = dict(what="Class2D separation scoreboard (benchmark record class2d-separation-2026-11), written by "
                    "class2d_separation.py collect", cases={}, arms=[])
    for c in sorted(os.listdir(a.dir)):
        d = os.path.join(a.dir, c)
        if not os.path.exists(os.path.join(d, "meta.json")):
            continue
        m = json.load(open(os.path.join(d, "meta.json")))
        m.pop("orientation", None)
        out["cases"][c] = m
        arms = os.path.join(d, "arms")
        for f in sorted(os.listdir(arms)) if os.path.isdir(arms) else []:
            if f.endswith(".score.json"):
                lab = f[:-len(".score.json")]
                r = json.load(open(os.path.join(arms, lab + ".json")))
                dg = os.path.join(arms, lab + ".diag.json")
                out["arms"].append(dict(case=c, label=lab, record=r, scores=json.load(open(os.path.join(arms, f))),
                                        **({"diag": json.load(open(dg))} if os.path.exists(dg) else {})))
    for w, v in leftovers(out):
        print("path-like:", w, str(v)[:80])
    json.dump(out, open(a.out, "w"), indent=1)
    print(len(out["arms"]), "arms of", len(out["cases"]), "cases")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prep-panel", "prep-star", "mix", "celeris", "relion", "import-cs", "score",
                                    "collect", "diag"))
    ap.add_argument("dir")
    ap.add_argument("--panel", default="")
    ap.add_argument("--entry", default="")
    ap.add_argument("--project", default="")
    ap.add_argument("--extract", type=int, default=0)
    ap.add_argument("--star", default="")
    ap.add_argument("--project-dir", default="")
    ap.add_argument("--ref-star", default="")
    ap.add_argument("--diameter", type=float, default=0.0)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--apix", type=float, default=2.5)
    ap.add_argument("--case", default=None)
    ap.add_argument("--part", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="arm")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--engine", default="{}")
    ap.add_argument("--settings", default="{}")
    ap.add_argument("--relion", default="")
    ap.add_argument("--em", action="store_true")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cs", default="")
    ap.add_argument("--program", default="cryoSPARC")
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--frc", action="store_true")
    ap.add_argument("--frc-diameter", type=float, default=0.0)
    ap.add_argument("--out", default="", help="collect: the record to write")
    a = ap.parse_args()
    if a.cmd == "relion" and a.seed == 0:
        a.seed = 1
    dict(**{"prep-panel": prep_panel, "prep-star": prep_star, "mix": mix, "celeris": arm_celeris, "relion": arm_relion,
            "import-cs": import_cs, "score": score, "collect": collect, "diag": diag})[a.cmd](a)


if __name__ == "__main__":
    main()

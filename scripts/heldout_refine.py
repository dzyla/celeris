# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Held-out refinement benchmark (E1): Celeris Refine3D vs RELION 5 Refine3D vs cryoSPARC NU refinement on public sets
that neither Celeris nor cryoSPARC was developed on (records/benchmarks/heldout-refine.md; the frozen list:
records/data/heldout-refine-sets.json).

    python scripts/heldout_refine.py fetch SET                 # EMPIAR files + model + EMDB map into ROOT/data/SET
    python scripts/heldout_refine.py prep SET                  # particles.star (poses stripped), start.mrc, seeds
    python scripts/heldout_refine.py celeris SET SEED [--gpu 0]
    python scripts/heldout_refine.py relion SET SEED [--gpu 0]
    python scripts/heldout_refine.py cryosparc SET SEED --cs CONFIG   # on the cryoSPARC master's host (cryosparc-tools)
    python scripts/heldout_refine.py score SET [--gpu 0]       # csbench_score (one mask, one docking) + relion_postprocess
    python scripts/heldout_refine.py record OUT.json           # every row and score, paths removed

Environment: HELDOUT_ROOT (data/, prep/, celeris/, relion/, cryosparc/, score/, rows.jsonl), HELDOUT_RELION (bin of
RELION 5; its environment script HELDOUT_RELION_ENV is sourced when given). Celeris = this checkout on PYTHONPATH.

Same for all three programs per set and seed: the particle rows (prep's particles.star: the deposited particles, poses
and classes removed, CTF kept), the start map (the deposited EMDB map resampled to the particle grid and low-passed to
30 A), the symmetry (the EMDB entry's), the particle diameter (the set's diameter_a). Seeds: RELION --random_seed S,
cryoSPARC random_seed S; Celeris has no seed setting and its half split is a hash of micrograph path and position, so
seed S > 1 prefixes the micrograph names with "seedS/" in Celeris's copy of the star (the split changes, nothing else).
Each program at its defaults otherwise: Celeris Refine3D (mask auto, pad auto), RELION 5 Refine3D GUI defaults (3 MPI
ranks, 6 threads, one GPU, no solvent mask, Blush off, --ini_high 30 --firstiter_cc), cryoSPARC NU refinement defaults
(dynamic mask; initial low-pass 30 A).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("HELDOUT_ROOT", "<run dir>")
RELION = os.environ.get("HELDOUT_RELION", "")
RELION_ENV = os.environ.get("HELDOUT_RELION_ENV", "")
SETS_FILE = os.path.join(HERE, "..", "records", "data", "heldout-refine-sets.json")
EMPIAR = "https://ftp.ebi.ac.uk/empiar/world_availability"
START_LOWPASS_A = 30.0


def _entry_relative(v):
    """'<EMPIAR-N>/data/x' (the public form of the committed list) -> 'data/x' (relative to the downloaded entry)."""
    return re.sub(r"^<EMPIAR-\d+>/", "", v) if isinstance(v, str) else v


def sets():
    out = {}
    for s in json.load(open(SETS_FILE))["sets"]:
        s = dict(s)
        for k in ("meta", "join"):
            if s.get(k):
                s[k] = _entry_relative(s[k])
        if s.get("fetch"):
            s["fetch"] = [_entry_relative(x) for x in s["fetch"]]
        if isinstance(s.get("images"), dict):       # {"mode", "args"} -> the driver's "mode:arg[=arg]"
            s["images"] = s["images"]["mode"] + ":" + "=".join(_entry_relative(x) for x in s["images"]["args"])
        out[s["key"]] = s
    return out


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def sh(cmd, env=None, cwd=None, out=None):
    log("$", cmd if isinstance(cmd, str) else " ".join(map(shlex.quote, cmd)))
    with open(out, "w") if out else open(os.devnull, "w") as f:
        p = subprocess.run(cmd, shell=isinstance(cmd, str), env=env, cwd=cwd, stdout=f if out else subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True, executable="/bin/bash" if isinstance(cmd, str) else None)
    if p.returncode:
        raise SystemExit(f"failed ({p.returncode}): {cmd}\n{(p.stdout or '')[-3000:]}")
    return p.stdout or ""


def row(r):
    r = dict(r, t=time.strftime("%F %T"))
    with open(os.path.join(ROOT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(r) + "\n")
    log("ROW", r)


def rows(**match):
    p = os.path.join(ROOT, "rows.jsonl")
    out = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
    return [r for r in out if not r.get("superseded") and all(r.get(k) == v for k, v in match.items())]


def gpu_info():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,uuid", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=30).stdout.strip().splitlines()
    except Exception:
        return []


# ----------------------------------------------------------------------------------------------------------- fetch
def fetch(a):
    """The EMDB map and the PDB model of a set (the EMPIAR files: an lftp mirror of the set's `fetch` sub-paths into
    data/SET/<EMPIAR id>/, run beside this script)."""
    s = sets()[a.set]
    d = os.path.join(ROOT, "data", a.set)
    os.makedirs(d, exist_ok=True)
    emd = s["emdb"].split("-")[1]
    mp = os.path.join(d, f"emd_{emd}.map.gz")
    if not os.path.exists(mp):
        sh(f"lftp -c 'set net:max-retries 20; pget -n 2 https://files.rcsb.org/pub/emdb/structures/EMD-{emd}/map/"
           f"emd_{emd}.map.gz -o {mp}'")
    cif = os.path.join(d, f"{s['pdb'].lower()}.cif")
    if not os.path.exists(cif):
        sh(f"wget -q -O {cif} https://files.rcsb.org/download/{s['pdb'].lower()}.cif")
    row(dict(set=a.set, step="fetch", map_mb=round(os.path.getsize(mp) / 1e6, 1), model=s["pdb"]))


# ------------------------------------------------------------------------------------------------------------ prep
POSE_COLS = ("rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi", "rlnOriginX", "rlnOriginY", "rlnOriginXAngst",
             "rlnOriginYAngst", "rlnRandomSubset")
OPTICS_COLS = ("rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast", "rlnImagePixelSize", "rlnImageSize",
               "rlnMicrographPixelSize", "rlnOpticsGroupName")


def _read_cs(path, root):
    """A cryoSPARC particle .cs as RELION columns (image names into root; images white = data x -blob/sign)."""
    import numpy as np
    import pandas as pd
    a = np.load(path)
    f = a.dtype.names
    dec = lambda x: x.decode() if isinstance(x, bytes) else str(x)              # noqa: E731
    paths = [dec(x).lstrip(">") for x in a["blob/path"]]
    p = pd.DataFrame({"rlnImageName": [f"{int(i) + 1}@{os.path.join(root, q)}" for i, q in zip(a["blob/idx"], paths)]})
    p["rlnDefocusU"] = a["ctf/df1_A"].astype(float)
    p["rlnDefocusV"] = a["ctf/df2_A"].astype(float)
    p["rlnDefocusAngle"] = np.degrees(a["ctf/df_angle_rad"].astype(float))
    if "ctf/phase_shift_rad" in f and np.any(a["ctf/phase_shift_rad"] != 0):
        p["rlnPhaseShift"] = np.degrees(a["ctf/phase_shift_rad"].astype(float))
    if "ctf/bfactor" in f and np.any(a["ctf/bfactor"] != 0):
        p["rlnCtfBfactor"] = a["ctf/bfactor"].astype(float)
    if "location/micrograph_path" in f:
        p["rlnMicrographName"] = [dec(x) for x in a["location/micrograph_path"]]
        sh = a["location/micrograph_shape"]
        p["rlnCoordinateX"] = a["location/center_x_frac"] * sh[:, 1]
        p["rlnCoordinateY"] = a["location/center_y_frac"] * sh[:, 0]
    p["rlnOpticsGroup"] = 1
    box = int(a["blob/shape"][0][0])
    opt = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1],
                            rlnVoltage=[float(a["ctf/accel_kv"][0])], rlnSphericalAberration=[float(a["ctf/cs_mm"][0])],
                            rlnAmplitudeContrast=[float(a["ctf/amp_contrast"][0])],
                            rlnImagePixelSize=[float(a["blob/psize_A"][0])], rlnImageSize=[box], rlnImageDimensionality=[2]))
    if "location/micrograph_psize_A" in f:
        opt["rlnMicrographPixelSize"] = [float(a["location/micrograph_psize_A"][0])]
    sign = -np.asarray(a["blob/sign"], np.float32) if "blob/sign" in f else np.ones(len(a), np.float32)
    poses = None
    if "alignments3D/pose" in f:          # Celeris's reading (sources.CryosparcSource.poses): A = R^T, origin = +shift
        import torch
        from scipy.spatial.transform import Rotation
        from celeris.abinitio import matrix_to_euler
        Rm = Rotation.from_rotvec(a["alignments3D/pose"].astype(np.float64)).as_matrix()
        rot, tilt, psi = matrix_to_euler(torch.as_tensor(np.ascontiguousarray(Rm.transpose(0, 2, 1))))
        sa = a["alignments3D/shift"].astype(np.float64) * a["alignments3D/psize_A"].astype(np.float64)[:, None]
        poses = dict(rlnAngleRot=rot.numpy(), rlnAngleTilt=tilt.numpy(), rlnAnglePsi=psi.numpy(),
                     rlnOriginXAngst=sa[:, 0], rlnOriginYAngst=sa[:, 1])
    return p, opt, sign, poses


def _optics_from_v30(p, stack_box):
    """RELION 3.0 star: an optics table from the per-particle columns."""
    import pandas as pd
    g = lambda k, dflt=None: float(p[k].iloc[0]) if k in p else dflt                # noqa: E731
    apix = g("rlnImagePixelSize") or (g("rlnDetectorPixelSize") * 1e4 / g("rlnMagnification"))
    opt = pd.DataFrame(dict(rlnOpticsGroupName=["opticsGroup1"], rlnOpticsGroup=[1], rlnVoltage=[g("rlnVoltage")],
                            rlnSphericalAberration=[g("rlnSphericalAberration")],
                            rlnAmplitudeContrast=[g("rlnAmplitudeContrast", 0.1)], rlnImagePixelSize=[apix],
                            rlnImageSize=[stack_box], rlnImageDimensionality=[2]))
    p = p.drop(columns=[c for c in ("rlnVoltage", "rlnSphericalAberration", "rlnAmplitudeContrast",
                                     "rlnDetectorPixelSize", "rlnMagnification", "rlnImagePixelSize") if c in p])
    p["rlnOpticsGroup"] = 1
    return p, opt


def _model_diameter(cif):
    import gemmi
    import numpy as np
    st = gemmi.read_structure(cif)
    xyz = np.array([a.pos.tolist() for r in st[0] for res in r for a in res])
    return 2.0 * float(np.sqrt(((xyz - xyz.mean(0)) ** 2).sum(1)).max())


def _restack(p, sign, out_dir, chunk=20000, apix=1.0):
    """Copy the rows' images into new float32 stacks (white protein); returns the new image names."""
    import mrcfile
    import numpy as np
    os.makedirs(out_dir, exist_ok=True)
    names = list(p["rlnImageName"])
    src = [(int(n.split("@", 1)[0]) - 1, n.split("@", 1)[1]) for n in names]
    out_names, open_ = [], {}
    for c0 in range(0, len(src), chunk):
        part = src[c0:c0 + chunk]
        fn = os.path.join(out_dir, f"part_{c0 // chunk:03d}.mrcs")
        imgs = None
        for k, (i, f) in enumerate(part):
            if f not in open_:
                if len(open_) > 64:
                    for m in open_.values():
                        m.close()
                    open_.clear()
                open_[f] = mrcfile.mmap(f, mode="r", permissive=True)
            d = open_[f].data
            im = np.asarray(d[i] if d.ndim == 3 else d, np.float32)
            if imgs is None:
                imgs = np.empty((len(part),) + im.shape, np.float32)
            imgs[k] = im * (sign[c0 + k] if sign is not None else 1.0)
        with mrcfile.new(fn, overwrite=True) as m:
            m.set_data(imgs)
            m.voxel_size = apix
        out_names += [f"{k + 1}@{fn}" for k in range(len(part))]
    for m in open_.values():
        m.close()
    return out_names


def _polarity(names, box, n=500):
    """Mean of the centre disc minus the edge ring of the average of n images (> 0: white protein)."""
    import mrcfile
    import numpy as np
    acc = np.zeros((box, box))
    files = {}
    for nm in names[:: max(1, len(names) // n)][:n]:
        i, f = nm.split("@", 1)
        if f not in files:
            files[f] = mrcfile.mmap(f, mode="r", permissive=True)
        d = files[f].data
        acc += d[int(i) - 1] if d.ndim == 3 else d
    y, x = np.mgrid[:box, :box] - box / 2
    r = np.hypot(x, y)
    return float(acc[r < box / 6].mean() - acc[(r > 0.4 * box) & (r < 0.5 * box)].mean()) / n


def prep(a):
    import numpy as np
    import pandas as pd
    import mrcfile
    from celeris.star import read_star, write_star
    from celeris import voltools as vt
    from celeris.maputil import read_mrc, write_mrc
    s = sets()[a.set]
    d = os.path.join(ROOT, "data", a.set, s["empiar"])
    out = os.path.join(ROOT, "prep", a.set)
    os.makedirs(out, exist_ok=True)
    mode, _, arg = s["images"].partition(":")
    meta = os.path.join(d, s["meta"])
    sign, poses = None, None
    if mode == "cs":
        p, opt, sign, poses = _read_cs(meta, os.path.join(d, arg))
    else:
        b = read_star(meta)
        p = (b.get("particles") if "particles" in b else b[[k for k in b if k != "optics"][0]]).copy()
        opt = b.get("optics")
        poses = {c: p[c].to_numpy() for c in POSE_COLS if c in p}
        if mode == "rows":
            stack = os.path.join(d, arg)
            with mrcfile.mmap(stack, mode="r", permissive=True) as m:
                nz = m.data.shape[0]
            if nz != len(p):
                raise SystemExit(f"rows mode: stack has {nz} images, star {len(p)} rows")
            p["rlnImageName"] = [f"{i + 1}@{stack}" for i in range(len(p))]
        else:
            def name(x):
                k, f = x.split("@", 1)
                if mode == "rename_all":         # every row's file is the one deposited stack
                    return f"{int(k)}@{os.path.join(d, arg)}"
                if mode == "basename":
                    f = os.path.join(d, arg, os.path.basename(f))
                elif mode == "rename":
                    old, new = arg.split("=")
                    f = os.path.join(d, new) if f == old else os.path.join(d, f)
                else:
                    f = f if os.path.isabs(f) else os.path.join(d, arg, f)
                return f"{int(k)}@{f}"
            p["rlnImageName"] = [name(x) for x in p["rlnImageName"]]
        if s.get("join"):               # micrograph names / coordinates from a star of the same stack, by image index
            jb = read_star(os.path.join(d, s["join"]))
            jp = jb.get("particles") if "particles" in jb else jb[[k for k in jb if k != "optics"][0]]
            ji = jp["rlnImageName"].str.split("@", n=1).str[0].astype(int).to_numpy()
            pi = p["rlnImageName"].str.split("@", n=1).str[0].astype(int).to_numpy()
            pos = {int(v): i for i, v in enumerate(ji)}
            rows_ = [pos[int(v)] for v in pi]
            for c in ("rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"):
                if c in jp and c not in p:
                    p[c] = jp[c].to_numpy()[rows_]
    files = sorted({x.split("@", 1)[1] for x in p["rlnImageName"]})
    missing = [f for f in files if not os.path.exists(f)]
    missing_rows = 0
    if missing:                 # stack files the entry does not hold (not deposited): their rows left out, recorded
        if len(missing) > 0.02 * len(files):
            raise SystemExit(f"{len(missing)} of {len(files)} stack files missing, e.g. {missing[:3]}")
        gone = p["rlnImageName"].str.split("@", n=1).str[1].isin(set(missing)).to_numpy()
        missing_rows = int(gone.sum())
        keep_ = ~gone
        p = p[keep_].reset_index(drop=True)
        if sign is not None:
            sign = sign[keep_]
        if poses:
            poses = {k: np.asarray(v)[keep_] for k, v in poses.items()}
        files = [f for f in files if f not in set(missing)]
    with mrcfile.mmap(files[0], mode="r", permissive=True) as m:
        box = int(m.data.shape[-1])
    if opt is None:
        p, opt = _optics_from_v30(p, box)
    if "rlnOpticsGroup" not in p:
        p["rlnOpticsGroup"] = 1
    pose_df = pd.DataFrame({k: v for k, v in (poses or {}).items()}) if poses else None
    p = p.drop(columns=[c for c in p.columns if c.startswith(("rlnAngle", "rlnOrigin")) or c in (
        "rlnClassNumber", "rlnMaxValueProbDistribution", "rlnLogLikeliContribution", "rlnNrOfSignificantSamples",
        "rlnNormCorrection", "rlnRandomSubset", "rlnGroupNumber", "rlnGroupName", "rlnImageOriginalName",
        "rlnAutopickFigureOfMerit", "rlnHelicalTubeID")])
    n_in = len(p)
    keep = np.arange(n_in)
    if s.get("subset") and n_in > s["subset"]:          # a seeded random subset of the rows (numpy seed 0)
        keep = np.sort(np.random.default_rng(0).choice(n_in, s["subset"], replace=False))
    p = p.iloc[keep].reset_index(drop=True)
    sign_k = sign[keep] if sign is not None else None
    if pose_df is not None:
        pose_df = pose_df.iloc[keep].reset_index(drop=True)
    apix = float(opt["rlnImagePixelSize"].iloc[0])
    if "rlnImageSize" not in opt:
        opt["rlnImageSize"] = box
    if "rlnImageDimensionality" not in opt:
        opt["rlnImageDimensionality"] = 2
    # the diameter rule (frozen): 1.15 x model longest dimension (+40 A membrane), up to 10 A, <= 0.9 box apix
    emd = s["emdb"].split("-")[1]
    cif = os.path.join(ROOT, "data", a.set, f"{s['pdb'].lower()}.cif")
    dmodel = _model_diameter(cif)
    diam = 1.15 * dmodel + (40.0 if s["membrane"] else 0.0)
    diam = min(float(np.ceil(diam / 10.0) * 10.0), float(np.floor(0.9 * box * apix)))
    # duplicate picks: centres closer than half the diameter on one micrograph
    dup = None
    if {"rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"} <= set(p.columns):
        from scipy.spatial import cKDTree
        mic_apix = float(opt["rlnMicrographPixelSize"].iloc[0]) if "rlnMicrographPixelSize" in opt else apix
        xy = p[["rlnCoordinateX", "rlnCoordinateY"]].to_numpy(float) * mic_apix
        dup = 0
        for _, g in p.groupby("rlnMicrographName").indices.items():
            if len(g) > 1:
                dup += len(cKDTree(xy[g]).query_pairs(diam / 2))
    t0 = time.time()
    p["rlnImageName"] = _restack(p, sign_k, os.path.join(out, "stacks"), apix=apix)
    bad = _degenerate(list(p["rlnImageName"]))
    if bad:                         # amendment 5: images with non-finite values or no variance left out (all programs)
        p = p.drop(index=bad).reset_index(drop=True)
        if pose_df is not None:
            pose_df = pose_df.drop(index=bad).reset_index(drop=True)
    restack_s = time.time() - t0
    pol = _polarity(list(p["rlnImageName"]), box)
    if "rlnMicrographName" not in p:
        raise SystemExit("no rlnMicrographName: Celeris's split cannot be varied by name")
    write_star(os.path.join(out, "particles.star"), {"optics": opt, "particles": p})
    q = p.copy()                                         # cryoSPARC's copy: image names relative to stacks/
    q["rlnImageName"] = [f"{n.split('@', 1)[0]}@{os.path.basename(n.split('@', 1)[1])}" for n in q["rlnImageName"]]
    write_star(os.path.join(out, "particles_cs.star"), {"optics": opt, "particles": q})
    for seed in (2, 3):                                  # Celeris's copies: micrograph names prefixed (its half split)
        q = p.copy()
        q["rlnMicrographName"] = [f"seed{seed}/{m}" for m in q["rlnMicrographName"]]
        write_star(os.path.join(out, f"particles_celeris_seed{seed}.star"), {"optics": opt, "particles": q})
    if pose_df is not None and {"rlnAngleRot", "rlnAngleTilt", "rlnAnglePsi"} <= set(pose_df.columns):
        v = pd.concat([p, pose_df], axis=1)
        if "rlnOriginX" in v and "rlnOriginXAngst" not in v:
            v["rlnOriginXAngst"] = v.pop("rlnOriginX") * apix
            v["rlnOriginYAngst"] = v.pop("rlnOriginY") * apix
        write_star(os.path.join(out, "particles_deposited_poses.star"), {"optics": opt, "particles": v})
    v, a_in = read_mrc(os.path.join(ROOT, "data", a.set, f"emd_{emd}.map.gz"))
    m, a_out = vt.resample(v, a_in, apix, box)
    m = np.asarray(m, np.float32)
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) for n in m.shape], indexing="ij"))) / apix
    f0, w = 1.0 / START_LOWPASS_A, 1.0 / (box * apix)       # 30 A, raised-cosine edge one shell wide
    filt = np.clip((f0 + w / 2 - k) / w, 0, 1)
    filt = 0.5 - 0.5 * np.cos(np.pi * filt)
    m = np.fft.ifftn(np.fft.fftn(m) * filt).real.astype(np.float32)
    write_mrc(os.path.join(out, "start.mrc"), m, apix)
    info = dict(set=a.set, step="prep", particles_in=n_in, particles=len(p), subset=s.get("subset"),
                duplicate_pairs=dup, box=box, apix=apix, start_from=s["emdb"], start_apix_in=float(a_in),
                start_lowpass_a=START_LOWPASS_A, model_longest_a=round(dmodel, 1), diameter_a=diam, sym=s["sym"],
                polarity=round(pol, 5), restack_s=round(restack_s, 1), source_files=len(files), degenerate_removed=len(bad),
                missing_stack_files=len(missing), missing_rows=missing_rows,
                deposited_poses=pose_df is not None)
    json.dump(info, open(os.path.join(out, "prep.json"), "w"), indent=1)
    row(info)


def _degenerate(names):
    """Rows whose image has non-finite values, no variance, or values beyond 1e4 x the median image SD."""
    import mrcfile
    import numpy as np
    by = {}
    for i, n in enumerate(names):
        k, f = n.split("@", 1)
        by.setdefault(f, []).append((i, int(k) - 1))
    sds, rows_ = [], []
    for f, items in by.items():
        with mrcfile.mmap(f, mode="r", permissive=True) as m:
            d = m.data
            for c in range(0, len(items), 2000):
                part = items[c:c + 2000]
                a = np.asarray(d[[k for _, k in part]], np.float64).reshape(len(part), -1)
                with np.errstate(all="ignore"):
                    sd = a.std(1)
                    mx = np.abs(a).max(1)
                sds += list(zip(sd, mx))
                rows_ += [i for i, _ in part]
    sd = np.array([x for x, _ in sds])
    mx = np.array([y for _, y in sds])
    med = float(np.median(sd[np.isfinite(sd) & (sd > 0)]))
    bad = ~np.isfinite(sd) | (sd < 1e-6 * med) | ~np.isfinite(mx) | (mx > 1e4 * med)
    return sorted(int(rows_[j]) for j in np.flatnonzero(bad))


def clean(a):
    """Amendment 5 for a set prepped before it: drop degenerate images from every copy of its .star, and mark the
    set's earlier validate / keep / Celeris / RELION / cryoSPARC rows superseded (kept in rows.jsonl)."""
    from celeris.star import read_star, write_star
    pdir = os.path.join(ROOT, "prep", a.set)
    base = os.path.join(pdir, "particles_all.star") if os.path.exists(os.path.join(pdir, "particles_all.star")) \
        else os.path.join(pdir, "particles.star")
    full = read_star(base)["particles"]
    bad = _degenerate(list(full["rlnImageName"]))
    badnames = set(full["rlnImageName"].iloc[bad])
    files = sorted(glob.glob(os.path.join(pdir, "particles*.star")))
    blocks = {f: read_star(f) for f in files}
    masks = {}
    for f, bb in blocks.items():                 # every copy has particles(_all).star's rows, or particles.star's
        q = bb["particles"]
        if len(q) == len(full):
            masks[f] = ~full["rlnImageName"].isin(badnames).to_numpy()
    ps = os.path.join(pdir, "particles.star")
    pm = ~blocks[ps]["particles"]["rlnImageName"].isin(badnames).to_numpy()
    for f, bb in blocks.items():
        if f not in masks:
            if len(bb["particles"]) != len(pm):
                raise SystemExit(f"{f}: {len(bb['particles'])} rows match neither copy")
            masks[f] = pm
    for f, bb in blocks.items():
        bb["particles"] = bb["particles"][masks[f]].reset_index(drop=True)
        write_star(f, bb)
    info = prep_info(a.set)
    info.update(degenerate_removed=len(bad), particles=int(pm.sum()))
    json.dump(info, open(os.path.join(pdir, "prep.json"), "w"), indent=1)
    if bad:
        p = os.path.join(ROOT, "rows.jsonl")
        out = []
        for l in open(p):
            r = json.loads(l)
            if r.get("set") == a.set and (r.get("program") or r.get("step") in ("validate", "keep")):
                r["superseded"] = "degenerate images removed (amendment 5)"
            out.append(json.dumps(r))
        open(p + ".tmp", "w").write("\n".join(out) + "\n")
        os.replace(p + ".tmp", p)
    row(dict(set=a.set, step="clean", degenerate_removed=len(bad), rows=bad))


def keep(a):
    """Duplicates found at prep: the rows Celeris's seed-1 refinement kept (its one duplicate rule) become the rows of
    particles.star / particles_cs.star for RELION and cryoSPARC (the full set stays as particles_all*.star)."""
    import celeris as cel
    from celeris.export import relion_export_blocks
    from celeris.star import read_star, write_star
    r = rows(set=a.set, program="Celeris", seed=1, status="finished")
    if not r:
        raise SystemExit("no finished Celeris seed 1")
    prj = cel.open(os.path.join(ROOT, "celeris", f"{a.set}_s1"))
    st = prj.store
    j = [x for x in prj.jobs().itertuples() if x.type == "Refine3D" and x.status == "finished"][-1]
    b, _ = relion_export_blocks(st, st.job(int(j.id)))
    used = set()
    for n in b["particles"]["rlnImageName"]:
        k, f = n.split("@", 1)
        f = f if os.path.isabs(f) else os.path.normpath(os.path.join(st.root, f))
        used.add((int(k), os.path.realpath(f)))
    pdir = os.path.join(ROOT, "prep", a.set)
    for name in ("particles.star", "particles_cs.star"):
        src = os.path.join(pdir, name)
        allf = src.replace("particles", "particles_all", 1)
        if not os.path.exists(allf):
            shutil.copy(src, allf)
        bb = read_star(allf)
        full = read_star(os.path.join(pdir, "particles_all.star"))["particles"]
        sel = [(int(n.split("@", 1)[0]), os.path.realpath(n.split("@", 1)[1])) in used for n in full["rlnImageName"]]
        bb["particles"] = bb["particles"][sel].reset_index(drop=True)
        write_star(src, bb)
    info = prep_info(a.set)
    info.update(particles_before_keep=info["particles"], particles=int(sum(sel)), kept_by="Celeris seed 1 " + j.name)
    json.dump(info, open(os.path.join(pdir, "prep.json"), "w"), indent=1)
    row(dict(set=a.set, step="keep", particles=int(sum(sel)), of=len(sel)))


def validate(a):
    """Input check: Celeris Reconstruct at the deposited poses (image order, CTF, sign)."""
    import celeris as cel
    s = sets()[a.set]
    info = prep_info(a.set)
    star = os.path.join(ROOT, "prep", a.set, "particles_deposited_poses.star")
    prj = cel.open(os.path.join(ROOT, "validate", a.set), create=True)
    imp = prj.run("ImportParticles", path=star, sym=s["sym"], particle_a=info["diameter_a"], label="val_poses", log=False)
    r = prj.run("Reconstruct", particles=imp, sym=s["sym"], gpus=str(a.gpu), label="val_rec", log=False)
    sm = r.summary or {}
    row(dict(set=a.set, step="validate", status=r.status, resolution_a=sm.get("resolution_a"),
             particles=sm.get("particles"), deposited_resolution_a=s["d"]))


def prep_info(name):
    return json.load(open(os.path.join(ROOT, "prep", name, "prep.json")))


# --------------------------------------------------------------------------------------------------------- Celeris
def celeris(a):
    import celeris as cel
    s = sets()[a.set]
    info = prep_info(a.set)
    pdir = os.path.join(ROOT, "prep", a.set)
    # split_seed (amendment 11): the same .star for every seed, Refine3D's half split drawn with split_seed = the seed
    # (the micrograph-name prefix of the first runs did not change Celeris's split: one split for all three seeds)
    seeded = bool(getattr(a, "split_seed", False))
    star = os.path.join(pdir, "particles.star" if a.seed == 1 or seeded else f"particles_celeris_seed{a.seed}.star")
    arm = f"_{a.arm}" if a.arm else ""
    prog = f"Celeris {a.arm}" if a.arm else "Celeris"
    root = os.path.join(ROOT, "celeris", f"{a.set}{arm}{'_ss' if seeded else ''}_s{a.seed}")
    label = f"ho_refine_s{a.seed}"
    if [r_ for r_ in rows(set=a.set, program=prog, seed=a.seed, status="finished") if bool(r_.get("split_seed")) == seeded]:
        log("done already", a.set, a.seed)
        return
    prj = cel.open(root, create=True)
    t0 = time.time()
    parts = prj.run("ImportParticles", path=star, particle_a=float(info["diameter_a"]), label="ho_particles", log=False)
    start = prj.run("ImportMap", path=os.path.join(pdir, "start.mrc"), sym=s["sym"], label="ho_start", log=False)
    t1 = time.time()
    extra = dict(split_seed=int(a.seed)) if seeded else {}
    if a.settings:                  # an extra arm's Refine3D settings (never the protocol's)
        if not a.arm:
            raise SystemExit("--settings needs --arm (the protocol runs Refine3D at its defaults)")
        given = json.loads(a.settings)
        taken = set(given) & {"particles", "reference", "poses", "sym", "gpus", "label", "log", "split_seed"}
        if taken:                   # set by the driver itself (inputs, symmetry, GPU, seed): not an arm's setting
            raise SystemExit(f"--settings: {', '.join(sorted(taken))} set by the driver, not by an arm")
        extra.update(given)
    r = prj.run("Refine3D", particles=parts, reference=start, sym=s["sym"], gpus=str(a.gpu), label=label, log=False,
                **extra)
    wall = time.time() - t1
    sm = r.summary or {}
    jm = os.path.join(root, "jobs", r.name, "maps")
    h = sorted(glob.glob(os.path.join(jm, "*half1_unfil.mrc")))
    row(dict(set=a.set, program=prog, seed=a.seed, job=r.name, status=r.status, job_seconds=sm.get("seconds"),
             wall_s=round(wall, 1), import_s=round(t1 - t0, 1), resolution_own_a=sm.get("resolution_a"),
             particles=sm.get("particles"), h1=h[0] if h else None, h2=h[0].replace("half1", "half2") if h else None,
             host=os.uname().nodename, gpus=gpu_info(), commit=_commit(), split_seed=int(a.seed) if seeded else None,
             **({"settings": json.loads(a.settings)} if a.settings else {})))


def _commit():
    f = os.path.join(HERE, "..", "COMMIT")
    if os.path.exists(f):
        return open(f).read().strip()
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------------------- RELION
RELION_CMD = ("{mpirun} -np 3 {bin}relion_refine_mpi --o Refine3D/run --auto_refine --split_random_halves "
              "--i particles.star --ref start.mrc --firstiter_cc --trust_ref_size --ini_high 30 "
              "--dont_combine_weights_via_disc {read} --pool 30 --pad 2 --ctf --particle_diameter {diam} "
              "--flatten_solvent --zero_mask --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 "
              "--offset_range 5 --offset_step 2 --sym {sym} --low_resol_join_halves 40 --norm --scale --j 6 "
              "--gpu \"{gpu}\" --random_seed {seed}")


PREREAD_MAX_GB = 16.0


def _relion_error(rd):
    try:
        t = open(os.path.join(rd, "stdout.txt"), errors="replace").read()
    except OSError:
        return None
    for key in ("out of memory", "ERROR", "GPU error", "MPI_ABORT"):
        i = t.find(key)
        if i >= 0:
            return t[max(0, i - 200): i + 200].replace("\n", " ")[:400]
    return t[-400:]


def relion(a):
    s = sets()[a.set]
    if rows(set=a.set, program="RELION", seed=a.seed, status="finished"):
        log("done already", a.set, a.seed)
        return
    d = os.path.join(ROOT, "relion", a.set, f"s{a.seed}")
    if os.path.exists(os.path.join(d, "Refine3D")):
        shutil.rmtree(os.path.join(d, "Refine3D"))
    os.makedirs(os.path.join(d, "Refine3D"), exist_ok=True)
    pdir = os.path.join(ROOT, "prep", a.set)
    for f in ("particles.star", "start.mrc"):
        if not os.path.exists(os.path.join(d, f)):
            os.symlink(os.path.join(pdir, f), os.path.join(d, f))
    info = prep_info(a.set)
    # pre-read into RAM (each follower holds the whole set) only up to PREREAD_MAX_GB; otherwise RELION's copy to the
    # node's local scratch disk (--scratch_dir)
    gb = info["particles"] * info["box"] ** 2 * 4 / 1e9
    read = "--preread_images" if gb <= PREREAD_MAX_GB else f"--scratch_dir {os.environ.get('TMPDIR', '/tmp')}"
    cmd = RELION_CMD.format(mpirun="mpirun --oversubscribe", bin=(RELION.rstrip("/") + "/") if RELION else "",
                            diam=int(round(info["diameter_a"])), sym=s["sym"], seed=a.seed, read=read,
                            gpu="0:1" if a.two_gpus else "0")
    if RELION_ENV:
        cmd = f"source {RELION_ENV} && " + cmd
    t0 = time.time()
    status = "finished"
    try:
        sh(cmd, cwd=d, out=os.path.join(d, "Refine3D", "stdout.txt"))
    except SystemExit as e:
        status = "failed"
        log(e)
    wall = time.time() - t0
    rd = os.path.join(d, "Refine3D")
    h1 = os.path.join(rd, "run_half1_class001_unfil.mrc")
    ok = status == "finished" and os.path.exists(h1) and os.path.getsize(h1) > 0
    final = None
    try:
        for line in open(os.path.join(rd, "run.out") if os.path.exists(os.path.join(rd, "run.out")) else
                         os.path.join(rd, "stdout.txt")):
            if "Final resolution (without masking) is:" in line:
                final = float(line.split(":")[-1])
    except Exception:
        pass
    ver = sh(f"{'source ' + RELION_ENV + ' && ' if RELION_ENV else ''}{(RELION.rstrip('/') + '/') if RELION else ''}"
             f"relion_refine --version 2>&1 | head -1")
    row(dict(set=a.set, program="RELION", seed=a.seed, status="finished" if ok else "failed", wall_s=round(wall, 1),
             command=cmd.split("&& ")[-1], gpus_used=2 if a.two_gpus else 1,
             error=_relion_error(rd) if not ok else None, relion_version=ver.strip(), relion_own_final_a=final,
             h1=h1 if ok else None, h2=h1.replace("half1", "half2") if ok else None, host=os.uname().nodename,
             gpus=gpu_info()))


# ------------------------------------------------------------------------------------------------------- cryoSPARC
def cryosparc(a):
    """cryoSPARC NU refinement of the prep's particles from the prep's start map (cryosparc-tools on the master)."""
    from cryosparc.tools import CryoSPARC
    cfg = json.load(open(a.cs))
    s = sets()[a.set]
    info = prep_info(a.set)
    if rows(set=a.set, program="cryoSPARC", seed=a.seed, status="finished"):
        log("done already", a.set, a.seed)
        return
    c = CryoSPARC(**cfg["login"])
    P, W = cfg["project"], cfg["workspace"]
    pdir = cfg["prep_dir"].format(set=a.set)               # the prep folder as the master sees it
    imp = rows(set=a.set, program="cryoSPARC", step="import", status="finished")
    if imp:
        pj, vj = imp[-1]["particles_job"], imp[-1]["volume_job"]
    else:
        j = c.create_job(P, W, "import_particles", params=dict(
            particle_meta_path=f"{pdir}/particles_cs.star", particle_blob_path=cfg["stacks_dir"].format(set=a.set),
            psize_A=info["apix"]), title=f"ho {a.set} particles")
        j.queue(cfg["lane"]); j.wait_for_done()
        v = c.create_job(P, W, "import_volumes", params=dict(volume_blob_path=f"{pdir}/start.mrc", volume_psize=info["apix"]),
                         title=f"ho {a.set} start")
        v.queue(cfg["lane"]); v.wait_for_done()
        pj, vj = j.uid, v.uid
        row(dict(set=a.set, program="cryoSPARC", step="import", status="finished", particles_job=pj, volume_job=vj))
    nu = c.create_job(P, W, "nonuniform_refine_new",
                      connections={"particles": (pj, "imported_particles"), "volume": (vj, "imported_volume_1")},
                      params=dict(refine_symmetry=s["sym"], random_seed=a.seed), title=f"ho {a.set} NU seed {a.seed}")
    t0 = time.time()
    nu.queue(cfg["lane"], **({"hostname": cfg["hostname"], "gpus": [int(cfg["gpu"])]} if cfg.get("gpu") is not None else {}))
    nu.wait_for_done()
    wall = time.time() - t0
    nu.refresh()
    d = nu.doc
    row(dict(set=a.set, program="cryoSPARC", seed=a.seed, job=nu.uid, status=d.get("status"), wall_s=round(wall, 1),
             started_at=str(d.get("started_at")), completed_at=str(d.get("completed_at")),
             version=cfg.get("version"), host=cfg.get("hostname"), gpu=cfg.get("gpu")))


# ----------------------------------------------------------------------------------------------------------- score
def postprocess(h1, h2, mask, apix, out):
    os.makedirs(out, exist_ok=True)
    cmd = (f"{(RELION.rstrip('/') + '/') if RELION else ''}relion_postprocess --mask {mask} --i {h1} --i2 {h2} "
           f"--o {out}/postprocess --angpix {apix} --auto_bfac --autob_lowres 10")
    log_ = sh((f"source {RELION_ENV} && " if RELION_ENV else "") + cmd)
    open(os.path.join(out, "postprocess.log"), "w").write(cmd + "\n" + log_)
    from celeris.star import read_star
    b = read_star(os.path.join(out, "postprocess.star"))
    gen, fsc = b["general"], b["fsc"]
    g = lambda k: float(gen[k].iloc[0]) if hasattr(gen[k], "iloc") else float(gen[k])       # noqa: E731
    res = fsc["rlnResolution"].to_numpy(float)
    fc = fsc["rlnFourierShellCorrelationCorrected"].to_numpy(float)
    interp = None
    for i in range(1, len(fc)):
        if fc[i] < 0.143 <= fc[i - 1]:
            x = res[i - 1] + (0.143 - fc[i - 1]) / (fc[i] - fc[i - 1]) * (res[i] - res[i - 1])
            interp = round(1.0 / x, 3)
            break
    return dict(relion_postprocess_res_a=round(g("rlnFinalResolution"), 3), relion_postprocess_interp_a=interp,
                relion_b=round(g("rlnBfactorUsedForSharpening"), 1), command=cmd)


def score(a):
    import numpy as np
    from celeris.maputil import read_mrc, write_mrc
    from celeris import voltools as vt
    s = sets()[a.set]
    maps = {}
    for r in rows(set=a.set, status="finished"):
        if not r.get("program") or r.get("seed") is None or not r.get("h1"):
            continue
        maps[f"{r['program']} seed {r['seed']}"] = dict(h1=r["h1"], h2=r["h2"])
    protocol = [k for k in maps if k.split(" seed")[0] in ("Celeris", "RELION", "cryoSPARC")]
    if not maps:
        raise SystemExit("no maps")
    ref = next((k for k in maps if k.startswith("RELION")), next(iter(maps)))
    out = os.path.join(ROOT, "score", a.set)
    os.makedirs(out, exist_ok=True)
    data = os.path.join(ROOT, "data", a.set)
    cfg = dict(name=a.set, sym=s["sym"], model=os.path.join(data, f"{s['pdb'].lower()}.cif"), band=s["band"],
               reference=ref, maps=maps, mask_from=protocol)   # extra arms scored in the protocol maps' mask
    cfgf = os.path.join(out, "csbench_cfg.json")
    json.dump(cfg, open(cfgf, "w"), indent=1)
    res_f = os.path.join(out, "csbench_score.json")
    cfg["band2"] = s.get("band2")
    json.dump(cfg, open(cfgf, "w"), indent=1)
    if not os.path.exists(res_f) or a.again:
        p = subprocess.run([sys.executable, os.path.join(HERE, "csbench_score.py"), cfgf, res_f, "--no-refine",
                            "--dock-once"], capture_output=True, text=True)
        open(res_f.replace(".json", ".log"), "w").write(p.stdout + p.stderr)
        if p.returncode:
            raise SystemExit(p.stderr[-3000:])
    sc = json.load(open(res_f))
    mask, apix = read_mrc(res_f.replace(".json", "_mask.mrc"))
    if sc.get("hand_check", {}).get("flipped"):
        mask = np.ascontiguousarray(vt.flip_hand(mask))
    mask_files = os.path.join(out, "common_mask_file_frame.mrc")
    write_mrc(mask_files, mask, apix)
    pp = {}
    for nm, m in maps.items():
        info = sc["maps"][nm]
        if info.get("moved") == "shifted (exact)" and not info.get("flipped"):
            import torch
            t_px = np.asarray(info["align_shift_a"], np.float64) / apix
            m = dict(m)
            for h in ("h1", "h2"):
                v, ap_ = read_mrc(m[h])
                f = os.path.join(out, f"moved_{nm.replace(' ', '_')}_{h}.mrc")
                write_mrc(f, vt.fourier_shift(torch.as_tensor(np.asarray(v, np.float32)), t_px).numpy(), ap_)
                m[h] = f
        elif info.get("moved"):
            if not info.get("align_R"):
                pp[nm] = dict(skipped=f"moved into the reference frame ({info.get('moved')}): halves not re-gridded")
                continue
            # rotated: the halves stay as written; the common mask is moved into the map's own frame instead
            # (moved(x) = v(R (x - t)) => v(y) = moved(R^T y + t): mask_own = transform_map(mask, R^T, -R t))
            import torch
            R = np.asarray(info["align_R"], np.float64)
            t = np.asarray(info["align_t_px"], np.float64)
            mo = vt.transform_map(torch.as_tensor(mask), torch.as_tensor(R.T.copy()), torch.as_tensor(-R @ t)).cpu().numpy()
            if info.get("flipped"):
                mo = np.ascontiguousarray(vt.flip_hand(mo))
            mo = np.clip(mo, 0, 1).astype(np.float32)
            mf_ = os.path.join(out, f"mask_own_{nm.replace(' ', '_')}.mrc")
            write_mrc(mf_, mo, apix)
            pp[nm] = postprocess(m["h1"], m["h2"], mf_, round(apix, 5), os.path.join(out, "pp_" + nm.replace(" ", "_")))
            pp[nm]["mask"] = "common mask moved into the map's own frame (map rotated by %.1f deg)" % info["align_angle_deg"]
            log(nm, pp[nm])
            continue
        pp[nm] = postprocess(m["h1"], m["h2"], mask_files, round(apix, 5), os.path.join(out, "pp_" + nm.replace(" ", "_")))
        log(nm, pp[nm])
    json.dump(dict(config=cfg, postprocess=pp, mask=mask_files, csbench=os.path.relpath(res_f, ROOT),
                   scorer=_commit(), scored_at=time.strftime("%Y-%m-%d %H:%M:%S")),
              open(os.path.join(out, "score.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------- record
def _card(g):
    """GPU model names of a row's gpu / gpus value (nvidia-smi 'name, uuid' lines or a label): no UUIDs, no indices."""
    g = " | ".join(g) if isinstance(g, list) else str(g or "")
    names = [re.sub(r"^NVIDIA ", "", x.split(",")[0]).strip() for x in g.split(" | ") if x.strip()]
    names = [re.sub(r"\s*\(GPU \d+\)$", "", x) for x in names]
    return ", ".join(dict.fromkeys(names)) or None          # (the node's card models: nvidia-smi lists them all)


def _public_value(v):
    """A row value without paths: a command -> its tokens (paths below the run folder as <run dir>/..., other paths
    <private>); any other path-like string -> <private>."""
    from public_record import anonymous, pathlike
    if isinstance(v, list):
        return [_public_value(x) for x in v]
    if isinstance(v, dict):
        return {k: _public_value(x) for k, x in v.items()}
    if not isinstance(v, str) or not pathlike(v) or anonymous(v):
        return v
    if " " in v.strip():                                          # a command line: per token
        out = []
        for t in v.split():
            if pathlike(t) and not anonymous(t):
                t = ("<run dir>/" + t[len(ROOT):].lstrip("/") if t.startswith(ROOT) else
                     "<private>" if t.startswith(("/", "~")) or ":" in t else "<run dir>/" + t)
            out.append(t)
        return out
    return "<private>"


def record(a):
    """Every row (superseded ones kept, marked) and every set's scores, with no paths, hosts or GPU UUIDs."""
    sys.path.insert(0, HERE)
    out = dict(what="E1 held-out refinement: Celeris vs RELION 5 vs cryoSPARC NU",
               protocol="records/benchmarks/heldout-refine.md", made_by="scripts/heldout_refine.py (record)",
               sets=json.load(open(SETS_FILE)), rows=[], scores={})
    p = os.path.join(ROOT, "rows.jsonl")
    for l in open(p):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        r = {k: v for k, v in r.items() if k not in ("h1", "h2")}
        for k in ("host", "node", "hostname"):
            if r.get(k):
                r[k] = "workstation" if r.get("program") == "cryoSPARC" else "cluster node"
        if r.get("gpu") or r.get("gpus"):
            r["gpu"] = _card(r.pop("gpus", None) or r.get("gpu"))
        out["rows"].append({k: _public_value(v) for k, v in r.items()})
    for f in sorted(glob.glob(os.path.join(ROOT, "score", "*", "score.json"))):
        name = os.path.basename(os.path.dirname(f))
        sc = json.load(open(f))
        cs = json.load(open(os.path.join(ROOT, sc["csbench"])))
        per = {}
        for nm, m in cs["maps"].items():
            keep = {k: v for k, v in m.items() if not isinstance(v, (list, dict)) or k in ("dock_once",)}
            keep["relion_postprocess"] = {k: v for k, v in sc["postprocess"].get(nm, {}).items() if k != "command"}
            per[nm] = keep
        out["scores"][name] = dict(maps=per, mask=cs.get("mask"), dock_once=cs.get("dock_once"),
                                   scorer=sc.get("scorer"), scored_at=sc.get("scored_at"))
    txt = json.dumps(out, indent=1, default=str).replace(ROOT, "<run dir>")
    txt = re.sub(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", "GPU", txt)
    for nm in filter(None, os.environ.get("HELDOUT_PRIVATE_NAMES", "").split(",")):    # host names, not in the code
        txt = re.sub(re.escape(nm.strip()) + r"\w*", "cluster node", txt)
    from public_record import leftovers
    left = [(w, v) for w, v in leftovers(json.loads(txt))      # (repository files: checked by tests/test_public_record)
            if not (isinstance(v, str) and v.startswith(("records/", "scripts/")))]
    if left:
        raise SystemExit(f"record: path-like values left: {left[:5]}")
    open(a.out, "w").write(txt)
    log("wrote", a.out)


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "prep", "clean", "keep", "validate", "celeris", "relion", "cryosparc", "score", "record"])
    ap.add_argument("set", nargs="?")
    ap.add_argument("seed", nargs="?", type=int, default=1)
    ap.add_argument("--gpu", default="auto")   # auto: the GPU the cluster gave the job
    ap.add_argument("--cs")
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--two-gpus", action="store_true", help="RELION: one GPU per follower (the rerun after a GPU error)")
    ap.add_argument("--root")
    ap.add_argument("--arm", default="", help="celeris: an extra arm (e.g. main): its own projects and rows")
    ap.add_argument("--settings", default="", help="celeris with --arm: Refine3D settings of the arm as JSON")
    ap.add_argument("--split-seed", action="store_true", help="celeris: Refine3D split_seed = the seed (amendment 11)")
    a = ap.parse_args()
    if a.root:
        ROOT = a.root
    if a.cmd == "record":
        a.out = a.set
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()

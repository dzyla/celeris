# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

r"""The control experiments D2, D1 and D5 on the Celeris / Dynamo comparison (EMPIAR-10045, 80S ribosomes, tomograms
05-11): pre-registration and results in records/benchmarks/dynamo-referee.md, record
records/data/dynamo-referee.json. Builds on scripts/dynamo_compare.py (runs, read-back, scoring)
and scripts/dynamo_paper.py (per-particle orientation errors, half-map bands); both are imported, not changed.

Every subcommand writes a json (its "intent" key says what it is meant to show) and records the GPU it ran on.

Tomograms (D1):
  reconstruct STACK_DIR NN OUT.mrc --ctf none|flip [--hand -1] [--sign 1] [--apix 4.34] [--nz 300]
             [--ctf-file FILE] [--offset X,Y,Z] [--region X0,Y0,NX,NY]
      weighted back-projection of the deposited aligned tilt series Tomograms/NN/IS002_291013_0NN.mrcs (.tlt) by
      Celeris's tomo_reconstruct.reconstruct (the code of the TomoReconstruct job): Fourier binning to --apix, ramp,
      and with --ctf flip a phase flip at each strip's local defocus (filter_tilt, local_defocus; the centre-plane
      defocus per tilt from --ctf-file "tomogram tilt_deg defocus_um ...", 300 kV, Cs 2.7 mm, amplitude contrast
      0.07; --hand the defocus gradient's sign, tomo_reconstruct.defocus_slope). Geometry: tilt matrices Ry(sign x
      tilt), no shifts (the stack is aligned), voxel i at (i - n // 2) apix + offset.
  geomcheck DEPOSITED.mrc OURS.mrc OUT.json [--region X0,Y0,NX,NY] [--res 40]
      the deposited tomogram (2.17 A, block-averaged by 2) against ours on a central region: normalised cross-
      correlation after a low-pass, at the best integer shift (sub-voxel by a parabola), both z orientations
D2 (adjudication):
  d2-sets PROJECT OUT.json        the particle sets A, B, C, N, K from jobs 1 (RELION), 8 (Celeris), 14 (Dynamo)
  d2-score PROJECT SETS.json OUT.json [...]   the pre-registered scores of each candidate pose (see the
      benchmark file); --what selects scorers
  d2-dynscore ...                 Dynamo's own score at fixed poses (a zero-search Dynamo project)
  d2-iters PROJECT SETS.json OUT.json         per-iteration orientation of every set's particles in both runs
  d2-research PROJECT SETS.json OUT.json      Celeris's global search again on the sets with other grids
  d2-features PROJECT SETS.json OUT.json      particle properties and error rotations
D5 (half splits):
  d5 PROJECT OUT.json --arm LABEL=JOB[:crop=CROP][:ctf] ...   half maps re-made at fixed poses with the splits X, Y,
      Yg, T; overlaps; halfbands; tomogram jackknife of the paired arm differences
"""
from __future__ import annotations

import argparse
import shutil
import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STEM = "IS002_291013_{:03d}"


def _mod(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def machine_state() -> dict:
    """GPU id, CUDA_VISIBLE_DEVICES, every card's compute processes and the load average, now."""
    q = lambda *a: subprocess.run(["nvidia-smi", *a], capture_output=True, text=True).stdout.strip()
    return dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                gpus=q("--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader"),
                compute_apps=q("--query-compute-apps=gpu_uuid,pid,used_memory,process_name", "--format=csv,noheader"),
                loadavg=open("/proc/loadavg").read().split()[:3])


def _save(out, res):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print("wrote", out, flush=True)


# ------------------------------------------------------------------------------------------------ tomograms

def read_ctf_file(path: str, tomo: int) -> dict:
    """{tilt_deg (rounded 0.01): defocus A} of one tomogram from a ctf_file."""
    out = {}
    for ln in open(path):
        if ln.startswith("#") or not ln.strip():
            continue
        t, a, d = ln.split()[:3]
        if int(t) == tomo:
            out[round(float(a), 2)] = float(d) * 1e4
    return out


def reconstruct_cmd(stack_dir, nn, out, ctf="none", hand=-1.0, sign=1.0, apix=4.34, nz=300, ctf_file="",
                    offset=(0.0, 0.0, 0.0), region=None, apix_img=2.17, f16=False) -> dict:
    import mrcfile
    import torch

    from celeris import gpu
    from celeris.engine import Optics, cap_memory
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import TiltFilter, reconstruct
    base = os.path.join(stack_dir, f"{nn:02d}", STEM.format(nn))
    st = mrcfile.mmap(base + ".mrcs", permissive=True, mode="r")
    data = st.data
    tlt = np.loadtxt(base + ".tlt")
    T, ny_i, nx_i = data.shape
    assert len(tlt) == T, (len(tlt), T)
    dev = gpu.default()
    cap_memory(dev)
    A = tilt_matrices(np.zeros(T), sign * tlt, np.zeros(T))
    ctfs, optics = None, Optics(300.0, 2.7, 0.07)
    if ctf != "none":
        dfm = read_ctf_file(ctf_file, nn)
        df = np.array([dfm[round(float(a), 2)] for a in tlt])
        ctfs = np.c_[df, df, np.zeros(T)]
    filt = TiltFilter(thickness_a=nz * apix, ctf=ctf, local_defocus=True)
    # the tomogram's extent at apix: the stack's (3838 x 3710 at 2.17 A -> 1919 x 1855 at 4.34)
    nx, ny = int(round(nx_i * apix_img / apix)), int(round(ny_i * apix_img / apix))
    off = np.asarray(offset, np.float64)
    if region:                                        # a sub-volume (x0, y0, nx, ny in output voxels)
        x0, y0, rnx, rny = region
        off = off + np.array([(x0 + rnx // 2 - nx // 2) * apix, (y0 + rny // 2 - ny // 2) * apix, 0.0])
        nx, ny = rnx, rny

    def loader(t):
        return lambda: np.asarray(data[t], np.float32)
    st0 = machine_state()
    t0 = time.time()
    vol = reconstruct([loader(t) for t in range(T)], apix_img, A, np.zeros((T, 2)), (nz, ny, nx), apix,
                      filt=filt, ctfs=ctfs, optics=optics, device=dev, offset_a=tuple(off), hand=hand,
                      log=lambda m: print(m, flush=True))
    sec = time.time() - t0
    vol = np.asarray(vol, np.float32)
    scale = 1.0
    if f16:                                           # float16 on disk: values divided by their sd first
        scale = float(1.0 / max(vol.std(), 1e-12))
        vol *= scale
    with mrcfile.new(out + ".part", overwrite=True) as m:
        m.set_data(vol.astype(np.float16 if f16 else np.float32))
        m.voxel_size = apix
    os.replace(out + ".part", out)
    res = dict(intent="a tomogram of the deposited aligned tilt series by Celeris's weighted back-projection",
               stack=base + ".mrcs", out=out, ctf=ctf, hand=hand, sign=sign, apix=apix, apix_img=apix_img,
               shape=[nz, ny, nx], offset_a=off.tolist(), region=region, ctf_file=ctf_file or None,
               optics=dict(kv=300, cs_mm=2.7, amp_contrast=0.07), thickness_a=filt.thickness_a,
               defocus_a=None if ctfs is None else ctfs[:, 0].tolist(), seconds=round(sec, 1),
               stored="float16, divided by its sd" if f16 else "float32", scale=scale,
               machine_before=st0, machine_after=machine_state(), device=str(dev))
    _save(out + ".json", res)
    del torch
    return res


def _bin2(v):
    """Block average by 2 along every axis (odd sizes: the last plane dropped)."""
    n = [s - s % 2 for s in v.shape]
    v = np.asarray(v[:n[0], :n[1], :n[2]], np.float32)
    return v.reshape(n[0] // 2, 2, n[1] // 2, 2, n[2] // 2, 2).mean((1, 3, 5))


def _lowpass(v, apix, res):
    f = np.fft.rfftn(v)
    k = np.sqrt(np.fft.fftfreq(v.shape[0])[:, None, None] ** 2 + np.fft.fftfreq(v.shape[1])[None, :, None] ** 2 +
                np.fft.rfftfreq(v.shape[2])[None, None, :] ** 2) / apix
    f *= np.exp(-(k * res) ** 2 * 2.0)
    return np.fft.irfftn(f, v.shape, axes=(0, 1, 2))


def ncc_shift(a, b, maxs=(16, 16, 16)):
    """Normalised cross-correlation of b against a over integer shifts |s| <= maxs (z, y, x) by FFT; returns (best cc,
    shift (sub-voxel, parabola), cc at zero shift). A peak s means a(i) ~ b(i - s)."""
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    c = np.fft.irfftn(np.fft.rfftn(a) * np.conj(np.fft.rfftn(b)), a.shape, axes=(0, 1, 2)) / a.size
    rng = [np.arange(-m, m + 1) for m in maxs]
    sub_c = c[np.ix_(rng[0] % a.shape[0], rng[1] % a.shape[1], rng[2] % a.shape[2])]
    k = np.unravel_index(int(np.argmax(sub_c)), sub_c.shape)
    arg = tuple(int(rng[i][k[i]]) for i in range(3))
    best = float(sub_c[k])
    sub = []
    for ax in range(3):
        vals = []
        for d in (-1, 0, 1):
            idx2 = list(arg)
            idx2[ax] += d
            vals.append(c[idx2[0] % a.shape[0], idx2[1] % a.shape[1], idx2[2] % a.shape[2]])
        den = vals[0] - 2 * vals[1] + vals[2]
        sub.append(arg[ax] + (0.5 * (vals[0] - vals[2]) / den if den < 0 and abs(arg[ax]) < maxs[ax] else 0.0))
    return best, [round(float(x), 3) for x in sub], float(c[0, 0, 0])


def geomcheck(dep, ours, out, region=(700, 700, 512, 512), res=40.0, apix=4.34, ours_offset=(0.0, 0.0, 0.0)) -> dict:
    """Deposited (full size, 2.17 A) vs ours (apix) on our region (x0, y0, nx, ny in our voxels), all z. Ours may have
    more z planes than the deposited tomogram binned by 2 (Nz_d): the deposited one is then put in the middle and the
    z shift searched over the difference. Returns the shift and the offset (A, x y z) with which a reconstruction of
    Nz_d planes (voxel j at (j - Nz_d // 2) apix + offset) lands on the deposited tomogram's grid."""
    import mrcfile
    x0, y0, nx, ny = region
    d = mrcfile.mmap(dep, permissive=True, mode="r").data
    o = mrcfile.mmap(ours, permissive=True, mode="r").data
    oy, ox = (y0, x0) if o.shape[1] >= y0 + ny else (0, 0)    # ours a region file of that region
    oz = np.asarray(o[:, oy:oy + ny, ox:ox + nx], np.float32)
    dz = _bin2(d[:, 2 * y0:2 * (y0 + ny), 2 * x0:2 * (x0 + nx)])
    nzo, nzd = oz.shape[0], dz.shape[0]
    p = max(0, (nzo - nzd) // 2)
    res_ = {}
    for name, b0 in (("as_is", dz), ("z_mirrored", dz[::-1])):
        b = np.zeros_like(oz)
        m = min(nzd, nzo)
        b[p:p + m] = b0[:m]
        a = _lowpass(oz, apix, res)
        bb = _lowpass(b, apix, res)
        cc, sh, c0 = ncc_shift(a, bb, (p + 16, 16, 16))
        s_x, s_y, s_z = sh[2], sh[1], sh[0]
        off = [round(ours_offset[0] + s_x * apix, 3), round(ours_offset[1] + s_y * apix, 3),
               round(ours_offset[2] + (s_z + p - nzo // 2 + nzd // 2) * apix, 3)]
        res_[name] = dict(cc=round(cc, 4), shift_zyx_vox=sh, cc_zero_shift=round(c0, 4), offset_for_nz_d=off)
    r = dict(intent="pre-stated geometry check: our reconstruction against the deposited tomogram (>= 0.8 at 40 A, "
                    "shift <= 1 voxel)", deposited=dep, ours=ours, region=list(region), nz_ours=nzo, nz_d=nzd,
             res_a=res, **res_)
    print(json.dumps(r, default=float), flush=True)
    _save(out, r)
    return r


# ------------------------------------------------------------------------------------------------ D2

D2_JOBS = dict(relion=1, celeris=8, dynamo=14, crop=int(os.environ.get("D2_CROP", 7)), model18=4, model40=3)
# crop 7's stacks were purged after the 11-20 run: D2_CROP names the same crop made again (picks 2, box 64, bin 4)
GLOBAL_BAND = (25.25, 277.76)                         # the global search's round-2 band (A)


def _frame(M, Mt):
    """(G, errors deg) with M ~ Mt G: dynamo_paper.per_particle_errors' fit, returning G."""
    dc = _mod("dynamo_compare")
    D = np.einsum("nji,njk->nik", Mt, M)
    err = lambda G: dc.angle_deg(np.einsum("nij,kj->nik", D, G))
    rng = np.random.default_rng(0)
    cands = [np.eye(3)] + [D[j] for j in rng.choice(len(D), min(20, len(D)), replace=False)]
    G = min(cands, key=lambda g: np.median(err(g)))
    for _ in range(4):
        e = err(G)
        G = dc._so3(D[e <= np.median(e)].sum(0))
    return G, err(G)


def rel_angle(A, B):
    """Angle (deg) between rotations A and B (n, 3, 3)."""
    dc = _mod("dynamo_compare")
    return dc.angle_deg(np.einsum("nji,njk->nik", A, B))


def d2_sets(project, out) -> dict:
    from celeris.project import Project
    pp = _mod("dynamo_paper")
    P = Project(project)
    rel, C, D = (pp._picks(P, D2_JOBS[k]) for k in ("relion", "celeris", "dynamo"))
    tags = np.array(sorted(set(rel) & set(C) & set(D)))
    MR, MC, MD = (np.stack([x[t][0] for t in tags]) for x in (rel, C, D))
    XR, XC, XD = (np.stack([x[t][1] for t in tags]) for x in (rel, C, D))
    tomo = np.array([rel[t][2] for t in tags])
    GC, eC = _frame(MC, MR)
    GD, eD = _frame(MD, MR)
    GCD, eCD = _frame(MD, MC)
    iC, iD = eC < 10, eD < 10
    A_ = iD & ~iC
    B_ = iC & ~iD
    C_ = ~iC & ~iD & (eCD < 10)
    N_ = ~iC & ~iD & (eCD >= 10)
    both = np.flatnonzero(iC & iD)
    K_ = np.zeros(len(tags), bool)
    K_[np.random.default_rng(1).choice(both, 200, replace=False)] = True
    MRp = MR @ GC                                    # RELION's orientation in the search (Celeris) frame
    good = eC < 5
    cvec = np.median(np.einsum("nji,nj->ni", MC[good], XC[good] - XR[good]), 0)
    XRp = XR + np.einsum("nij,j->ni", MRp, cvec)
    sres = np.linalg.norm(XC - XRp, axis=1)
    res = dict(intent="pre-stated sets of D2 (benchmark file): A within 10 deg of RELION only with Dynamo, B only with "
                      "Celeris, C both off but agreeing, N both off and disagreeing, K a control drawn from both "
                      "within (seed 1)", jobs=D2_JOBS, n=int(len(tags)),
               counts=dict(A=int(A_.sum()), B=int(B_.sum()), C=int(C_.sum()), N=int(N_.sum()), K=int(K_.sum()),
                           both_within=int(len(both))),
               frame_deg=dict(relion_to_celeris=round(float(rel_angle(np.eye(3)[None], GC[None])[0]), 3),
                              relion_to_dynamo=round(float(rel_angle(np.eye(3)[None], GD[None])[0]), 3),
                              celeris_to_dynamo=round(float(rel_angle(np.eye(3)[None], GCD[None])[0]), 3)),
               G_relion_to_celeris=GC.tolist(), relion_centre_offset_a=cvec.tolist(),
               relion_centre_residual_a=dict(median_good=round(float(np.median(sres[good])), 2),
                                             p90_good=round(float(np.percentile(sres[good], 90)), 2)),
               sets={k: tags[v].astype(int).tolist() for k, v in (("A", A_), ("B", B_), ("C", C_), ("N", N_),
                                                                   ("K", K_))},
               per_particle=dict(tag=tags.astype(int).tolist(), tomo=tomo.astype(int).tolist(),
                                 err_celeris=np.round(eC, 3).tolist(), err_dynamo=np.round(eD, 3).tolist(),
                                 celeris_vs_dynamo=np.round(eCD, 3).tolist()))
    print(json.dumps(res["counts"]), res["frame_deg"], res["relion_centre_residual_a"], flush=True)
    _save(out, res)
    return res


def _d2_candidates(project, sets):
    """Per set particle (in crop 7's order): the crop index, half, and the candidate poses {C, D, R}: (M, t px)."""
    from celeris.project import Project
    from celeris.sta3d_job import half_sets
    from celeris.subvol_job import load
    pp = _mod("dynamo_paper")
    P = Project(project)
    S = load(P, D2_JOBS["crop"])
    rel, C, D = (pp._picks(P, D2_JOBS[k]) for k in ("relion", "celeris", "dynamo"))
    G = np.asarray(sets["G_relion_to_celeris"])
    cvec = np.asarray(sets["relion_centre_offset_a"])
    _, X0 = S.poses()
    centre = X0 - S.shift0()
    idx_of = {int(t): i for i, t in enumerate(np.asarray(S.tag).astype(int))}
    h, _ = half_sets(S)
    want = [(k, t) for k in ("A", "B", "C", "N", "K") if k in sets["sets"] for t in sets["sets"][k]]
    rows = []
    for k, t in want:
        i = idx_of[int(t)]
        MR = rel[t][0] @ G
        cand = dict(C=(C[t][0], (C[t][1] - centre[i]) / S.apix), D=(D[t][0], (D[t][1] - centre[i]) / S.apix),
                    R=(MR, (rel[t][1] + MR @ cvec - centre[i]) / S.apix))
        rows.append(dict(set=k, tag=int(t), i=i, half=int(h[i]), cand=cand))
    return P, S, rows


def _ctf3d(P, S, ctf_file, idx, mode="raw"):
    from celeris import sta3d
    from celeris.sta3d_job import SubtomoRefineSettings, ctf_setup
    s = SubtomoRefineSettings(ctf_model=mode, ctf_file=ctf_file, kv=300.0, cs_mm=2.7, amp_contrast=0.07)
    tl, key, _ = ctf_setup(P, S, s, lambda m: None)
    _, X0 = S.poses()
    return sta3d.CTF3D(tl, key, X0, S.apix, mode).take(np.asarray(idx))


def _map_on_grid(path, b, apix, dev):
    import torch

    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc
    v, ap = read_mrc(path)
    return map_to_box(torch.as_tensor(np.asarray(v, np.float32)), float(ap), b, apix).to(dev).float()


def d2_score(project, sets_json, out, ctf_file, emd="", what="all", gpu_note="") -> dict:
    """The pre-registered scores of every candidate (benchmark file D2), the local refinements against the model map
    with the CTF, and the scoring variants of test 3."""
    import torch

    from celeris import gpu, sta3d
    from celeris.engine import cap_memory
    from celeris.subvolumes import Wedge
    sets = json.load(open(sets_json))
    P, S, rows = _d2_candidates(project, sets)
    dev = gpu.default()
    cap_memory(dev)
    b, apix = S.box, float(S.apix)
    idx = np.array([r["i"] for r in rows])
    sub = S.get(idx)
    wedges = [S.wedge(int(i)) for i in idx]
    open_w = [Wedge(1, -90.0, 90.0, -90.0, 90.0) for _ in idx]
    halves = np.array([r["half"] for r in rows])
    jC, jD = P.job(D2_JOBS["celeris"]), P.job(D2_JOBS["dynamo"])
    rd = lambda j, n: _map_on_grid(j.find(n), b, apix, dev)
    refs = dict(C={1: rd(jC, "half1_unfil.mrc"), 2: rd(jC, "half2_unfil.mrc")},
                D={1: rd(jD, "half1_unfil.mrc"), 2: rd(jD, "half2_unfil.mrc")})
    m18 = rd(P.job(D2_JOBS["model18"]), "map.mrc")
    refs["M"] = {1: m18, 2: m18}
    if emd:
        from celeris import voltools as vt
        e = _map_on_grid(emd, b, apix, dev)
        al = vt.align_maps(e, m18, apix, res_a=25.0, log=lambda m: None)
        ev = torch.as_tensor(al["aligned"], device=dev).float()
        refs["E"] = {1: ev, 2: ev}
        emd_fit = dict(angle_deg=round(float(al["angle_deg"]), 2), flipped=bool(al["flipped"]),
                       score=float(al.get("score")), score_other_hand=al.get("score_other_hand"))
    else:
        emd_fit = None
    mask = rd(jC, "align_mask.mrc").clamp(0, 1)
    sphere = sta3d_sphere(b, dev)
    ctf = _ctf3d(P, S, ctf_file, idx)
    lo, hi = GLOBAL_BAND
    R0 = lambda lp, **k: sta3d.Round(cone_range=0, inplane_range=0, refine=0, shift_limit_px=4, shift_modus=2,
                                     lowpass_a=lp, highpass_a=hi, **k)
    scorers = dict(
        S_C=dict(ref="C", rnd=R0(lo)), S_CD=dict(ref="D", rnd=R0(lo)), S_M40=dict(ref="M", rnd=R0(40.0)),
        S_Mctf=dict(ref="M", rnd=R0(18.0), ctf=True),
        S_C_nowedge=dict(ref="C", rnd=R0(lo), wedge="open"), S_C_lp40=dict(ref="C", rnd=R0(40.0)),
        S_C_sphere=dict(ref="C", rnd=R0(lo), mask="sphere"))
    if "E" in refs:
        scorers["S_E"] = dict(ref="E", rnd=R0(18.0), ctf=True)
    t0 = time.time()
    st0 = machine_state()
    res_rows = [dict(set=r["set"], tag=r["tag"], half=r["half"], scores={}, local={}) for r in rows]

    def run(spec, cand_key, rnd=None):
        M0 = np.stack([r["cand"][cand_key][0] for r in rows])
        t0_ = np.stack([r["cand"][cand_key][1] for r in rows])
        outM, outT, outC = np.zeros_like(M0), np.zeros_like(t0_), np.zeros(len(rows), np.float32)
        for hh in (1, 2):
            sel = np.flatnonzero(halves == hh)
            w = [open_w[k] if spec.get("wedge") == "open" else wedges[k] for k in sel]
            m = sphere if spec.get("mask") == "sphere" else mask
            M_, T_, C_ = sta3d.align(sub[torch.as_tensor(sel)], w, refs[spec["ref"]][hh], m, M0[sel], t0_[sel],
                                     rnd or spec["rnd"], dev, apix=apix,
                                     ctf=ctf.take(sel) if spec.get("ctf") else None)
            outM[sel], outT[sel], outC[sel] = M_, T_, C_
        return outM, outT, outC
    for name, spec in scorers.items():
        if what != "all" and name not in what.split(","):
            continue
        for ck in ("C", "D", "R"):
            _, _, cc = run(spec, ck)
            for k, r in enumerate(res_rows):
                r["scores"].setdefault(name, {})[ck] = round(float(cc[k]), 5)
        print(name, round(time.time() - t0, 1), "s", flush=True)
    if what in ("all", "local"):
        loc = sta3d.Round(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2,
                          refine_factor=2, shift_limit_px=4, shift_modus=2, lowpass_a=18.0, highpass_a=hi)
        conv = {}
        for ck in ("C", "D", "R"):
            conv[ck] = run(dict(ref="M", ctf=True), ck, loc)
        MRc = np.stack([r["cand"]["R"][0] for r in rows])
        for k, r in enumerate(res_rows):
            for ck in ("C", "D", "R"):
                M_, T_, C_ = conv[ck]
                r["local"][ck] = dict(cc=round(float(C_[k]), 5),
                                      moved_deg=round(float(rel_angle(M_[k:k + 1], np.stack([rows[k]["cand"][ck][0]]))[0]), 2),
                                      to_relion_deg=round(float(rel_angle(M_[k:k + 1], MRc[k:k + 1])[0]), 2))
            for a_, b_ in (("C", "D"), ("C", "R"), ("D", "R")):
                r["local"][f"{a_}{b_}_deg"] = round(float(rel_angle(conv[a_][0][k:k + 1], conv[b_][0][k:k + 1])[0]), 2)
        print("local", round(time.time() - t0, 1), "s", flush=True)
    res = dict(intent="pre-stated D2 scores (benchmark file): each candidate pose (C Celeris, D Dynamo, R RELION in the "
                      "search frame) scored at fixed orientation with shifts +-4 px by Celeris's function against "
                      "Celeris's (S_C) and Dynamo's (S_CD) final half averages and against independent maps (S_M40: "
                      "4V88 model map, wedge, 40 A; S_Mctf: model map 18 A with each particle's 3D CTF; S_E: EMD-3228 "
                      "with the CTF), the scoring variants of test 3 (no wedge, 40 A, sphere mask) and a local "
                      "refinement (+-15 deg, 5 deg, two levels) from each candidate against the model map with the CTF",
               sets=sets_json, ctf_file=ctf_file, emd=emd or None, emd_fit=emd_fit, band_a=[lo, hi],
               machine_before=st0, machine_after=machine_state(), seconds=round(time.time() - t0, 1),
               gpu_note=gpu_note, rows=res_rows)
    _save(out, res)
    return res


def d2_verdict(scores_json, dyn_json, research_json, iters_json, features_json, out) -> dict:
    """The pre-stated decision rule and tests 1-4 of D2 from the score files."""
    sc = json.load(open(scores_json))
    dy = json.load(open(dyn_json)) if dyn_json and os.path.exists(dyn_json) else {"cc": {}}
    rows = sc["rows"]
    sets = ("A", "B", "C", "N", "K")
    loc = {c: np.array([r["local"][c]["cc"] for r in rows]) for c in "CDR"}
    st = np.array([r["set"] for r in rows])
    K = st == "K"
    thr = float(np.percentile(np.abs(loc["C"][K] - loc["D"][K]), 95))
    res = dict(intent="pre-stated D2 decision rule and tests (benchmark file)", threshold_95_K=round(thr, 5), sets={})
    for k in sets:
        m = st == k
        d = loc["D"][m] - loc["C"][m]
        best = np.argmax(np.stack([loc["C"][m], loc["D"][m], loc["R"][m]]), 0)
        toR = {c: np.array([r["local"][c]["to_relion_deg"] for r in rows])[m] for c in "CDR"}
        row = dict(n=int(m.sum()),
                   decision=dict(celeris=int((d < -thr).sum()), dynamo=int((d > thr).sum()),
                                 undecided=int((np.abs(d) <= thr).sum()),
                                 relion_pose_highest_of_three=int((best == 2).sum())),
                   after_local_within_10deg_of_relion={c: round(float((toR[c] < 10).mean()), 3) for c in "CDR"},
                   converged_C_D_within_10deg=round(float((np.array([r["local"]["CD_deg"] for r in rows])[m] < 10)
                                                         .mean()), 3))
        pref = {}
        for name in ("S_C", "S_CD", "S_M40", "S_Mctf", "S_E", "S_C_nowedge", "S_C_lp40", "S_C_sphere"):
            if name not in rows[0]["scores"]:
                continue
            C = np.array([r["scores"][name]["C"] for r in rows])[m]
            D = np.array([r["scores"][name]["D"] for r in rows])[m]
            R = np.array([r["scores"][name]["R"] for r in rows])[m]
            pref[name] = dict(D_over_C=round(float((D > C).mean()), 3), R_over_C=round(float((R > C).mean()), 3),
                              R_over_D=round(float((R > D).mean()), 3), median_at_R=round(float(np.median(R)), 4))
        tags = [str(r.get("tag", r.get("id"))) for r, mm in zip(rows, m) if mm]
        if not dy["cc"] and "S_D" in rows[0]["scores"]:    # (the published rows carry S_D: records/data/*-d2.json)
            dy = {"cc": {str(r.get("tag", r.get("id"))): r["scores"]["S_D"] for r in rows}}
        if dy["cc"]:
            have = [t for t in tags if t in dy["cc"] and all(c in dy["cc"][t] for c in "CDR")]
            C = np.array([dy["cc"][t]["C"] for t in have])
            D = np.array([dy["cc"][t]["D"] for t in have])
            R = np.array([dy["cc"][t]["R"] for t in have])
            pref["S_D"] = dict(n=len(have), D_over_C=round(float((D > C).mean()), 3),
                               R_over_C=round(float((R > C).mean()), 3), R_over_D=round(float((R > D).mean()), 3),
                               median_at_R=round(float(np.median(R)), 4))
        row["preferences"] = pref
        res["sets"][k] = row
    # test 1: own function at the other program's pose
    A_, B_ = res["sets"]["A"]["preferences"], res["sets"]["B"]["preferences"]
    res["test1"] = dict(
        celeris_function_prefers_dynamo_pose_in_A=A_["S_C"]["D_over_C"],
        dynamo_function_prefers_celeris_pose_in_B=(round(1 - B_["S_D"]["D_over_C"], 3) if "S_D" in B_ else None),
        reading="a majority = the search did not reach its own function's maximum (search failure)")
    if research_json and os.path.exists(research_json):
        rs = json.load(open(research_json))
        res["test2_research"] = {v: {k: x for k, x in r.items() if k != "per_particle"}
                                 for v, r in rs["variants"].items()}
    if iters_json and os.path.exists(iters_json):
        res["test2_iterations"] = json.load(open(iters_json))["runs"]
    if features_json and os.path.exists(features_json):
        res["test4_features"] = json.load(open(features_json))["sets"]
    _save(out, res)
    print(json.dumps({k: v for k, v in res.items() if k in ("threshold_95_K", "test1")}), flush=True)
    for k, v in res["sets"].items():
        print(k, json.dumps(v["decision"]), v["after_local_within_10deg_of_relion"], flush=True)
    return res


def scrub(obj, roots: dict, uuids: dict | None = None):
    """The record made public (records/README rules): absolute paths to placeholders (roots {prefix: placeholder},
    longest first; any other absolute path -> <data>/ + its last part), GPU UUIDs -> <gpu N> (one number per card),
    the host name -> <host>. Numbers are never changed."""
    import re
    import socket
    uuids = {} if uuids is None else uuids
    host = socket.gethostname()
    order = sorted(roots, key=len, reverse=True)

    def s_(v: str) -> str:
        for k in order:
            v = v.replace(k, roots[k])
        v = re.sub(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|GPU-[0-9a-f]{8}\b",
                   lambda m: uuids.setdefault(m.group(0)[:12], f"<gpu {len(uuids)}>"), v)
        v = re.sub(r"(?<![<\w])/(?:mnt|scratch|home|data|tmp|var|usr|opt|media)/[^\s'\",;:)]*",
                   lambda m: "<data>/" + m.group(0).rstrip("/").rsplit("/", 1)[-1], v)
        return v.replace(host, "<host>") if host else v
    if isinstance(obj, dict):
        return {s_(k) if isinstance(k, str) else k: scrub(v, roots, uuids) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub(v, roots, uuids) for v in obj]
    return s_(obj) if isinstance(obj, str) else obj


def collect(out, files, meta="") -> dict:
    """The record: every result file of D1 / D2 / D5 under its base name, the commit and the machine; scrubbed for
    publication (scrub; placeholders <run dir>, <work>, <dynamo>, <home>, <data>)."""
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))
    commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = dict(record="dynamo-referee", script="scripts/dynamo_referee.py", commit=commit or None,
               benchmark="records/benchmarks/dynamo-referee.md", machine=machine_state())
    if meta:
        res.update(json.load(open(meta)))
    for f in files:
        key, _, path = f.rpartition("=") if "=" in f else ("", "", f)
        res[key or os.path.splitext(os.path.basename(path))[0]] = json.load(open(path))
    roots = {k: v for k, v in ((os.environ.get("R", ""), "<run dir>"), (os.environ.get("OLD", ""), "<work>"),
                               (os.environ.get("DYNAMO_ROOT", ""), "<dynamo>"), (os.path.expanduser("~"), "<home>"),
                               (os.environ.get("DATA", ""), "<data>")) if k}
    # the cards by their nvidia-smi index (as the benchmark page names them)
    idx = {}
    for ln in subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                             text=True).stdout.splitlines():
        i, _, u = ln.partition(",")
        idx[u.strip()[:12]] = f"<gpu {i.strip()}>"
    res = scrub(res, roots, idx)
    _save(out, res)
    return res


def timing_audit(gpumon, runs, out) -> dict:
    """Each timed run against the 30 s GPU monitor (logs/gpumon.tsv: time, load average, per-card utilisation,
    compute processes): the processes on its card that are not its own (pids it lists), the samples, load average
    min / mean / max. runs: [{label, card_uuid_prefix, t0, t1, own_pids (optional)}]. A run is "idle-card" when no
    other process was seen on its card in any sample."""
    rows = []
    for ln in open(gpumon):
        f = ln.rstrip("\n").split("\t")
        if len(f) < 4:
            continue
        apps = [a.split(", ") for a in f[3].split(";") if a.strip()]
        rows.append((int(f[0]), [float(x) for x in f[1].split()], apps))
    res = dict(intent="timing claims only from runs on an otherwise idle card (benchmark file)", runs={})
    for r in runs:
        sel = [x for x in rows if r["t0"] <= x[0] <= r["t1"]]
        own = set(str(p) for p in r.get("own_pids", []))
        on_card = [(t, a) for t, _, apps in sel for a in apps if a[0].startswith(r["card"])]
        pids = {}
        for t, a in on_card:
            pids.setdefault(a[1], dict(name=os.path.basename(a[3]) if len(a) > 3 else "", first=t, last=t,
                                       mib=a[2] if len(a) > 2 else ""))["last"] = t
        la = np.array([x[1][0] for x in sel]) if sel else np.zeros(1)
        res["runs"][r["label"]] = dict(seconds=r["t1"] - r["t0"], samples=len(sel), processes_on_card=pids,
                                       load1=[round(float(la.min()), 2), round(float(la.mean()), 2),
                                              round(float(la.max()), 2)],
                                       note=r.get("note", ""))
    _save(out, res)
    return res


def d2_offsets(project, sets_json, out) -> dict:
    """Follow-up (after tests 1-2): each candidate pose's centre against the pick, per set - max |t - t0| over x y z
    in px of the bin-4 grid (8.68 A), t0 = the pick (the crop's centre offset); the runs' rounds limit the shift to
    4 px from the previous position per iteration."""
    sets = json.load(open(sets_json))
    P, S, rows = _d2_candidates(project, sets)
    t0 = S.shift0() / S.apix
    res = dict(intent=d2_offsets.__doc__.split("\n")[0], apix=float(S.apix), sets={})
    for k in ("A", "B", "C", "N", "K"):
        rr = [r for r in rows if r["set"] == k]
        row = {}
        for c in "CDR":
            dt = np.array([np.abs(np.asarray(r["cand"][c][1]) - t0[r["i"]]).max() for r in rr])
            row[c] = dict(median_px=round(float(np.median(dt)), 2), share_over_4px=round(float((dt > 4).mean()), 3),
                          p90_px=round(float(np.percentile(dt, 90)), 2))
        res["sets"][k] = dict(n=len(rr), **row)
        print(k, json.dumps(res["sets"][k]), flush=True)
    _save(out, res)
    return res


def sta3d_sphere(b, dev):
    """A soft sphere filling the box (radius b / 2 - 2 px, 2 px edge): test 3's "sphere of the box" (the run's own
    mask is already the default sphere of 0.375 b)."""
    from celeris.abinitio import sphere_mask
    return sphere_mask(b, b / 2 - 2, 2.0, dev).float()


def d2_iters(project, sets_json, out, dyn_projects) -> dict:
    """Per iteration (tables ite 0..6 of both runs) each set's share within 10 deg of RELION and the median error."""
    from celeris.project import Project
    dc = _mod("dynamo_compare")
    pp = _mod("dynamo_paper")
    sets = json.load(open(sets_json))
    P = Project(project)
    rel = pp._picks(P, D2_JOBS["relion"])
    G = np.asarray(sets["G_relion_to_celeris"])
    j8 = P.job(D2_JOBS["celeris"])
    res = dict(intent="pre-stated D2 test 2: the iteration in which the discordant particles left (or never entered) "
                      "RELION's basin in each program's global search", runs={})
    import glob
    for name, tabs in (("celeris", lambda k: [f"{j8.path}/dynamo/refined_table_ref_001_ite_{k:04d}.tbl"]),
                       ("dynamo", lambda k: [f"{dyn_projects}/D4g_h{h}/results/ite_{k:04d}/averages/"
                                             f"refined_table_ref_001_ite_{k:04d}.tbl" for h in (1, 2)])):
        per = []
        for k in range(0, 7):
            fs = tabs(k)
            if not all(os.path.exists(f) for f in fs):
                if name == "dynamo" and k == 0:
                    continue
                break
            p = {}
            for f in fs:
                p.update(dc.table_poses(f))
            row = dict(ite=k)
            for sk, tg in sets["sets"].items():
                tg = [t for t in tg if t in p]
                if not tg:
                    continue
                M = np.stack([p[t][0] for t in tg])
                MR = np.stack([rel[t][0] for t in tg]) @ G
                e = rel_angle(M, MR)
                row[sk] = dict(n=len(tg), within_10deg=round(float((e < 10).mean()), 4),
                               median_deg=round(float(np.median(e)), 2))
            per.append(row)
            print(name, json.dumps(row), flush=True)
        res["runs"][name] = per
    _save(out, res)
    return res


def _axis_angle(R):
    """(angle deg, unit axis) of rotations R (n, 3, 3)."""
    ang = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    ax = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    n = np.linalg.norm(ax, axis=1, keepdims=True)
    near = (n[:, 0] < 1e-3)                        # 180 deg: axis from R + I
    for i in np.flatnonzero(near):
        B = R[i] + np.eye(3)
        ax[i] = B[:, np.argmax(np.linalg.norm(B, axis=0))]
    return ang, ax / np.linalg.norm(ax, axis=1, keepdims=True)


def d2_features(project, sets_json, out) -> dict:
    """Test 4: particle properties of each set and the error rotation of the wrong program's pose against RELION's."""
    from celeris.project import Project
    from celeris.subvol_job import load
    pp = _mod("dynamo_paper")
    sets = json.load(open(sets_json))
    P = Project(project)
    S = load(P, D2_JOBS["crop"])
    rel, C, D = (pp._picks(P, D2_JOBS[k]) for k in ("relion", "celeris", "dynamo"))
    G = np.asarray(sets["G_relion_to_celeris"])
    tags_all = np.asarray(S.tag).astype(int)
    _, Xall = S.poses()
    tomo_all = np.asarray(S.tomo)
    shapes = {int(k): v["shape_zyx"] for k, v in S.tomograms.items()}
    tapix = {int(k): float(v["apix"]) for k, v in S.tomograms.items()}
    res = dict(intent="pre-stated D2 test 4: properties of the discordant particles against the control, and the "
                      "error rotations (particle frame) of the off program's pose against RELION's", sets={})
    for sk, tg in sets["sets"].items():
        ii = [int(np.flatnonzero(tags_all == t)[0]) for t in tg]
        X = Xall[ii]
        tm = tomo_all[ii]
        nb = []
        for i, x, k in zip(ii, X, tm):
            same = np.flatnonzero(tomo_all == k)
            d = np.linalg.norm(Xall[same] - x, axis=1)
            nb.append(int(((d < 300) & (d > 1e-3)).sum()))
        edge = []
        for x, k in zip(X, tm):
            sz = np.asarray(shapes[int(k)])[::-1] * tapix[int(k)]       # x y z extent (A)
            # picks are about the tomogram centre? use the distance to the nearest face of a centred box
            edge.append(float(np.min(sz[:2] / 2 - np.abs(x[:2]))))
        MR = np.stack([rel[t][0] for t in tg]) @ G
        beam = np.abs(MR[:, 2, 2])          # |cos| of the angle between the reference z axis and the beam
        ref_axis_tilt = np.degrees(np.arccos(np.clip(beam, 0, 1)))
        row = dict(n=len(tg), tomograms={int(k): int((tm == k).sum()) for k in np.unique(tm)},
                   depth_z_a=dict(median=round(float(np.median(X[:, 2])), 1),
                                  iqr=[round(float(np.percentile(X[:, 2], q)), 1) for q in (25, 75)]),
                   neighbours_300a=dict(mean=round(float(np.mean(nb)), 2), share_any=round(float(np.mean(np.array(nb) > 0)), 3)),
                   edge_a=dict(median=round(float(np.median(edge)), 1)),
                   ref_z_axis_to_beam_deg=dict(median=round(float(np.median(ref_axis_tilt)), 1),
                                               iqr=[round(float(np.percentile(ref_axis_tilt, q)), 1) for q in (25, 75)]))
        for prog, src in (("celeris", C), ("dynamo", D)):
            Mp = np.stack([src[t][0] for t in tg])
            Rerr = np.einsum("nji,njk->nik", MR, Mp)          # MR^T Mp: particle frame
            Rlab = np.einsum("nij,nkj->nik", Mp, MR)          # Mp MR^T: the tomogram's frame (search frame)
            ang, ax = _axis_angle(Rerr)
            _, axl = _axis_angle(Rlab)
            off = ang >= 10
            if off.sum() >= 3:
                row[f"err_{prog}"] = dict(n_off=int(off.sum()), angle_median=round(float(np.median(ang[off])), 1),
                                          angle_hist_30=np.histogram(ang[off], np.arange(0, 181, 30))[0].tolist(),
                                          near_180=int((ang[off] > 160).sum()))
                for fr, axes in (("particle", ax), ("tomogram", axl)):
                    A_ = axes[off]
                    # axis clustering (sign-free): the principal direction and the share within 20 deg of it
                    w, V = np.linalg.eigh(A_.T @ A_)
                    u = V[:, -1]
                    close = np.degrees(np.arccos(np.clip(np.abs(A_ @ u), 0, 1))) < 20
                    # in the tomogram frame also the share of axes within 20 deg of x, y (tilt axis) and z (beam)
                    row[f"err_{prog}"][f"axis_{fr}"] = dict(
                        principal=np.round(u, 3).tolist(), share_within_20deg=round(float(close.mean()), 3),
                        share_near_xyz=[round(float((np.degrees(np.arccos(np.clip(np.abs(A_[:, i]), 0, 1))) < 20).mean()),
                                              3) for i in range(3)],
                        uniform_expectation_20deg=round(1 - float(np.cos(np.radians(20))), 3))
        res["sets"][sk] = row
        print(sk, json.dumps(row), flush=True)
    _save(out, res)
    return res


def d2_research(project, sets_json, out, gpu_note="") -> dict:
    """Test 2's re-run of Celeris's global search on sets A, B, C, K against a fixed reference (Celeris's final half
    averages of the run), one iteration per round, with (a) the run's grid, (b) round 1 at 7.5 deg, (c) round 1 at
    15 deg with three refinement levels; then round 2 as in the run. Also S_C (the run's function, round 2's band) of
    the found pose and of RELION's, so that a miss is split into search (S_C(R) > S_C(found)) and score."""
    import torch

    from celeris import gpu, sta3d
    from celeris.engine import cap_memory
    sets = json.load(open(sets_json))
    keep = {k: v for k, v in sets["sets"].items() if k in ("A", "B", "C", "K")}
    sets2 = dict(sets, sets=keep)
    P, S, rows = _d2_candidates(project, sets2)
    dev = gpu.default()
    cap_memory(dev)
    b, apix = S.box, float(S.apix)
    idx = np.array([r["i"] for r in rows])
    sub = S.get(idx)
    wedges = [S.wedge(int(i)) for i in idx]
    halves = np.array([r["half"] for r in rows])
    jC = P.job(D2_JOBS["celeris"])
    ref = {h: _map_on_grid(jC.find(f"half{h}_unfil.mrc"), b, apix, dev) for h in (1, 2)}
    mask = _map_on_grid(jC.find("align_mask.mrc"), b, apix, dev).clamp(0, 1)
    M0, _ = S.poses()
    M0 = M0[idx]
    t0 = S.shift0()[idx] / apix
    lo1, lo2, hi = 39.68, 25.25, 277.76
    r2 = sta3d.Round(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2, refine_factor=2,
                     shift_limit_px=4, shift_modus=2, lowpass_a=lo2, highpass_a=hi)
    variants = dict(
        a_same=sta3d.Round(cone_range=360, cone_sampling=15, inplane_range=360, inplane_sampling=15, refine=2,
                           refine_factor=2, shift_limit_px=4, shift_modus=2, lowpass_a=lo1, highpass_a=hi),
        b_7p5deg=sta3d.Round(cone_range=360, cone_sampling=7.5, inplane_range=360, inplane_sampling=7.5, refine=2,
                             refine_factor=2, shift_limit_px=4, shift_modus=2, lowpass_a=lo1, highpass_a=hi),
        c_3levels=sta3d.Round(cone_range=360, cone_sampling=15, inplane_range=360, inplane_sampling=15, refine=3,
                              refine_factor=2, shift_limit_px=4, shift_modus=2, lowpass_a=lo1, highpass_a=hi))
    # Follow-up diagnostics (stated after tests 1-2, not pre-registered; D2_VARIANTS selects them): the true centre
    # lies far from the pick for the discordant particles, so (d) round 1 with shifts up to 12 px from the pick and
    # (e) the run's grid started from RELION's centre (orientation search alone).
    extra = dict(
        d_shift12=sta3d.Round(cone_range=360, cone_sampling=15, inplane_range=360, inplane_sampling=15, refine=2,
                              refine_factor=2, shift_limit_px=12, shift_modus=2, lowpass_a=lo1, highpass_a=hi),
        e_relion_centre=variants["a_same"])
    want = [v for v in os.environ.get("D2_VARIANTS", "").split(",") if v]
    if want:
        variants = {k: (variants | extra)[k] for k in want}
    MR = np.stack([r["cand"]["R"][0] for r in rows])
    tR = np.stack([r["cand"]["R"][1] for r in rows])
    MC = np.stack([r["cand"]["C"][0] for r in rows])
    R0 = sta3d.Round(cone_range=0, inplane_range=0, refine=0, shift_limit_px=4, shift_modus=2, lowpass_a=lo2,
                     highpass_a=hi)

    def per_half(fn):
        outs = None
        for hh in (1, 2):
            sel = np.flatnonzero(halves == hh)
            o = fn(sel, hh)
            if outs is None:
                outs = [np.zeros((len(rows),) + np.asarray(x).shape[1:], np.asarray(x).dtype) for x in o]
            for k, x in enumerate(o):
                outs[k][sel] = x
        return outs
    sub_t = lambda sel: sub[torch.as_tensor(sel)]
    _, _, ccR = per_half(lambda sel, hh: sta3d.align(sub_t(sel), [wedges[k] for k in sel], ref[hh], mask, MR[sel],
                                                     tR[sel], R0, dev, apix=apix))
    res = dict(intent="pre-stated D2 test 2: Celeris's global search re-run on A, B, C, K against fixed references "
                      "(the run's final half averages), one iteration per round, three round-1 grids", variants={},
               machine_before=machine_state(), gpu_note=gpu_note)
    if want and os.path.exists(out):
        old = json.load(open(out))
        res["variants"].update(old.get("variants", {}))
        res["gpu_note"] = old.get("gpu_note", "") + "; follow-up variants: " + gpu_note
    t_all = time.time()
    for name, r1 in variants.items():
        t1 = time.time()
        ts = tR if name == "e_relion_centre" else t0
        M1, T1, _ = per_half(lambda sel, hh: sta3d.align(sub_t(sel), [wedges[k] for k in sel], ref[hh], mask,
                                                          M0[sel], ts[sel], r1, dev, apix=apix))
        M2, T2, cc2 = per_half(lambda sel, hh: sta3d.align(sub_t(sel), [wedges[k] for k in sel], ref[hh], mask,
                                                            M1[sel], T1[sel], r2, dev, apix=apix))
        _, _, ccf = per_half(lambda sel, hh: sta3d.align(sub_t(sel), [wedges[k] for k in sel], ref[hh], mask,
                                                         M2[sel], T2[sel], R0, dev, apix=apix))
        eR = rel_angle(M2, MR)
        eC = rel_angle(M2, MC)
        row = dict(seconds=round(time.time() - t1, 1), grid_size=int(len(sta3d.search_grid(r1, 0))))
        for sk in ("A", "B", "C", "K"):
            m = np.array([r["set"] == sk for r in rows])
            off = m & (eR >= 10)
            row[sk] = dict(n=int(m.sum()), within_10deg_relion=round(float((eR[m] < 10).mean()), 4),
                           same_as_run_10deg=round(float((eC[m] < 10).mean()), 4),
                           off_and_relion_scores_higher=int((ccR[off] > ccf[off]).sum()), off=int(off.sum()))
        res["variants"][name] = row
        res["variants"][name]["per_particle"] = dict(err_relion=np.round(eR, 2).tolist(),
                                                     cc_found=np.round(ccf, 5).tolist())
        print(name, json.dumps({k: v for k, v in row.items() if k != "per_particle"}), flush=True)
    res.update(tags=[r["tag"] for r in rows], set=[r["set"] for r in rows], cc_relion=np.round(ccR, 5).tolist(),
               seconds=round(time.time() - t_all, 1), machine_after=machine_state())
    _save(out, res)
    return res


def d2_dynexport(project, sets_json, out, dyn_b4) -> dict:
    """Dynamo exports of the D2 particles at each candidate pose (exp_C, exp_D, exp_R; shared data/): table rows as
    dynamo_compare.export writes them, with the candidate's angles and its shift (px) in dx dy dz."""
    import pandas as pd

    from celeris import dynamo_io as dio
    sets = json.load(open(sets_json))
    P, S, rows = _d2_candidates(project, sets)
    os.makedirs(f"{out}/data", exist_ok=True)
    for r in rows:
        f = f"{out}/data/particle_{r['tag']:06d}.em"
        if not os.path.exists(f):
            dio.write_em(f, S.get(r["i"]).numpy())
    info0 = json.load(open(f"{dyn_b4}/info.json"))
    for ck in ("C", "D", "R"):
        e = f"{out}/exp_{ck}"
        os.makedirs(e, exist_ok=True)
        if not os.path.exists(f"{e}/data"):
            os.symlink(os.path.abspath(f"{out}/data"), f"{e}/data")
        shutil.copy(f"{dyn_b4}/mask.em", f"{e}/mask.em")
        tab = []
        for r in rows:
            M, t = r["cand"][ck]
            w = S.wedge(r["i"])
            td, ti, na = dio.dynamo_angles(np.asarray(M)[None])
            x = np.zeros(41)
            x[0], x[1], x[2] = r["tag"], 1, 1
            x[3:6] = t
            x[6], x[7], x[8] = td[0], ti[0], na[0]
            x[12] = w.ftype
            x[13], x[14], x[15], x[16] = w.ymin, w.ymax, w.xmin, w.xmax
            x[19] = int(S.tomo[r["i"]])
            x[22] = r["half"]
            x[35] = S.apix
            tab.append(x)
        df = pd.DataFrame(np.array(tab), columns=dio._names(41))
        for k in (1, 2):
            dio.write_tbl(df[df["annotation"] == k].reset_index(drop=True), f"{e}/half{k}.tbl")
        json.dump(dict(info0, n=len(rows), source="d2 candidates " + ck), open(f"{e}/info.json", "w"), indent=1)
    print("exported", len(rows), flush=True)
    return dict(n=len(rows))


def d2_dynscore(out_dir, dyn_b4, gpu, out) -> dict:
    """S_D: one Dynamo project per candidate and half, zero angular search, area search 4 px about the table's
    shift, low 22 / high 2 Fourier pixels, against Dynamo's final half average (ite 6); Dynamo's cc per particle."""
    dc = _mod("dynamo_compare")
    from celeris import dynamo_io as dio
    rnd = [dict(cone_range=0, cone_sampling=1, inplane_range=0, inplane_sampling=1, refine=0, refine_factor=2,
                iterations=1, shift_limit_px=4, shift_modus=2, lowpass_a=64 * 8.68 / 22, highpass_a=64 * 8.68 / 2)]
    res = dict(intent="pre-stated D2 S_D: Dynamo's own score at each candidate", rounds=rnd, runs={}, cc={})
    for ck in ("C", "D", "R"):
        e = f"{out_dir}/exp_{ck}"
        for h in (1, 2):
            name = f"SD{ck}_h{h}"
            tpl = f"{dyn_b4}/projects/D4g_h{h}/results/ite_0006/averages/average_ref_001_ite_0006.em"
            st0 = machine_state()
            r = dc.dynamo_half(name, f"{e}/projects", e, h, rnd, gpu, "c1", template=tpl)
            r["machine_before"] = st0
            res["runs"][name] = r
            t = dio.read_tbl(f"{e}/projects/{name}/results/ite_0001/averages/refined_table_ref_001_ite_0001.tbl")
            for tag, cc in zip(t["tag"].astype(int), t["cc"].astype(float)):
                res["cc"].setdefault(str(tag), {})[ck] = round(float(cc), 5)
            print(name, r.get("run_s"), flush=True)
            _save(out, res)
    return res


# ------------------------------------------------------------------------------------------------ D5

D5_D = 300.0                      # A: one 80S diameter (the guard band's width, the overlap distance)
D5_BOX_A = 555.52                 # A: the bin-2 box (128 x 4.34)
D5_T = ({5, 7, 9, 11}, {6, 8, 10})
DEFOCUS = {5: 37600, 6: 36940, 7: 44640, 8: 37770, 9: 43610, 10: 32880, 11: 43140}


CROP_MAP: dict = {}              # crop job -> the same crop made again (D5: the earlier crops' stacks were removed)


def _arm_inputs(P, job, ctf_file=""):
    """An arm's cubes, wedges, final poses (M, t px), tags, tomograms, the X-split halves of its crop and its 3D CTF
    (ctf_model raw / flipped arms) - what its final half maps were made from."""
    from celeris import sta3d
    from celeris.sta3d_job import SubtomoRefineSettings, ctf_setup, half_sets
    from celeris.subvol_job import load
    from celeris.tomo_pick import load_picks, matrices
    j = P.job(int(job))
    crop0 = int((P.summary_of(j) or {}).get("subvolumes") or j.params["subvolumes"])
    crop = int(CROP_MAP.get(crop0, crop0))
    S = load(P, crop)
    tabs = load_picks(P, int(job))
    c = {k: np.concatenate([np.asarray(t[k]) for t in tabs.values()]) for k in next(iter(tabs.values()))}
    uid2row = {int(u): i for i, u in enumerate(np.asarray(S.uid).astype(int))}
    if "uid" in c:
        rows = np.array([uid2row[int(u)] for u in c["uid"]])
    else:
        t2r = {int(t): i for i, t in enumerate(np.asarray(S.tag).astype(int))}
        rows = np.array([t2r[int(t)] for t in c["tag"]])
    X = np.stack([c["x_a"], c["y_a"], c["z_a"]], 1).astype(np.float64)
    M = matrices(np.stack([c["sub_rot"], c["sub_tilt"], c["sub_psi"]], 1)) @ \
        matrices(np.stack([c["rot"], c["tilt"], c["psi"]], 1))
    order = np.argsort(rows)
    rows, X, M = rows[order], X[order], M[order]
    if not np.array_equal(rows, np.arange(S.n)):
        raise SystemExit(f"job {job}: {len(rows)} refined picks for {S.n} cubes of crop {crop}")
    _, X0 = S.poses()
    t = (X - (X0 - S.shift0())) / S.apix
    h, rule = half_sets(S)
    s = (P.summary_of(j) or {})
    mode = (s.get("ctf") or {}).get("model", "off")
    ctf = None
    if mode in ("raw", "flipped"):
        st = SubtomoRefineSettings(ctf_model=mode, ctf_file=ctf_file or j.params.get("ctf_file", ""),
                                   kv=300.0, cs_mm=2.7, amp_contrast=0.07)
        tl, key, _ = ctf_setup(P, S, st, lambda m: None)
        ctf = sta3d.CTF3D(tl, key, X, S.apix, mode)
    return dict(S=S, M=M, t=t, X=X, tag=np.asarray(S.tag).astype(int), tomo=np.asarray(S.tomo).astype(int),
                hx=h.astype(int), rule=rule, ctf=ctf, ctf_mode=mode, crop=crop, crop_of_run=crop0,
                sym=j.params.get("sym", "C1"))


class _Lazy:
    """A SubvolSet as sta3d.average's `sub`: cubes read per chunk (3,000 box-128 cubes are 25 GB as float32)."""

    def __init__(self, S):
        self.S = S
        self.shape = (S.n, S.box, S.box, S.box)

    def __getitem__(self, idx):
        return self.S.get(np.asarray(idx.cpu() if hasattr(idx, "cpu") else idx, np.int64))


def _splits(tag, tomo, hx, pos):
    """{split: labels (1 / 2 / 0 left out)} for one arm's particles; pos {tag: (x, y, z) A} the common positions."""
    y = np.array([pos[t][1] for t in tag])
    hy = np.zeros(len(tag), int)
    hyg = np.zeros(len(tag), int)
    for k in np.unique(tomo):
        i = np.flatnonzero(tomo == k)
        o = i[np.argsort(y[i], kind="stable")]
        hy[o[: len(o) // 2]] = 1
        hy[o[len(o) // 2:]] = 2
        cut = 0.5 * (y[o[len(o) // 2 - 1]] + y[o[len(o) // 2]])
        hyg[i] = np.where(np.abs(y[i] - cut) < D5_D / 2, 0, hy[i])
    ht = np.where(np.isin(tomo, list(D5_T[0])), 1, 2)
    return dict(X=hx, Y=hy, Yg=hyg, T=ht)


def _overlaps(tag, tomo, lab, pos) -> dict:
    out = {}
    P_ = np.array([pos[t] for t in tag])
    for d, name in ((D5_D, "particles_300a"), (D5_BOX_A, "cubes_555a")):
        n = 0
        for k in np.unique(tomo):
            i = np.flatnonzero((tomo == k) & (lab > 0))
            if len(i) < 2:
                continue
            D = np.linalg.norm(P_[i, None] - P_[None, i], axis=2)
            cross = lab[i][:, None] != lab[i][None, :]
            n += int(((D < d) & cross).sum() // 2)
        out[name] = n
    return out


def _defocus_str(tomos, counts):
    return ",".join(f"{DEFOCUS[k]}:{counts[k]}" for k in sorted(tomos) if counts.get(k))


def d5(project, arms: dict, out, model=5, pos_job=2, ctf_file="", jackknife_pairs=(), gpu_note="") -> dict:
    """D5 (benchmark file): half maps re-made at each arm's final poses under the splits X, Y, Yg, T; overlaps;
    half bands; one-mask FSC; tomogram jackknife of the full-map band means for the pairs."""
    import torch

    from celeris import gpu, sta3d
    from celeris.engine import cap_memory
    from celeris.maputil import read_mrc
    from celeris.project import Project
    dc = _mod("dynamo_compare")
    pp = _mod("dynamo_paper")
    P = Project(project)
    dev = gpu.default()
    cap_memory(dev)
    mv, _ = read_mrc(P.job(model).find("map.mrc"))
    mv = np.asarray(mv, np.float32)
    mres = float((P.job(model).params or {}).get("resolution_a") or 10)
    pos = {t: v[1] for t, v in pp._picks(P, pos_job).items()}
    bands = ((40, 26), (25, 20), (20, 15))
    res = dict(intent="pre-stated D5 (benchmark file)", model_job=model, positions_job=pos_job, D_a=D5_D,
               box_a=D5_BOX_A, T=[sorted(x) for x in D5_T], machine_before=machine_state(), gpu_note=gpu_note,
               arms={}, jackknife={})
    old = json.load(open(out)) if os.path.exists(out) else {}
    res["arms"].update(old.get("arms", {}))
    mask = None
    cache = {}

    def maps(A, lab):
        h1, h2 = sta3d.average(_Lazy(A["S"]), [A["S"].wedge(i) for i in range(A["S"].n)], A["M"],
                               A["t"], lab, A["sym"], dev, ctf=A["ctf"])
        return h1.cpu().numpy(), h2.cpu().numpy()

    def score(A, h1, h2, lab, fit=None):
        nonlocal mask
        apix = float(A["S"].apix)
        n = h1.shape[0]
        box_a = n * apix
        if mask is None:
            mask = dc.model_mask(mv, apix, mres)
        a1, a2, fit_ = dc.onto(mv, h1, h2, apix, local=False)
        cnt = {int(k): int(((A["tomo"] == k) & (lab > 0)).sum()) for k in np.unique(A["tomo"])}
        plain = A["ctf_mode"] != "off" or A.get("flipped_tomograms")
        sign = None if plain else dc.mixed_ctf_sign(n, apix, _defocus_str(cnt, cnt))
        r = dict(n=[int((lab == 1).sum()), int((lab == 2).sum())], left_out=int((lab == 0).sum()), fit=fit_,
                 signed=not plain)
        for name, v in (("full", (a1 + a2) / 2), ("half1", a1), ("half2", a2)):
            f = dc.fsc_np(v * mask, mv * mask, sign)
            r[name] = [round(float(dc.band_mean(f, box_a, lo, hi)), 4) for lo, hi in bands]
            if not plain:
                fu = dc.fsc_np(v * mask, mv * mask)
                r[name + "_unsigned"] = [round(float(dc.band_mean(fu, box_a, lo, hi)), 4) for lo, hi in bands]
        r["half1_minus_half2"] = [round(x - y, 4) for x, y in zip(r["half1"], r["half2"])]
        om = dc.one_mask_set(a1, a2, mask, apix)
        r["one_mask"] = dict(resolutions=om["resolutions"],
                             corrected={k: v for k, v in om.get("corrected", {}).items() if k != "curve"})
        return r
    t_all = time.time()
    for label, spec in arms.items():
        job, _, flag = str(spec).partition(":")
        if label in res["arms"] and "splits" in res["arms"][label]:
            print(label, "done", flush=True)
            continue
        t1 = time.time()
        A = _arm_inputs(P, int(job), ctf_file)
        A["flipped_tomograms"] = flag == "pf"
        cache[label] = A
        sp = _splits(A["tag"], A["tomo"], A["hx"], pos)
        ar = dict(job=int(job), crop=A["crop"], crop_of_run=A["crop_of_run"], ctf=A["ctf_mode"], flipped_tomograms=A["flipped_tomograms"],
                  n=int(A["S"].n), rule=A["rule"], splits={})
        j = P.job(int(job))
        rh1, _ = read_mrc(j.find("half1_unfil.mrc"))
        for name, lab in sp.items():
            h1, h2 = maps(A, lab)
            if name == "X":
                rv = np.asarray(rh1, np.float32)
                ar["X_reproduces_job"] = round(float(np.corrcoef(h1.ravel(), rv.ravel())[0, 1]), 6)
            ar["splits"][name] = dict(overlaps=_overlaps(A["tag"], A["tomo"], lab, pos), **score(A, h1, h2, lab))
            print(label, name, json.dumps({k: v for k, v in ar["splits"][name].items() if k not in ("fit", "one_mask")}),
                  ar["splits"][name]["one_mask"]["resolutions"], flush=True)
        ar["seconds"] = round(time.time() - t1, 1)
        res["arms"][label] = ar
        _save(out, res)
    for a_lab, b_lab in jackknife_pairs:
        key = f"{a_lab}-{b_lab}"
        if key in old.get("jackknife", {}):
            res["jackknife"][key] = old["jackknife"][key]
            continue
        vals = {}
        for lab_ in (a_lab, b_lab):
            A = cache.get(lab_) or _arm_inputs(P, int(str(arms[lab_]).partition(":")[0]), ctf_file)
            A["flipped_tomograms"] = str(arms[lab_]).partition(":")[2] == "pf"
            cache[lab_] = A
            per = {}
            for k in sorted(set(A["tomo"].tolist())):
                lab = np.where(A["tomo"] == k, 0, A["hx"])
                h1, h2 = maps(A, lab)
                per[k] = score(A, h1, h2, lab)["full"]
            vals[lab_] = per
        full_a = res["arms"][a_lab]["splits"]["X"]["full"]
        full_b = res["arms"][b_lab]["splits"]["X"]["full"]
        ks = sorted(set(vals[a_lab]) & set(vals[b_lab]))
        n = len(ks)
        tq = {6: 2.4469, 5: 2.5706, 4: 2.7764}.get(n - 1, 2.4469)
        out_b = []
        for bi in range(len(bands)):
            est = full_a[bi] - full_b[bi]
            loo = np.array([vals[a_lab][k][bi] - vals[b_lab][k][bi] for k in ks])
            se = float(np.sqrt((n - 1) / n * ((loo - loo.mean()) ** 2).sum()))
            out_b.append(dict(band_a=list(bands[bi]), difference=round(est, 4), jackknife_se=round(se, 4),
                              ci95=[round(est - tq * se, 4), round(est + tq * se, 4)],
                              resolved=bool(abs(est) > tq * se), loo=np.round(loo, 4).tolist()))
        signs = {sp_: [int(np.sign(res["arms"][a_lab]["splits"][sp_][h][bi] - res["arms"][b_lab]["splits"][sp_][h][bi]))
                       for h in ("half1", "half2") for bi in range(len(bands))]
                 for sp_ in ("X", "Y", "Yg", "T")}
        res["jackknife"][key] = dict(tomograms=ks, t_quantile=tq, bands=out_b, signs_per_split_half_band=signs)
        print("jackknife", key, json.dumps(out_b), flush=True)
        _save(out, res)
    res.update(seconds=round(time.time() - t_all, 1), machine_after=machine_state())
    _save(out, res)
    return res


# ------------------------------------------------------------------------------------------------ D1: Dynamo's ABP

ABP = dict(adaptive_bandpass=1, adaptive_bandpass_threshold=0.143, adaptive_bandpass_pushback=0,
           adaptive_bandpass_symmetrized=1, abp_recompute_second_average=1)


def dynamo_abp(name, work, exp, rounds, gpu, initial_px, templates) -> dict:
    """D_local_abp: one Dynamo project with two references that do not swap (dveo's construction: nref 2, mra 0 in
    every round), reference k = half k's table (exp/half{k}.tbl) and starting average (templates[k-1]), the adaptive
    band-pass on (ABP, adaptive_bandpass_initial = initial_px Fourier pixels), standalone_gpu on GPU `gpu`. The
    project's parameters are read back from its vpr into <name>_params.txt."""
    dc = _mod("dynamo_compare")
    import re
    import shlex
    root = os.environ["DYNAMO_ROOT"]
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise SystemExit(f"project name {name!r}")
    info = json.load(open(f"{exp}/info.json"))
    rr = dc.rounds_dynamo(rounds, info["box"], info["apix"], "c1").replace("$P", name)
    t1, t2 = templates
    abp = " ".join(f"dvput('{name}','{k}',{v});" for k, v in dict(ABP, adaptive_bandpass_initial=initial_px).items())
    per_round = " ".join(f"dvput('{name}','nref_r{r}',2); dvput('{name}','mra_r{r}',0);" for r in range(1, 9))
    fields = ["nref_r1", "mra_r1", "ite_r1", "low_r1", "high_r1", "cone_range_r1", "cone_sampling_r1",
              "inplane_range_r1", "inplane_sampling_r1", "refine_r1", "area_search_r1", "area_search_modus_r1",
              "dim_r1", "apix"] + list(ABP) + ["adaptive_bandpass_initial"]
    show = " ".join(f"disp(['PARAM {f} = ' num2str(w.{f})]);" for f in fields)
    cmd = (f"dcp.new('{name}','data','{exp}/data','template','{t1}','masks','default','table','{exp}/half1.tbl',"
           f"'show',0); dvput('{name}','file_mask','{exp}/mask.em'); dvput('{name}','apix',{info['apix']}); {rr} "
           f"{per_round} v = dynamo_vpr_load('{name}'); "
           f"v = dynamo_vpr_multireference_setfiles(v, {{'{exp}/half1.tbl','{exp}/half2.tbl'}}, 'table', 'refs', [1 2]); "
           f"v = dynamo_vpr_multireference_setfiles(v, {{'{t1}','{t2}'}}, 'template', 'refs', [1 2]); "
           f"v = dynamo_vpr_multireference_setfiles(v, {{'{work}/{name}/settings/fmask_initial_ref_001.em',"
           f"'{work}/{name}/settings/fmask_initial_ref_001.em'}}, 'fmask', 'refs', [1 2]); dynamo_vpr_save(v); "
           f"{abp} dvput('{name}','destination','standalone_gpu'); dvput('{name}','gpu_identifier_set',[0]); "
           f"dvput('{name}','how_many_processors',1); dvput('{name}','matlab_workers_average',8); "
           f"w = dynamo_vpr_load('{name}'); {show} dvcheck('{name}'); dvunfold('{name}')")
    os.makedirs(work, exist_ok=True)
    act = f"source {shlex.quote(os.path.join(root, 'dynamo_activate_linux_shipped_MCR.sh'))} > /dev/null 2>&1"
    q = shlex.quote
    st0 = machine_state()
    t0 = time.time()
    subprocess.run(["bash", "-c", f"{act}; rm -rf -- {q(name)} {q(name + '.exe')}; dynamo {q(cmd)} > "
                                  f"{q(name + '_setup.log')} 2>&1"], cwd=work, check=True)
    params = [ln.strip()[6:] for ln in open(f"{work}/{name}_setup.log", errors="replace") if ln.strip().startswith("PARAM ")]
    open(f"{work}/{name}_params.txt", "w").write("\n".join(params) + "\n")
    t1_ = time.time()
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu))
    subprocess.run(["bash", "-c", f"{act}; ./{q(name + '.exe')} > {q(name + '_run.log')} 2>&1"], cwd=work, env=env,
                   check=True)
    t2 = time.time()
    res = dict(project=name, gpu=str(gpu), setup_s=round(t1_ - t0, 1), run_s=round(t2 - t1_, 1), params=params,
               iteration_s=dc.dynamo_iteration_seconds(f"{work}/{name}_run.log", t2), machine_before=st0,
               machine_after=machine_state())
    json.dump(res, open(f"{work}/{name}_time.json", "w"), indent=1)
    print(json.dumps(res), flush=True)
    return res


def abp_links(work, name, ite) -> str:
    """The ABP project's two references' refined tables as two half projects <name>x_h1 / _h2 (links), so that
    dynamo_compare.readback reads them as halves; returns the tag."""
    tag = f"{name}x"
    for k in (1, 2):
        d = f"{work}/{tag}_h{k}/results/ite_{ite:04d}/averages"
        os.makedirs(d, exist_ok=True)
        src = f"{work}/{name}/results/ite_{ite:04d}/averages/refined_table_ref_{k:03d}_ite_{ite:04d}.tbl"
        dst = f"{d}/refined_table_ref_001_ite_{ite:04d}.tbl"
        if os.path.lexists(dst):
            os.remove(dst)
        os.symlink(src, dst)
    return tag


# ------------------------------------------------------------------------------------------------ jobs

# the rounds of the earlier comparison (scripts/dynamo_compare.py, tables/rounds.json of that run)
ROUNDS = dict(
    zero=[dict(cone_range=0, inplane_range=0, shift_limit_px=0, shift_modus=2, refine=0, iterations=1)],
    global_=[dict(cone_range=360, cone_sampling=15, inplane_range=360, inplane_sampling=15, refine=2, refine_factor=2,
                  iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=39.68, highpass_a=277.76),
             dict(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2, refine_factor=2,
                  iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=25.25, highpass_a=277.76)],
    # the fix made after D2 (not pre-registered): global_ with round 1's shift limit "auto" (sta3d_job.auto_shift_px)
    global_auto=[dict(cone_range=360, cone_sampling=15, inplane_range=360, inplane_sampling=15, refine=2,
                      refine_factor=2, iterations=3, shift_limit_px="auto", shift_modus=2, lowpass_a=39.68,
                      highpass_a=277.76),
                 dict(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2, refine_factor=2,
                      iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=25.25, highpass_a=277.76)],
    local=[dict(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2, refine_factor=2,
                iterations=3, shift_limit_px=4, shift_modus=2, lowpass_a=22.2208, highpass_a=277.76)],
    local_auto=[dict(cone_range=30, cone_sampling=5, inplane_range=30, inplane_sampling=5, refine=2, refine_factor=2,
                     iterations=3, shift_limit_px=4, shift_modus=2, highpass_a=277.76)])


def run_job(project, jtype, label, chain, gpu, kw) -> int:
    """One job run inline in the project (celeris.api), its id kept in chain (json) under label with the machine
    state before / after and the wall time; a label already in chain is not run again."""
    import celeris as cel
    ch = json.load(open(chain)) if os.path.exists(chain) else {}
    if label in ch:
        print(label, "done:", ch[label]["job"], flush=True)
        return ch[label]["job"]
    if isinstance(kw.get("rounds"), str) and kw["rounds"].startswith("@"):
        kw = dict(kw, rounds=json.dumps(ROUNDS[kw["rounds"][1:]]))
    prj = cel.open(project)
    st0 = machine_state()
    t0 = time.time()
    r = prj.run(jtype, inline=True, label=label, log=lambda m: print(m, flush=True), gpus=str(gpu), **kw)
    wall = time.time() - t0
    s = r.summary if isinstance(r.summary, dict) else r.summary()
    ch = json.load(open(chain)) if os.path.exists(chain) else {}
    ch[label] = dict(job=r.id, type=jtype, settings=kw, gpu=str(gpu), wall_s=round(wall, 1),
                     resolution_a=s.get("resolution_a"), seconds=s.get("seconds"), machine_before=st0,
                     machine_after=machine_state())
    _save(chain, ch)
    print(f"== {label}: job {r.id} {wall:.1f} s; {s.get('resolution_a')}", flush=True)
    return r.id


# ------------------------------------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("reconstruct")
    p.add_argument("stack_dir")
    p.add_argument("nn", type=int)
    p.add_argument("out")
    p.add_argument("--ctf", default="none")
    p.add_argument("--hand", type=float, default=-1.0)
    p.add_argument("--sign", type=float, default=1.0)
    p.add_argument("--apix", type=float, default=4.34)
    p.add_argument("--nz", type=int, default=300)
    p.add_argument("--ctf-file", default="")
    p.add_argument("--offset", default="0,0,0")
    p.add_argument("--region")
    p.add_argument("--f16", action="store_true")
    p = sub.add_parser("geomcheck")
    p.add_argument("dep")
    p.add_argument("ours")
    p.add_argument("out")
    p.add_argument("--region", default="700,700,512,512")
    p.add_argument("--res", type=float, default=40.0)
    p.add_argument("--ours-offset", default="0,0,0")
    p = sub.add_parser("run-job")
    p.add_argument("project")
    p.add_argument("type")
    p.add_argument("label")
    p.add_argument("--chain", required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--kw", default="{}", help="json of the job's settings / inputs")
    p = sub.add_parser("d2-sets")
    p.add_argument("project")
    p.add_argument("out")
    p = sub.add_parser("d2-score")
    p.add_argument("project")
    p.add_argument("sets")
    p.add_argument("out")
    p.add_argument("--ctf-file", required=True)
    p.add_argument("--emd", default="")
    p.add_argument("--what", default="all")
    p.add_argument("--gpu-note", default="")
    p = sub.add_parser("d2-research")
    p.add_argument("project")
    p.add_argument("sets")
    p.add_argument("out")
    p.add_argument("--gpu-note", default="")
    p = sub.add_parser("d2-dynexport")
    p.add_argument("project")
    p.add_argument("sets")
    p.add_argument("out")
    p.add_argument("--dyn-b4", required=True)
    p = sub.add_parser("d2-dynscore")
    p.add_argument("out_dir")
    p.add_argument("out")
    p.add_argument("--dyn-b4", required=True)
    p.add_argument("--gpu", required=True)
    p = sub.add_parser("d5")
    p.add_argument("project")
    p.add_argument("out")
    p.add_argument("--arm", action="append", default=[], help="LABEL=JOB[:pf]")
    p.add_argument("--pair", action="append", default=[], help="LABEL_A,LABEL_B")
    p.add_argument("--model", type=int, default=5)
    p.add_argument("--pos-job", type=int, default=2)
    p.add_argument("--ctf-file", default="")
    p.add_argument("--gpu-note", default="")
    p.add_argument("--crop-map", default="", help="OLD=NEW,... crop jobs made again")
    p = sub.add_parser("dynamo-abp")
    p.add_argument("name")
    p.add_argument("work")
    p.add_argument("exp")
    p.add_argument("gpu")
    p.add_argument("--rounds", default="local")
    p.add_argument("--initial", type=int, required=True)
    p.add_argument("--templates", required=True, help="T1:T2")
    p = sub.add_parser("abp-links")
    p.add_argument("work")
    p.add_argument("name")
    p.add_argument("ite", type=int)
    p = sub.add_parser("timing-audit")
    p.add_argument("gpumon")
    p.add_argument("runs", help="JSON file: [{label, card, t0, t1, note}]")
    p.add_argument("out")
    p = sub.add_parser("collect")
    p.add_argument("out")
    p.add_argument("files", nargs="+", help="[KEY=]FILE.json")
    p.add_argument("--meta", default="")
    p = sub.add_parser("d2-verdict")
    p.add_argument("out")
    p.add_argument("--scores", required=True)
    p.add_argument("--dyn", default="")
    p.add_argument("--research", default="")
    p.add_argument("--iters", default="")
    p.add_argument("--features", default="")
    p = sub.add_parser("d2-iters")
    p.add_argument("project")
    p.add_argument("sets")
    p.add_argument("out")
    p.add_argument("--dyn-projects", required=True)
    p = sub.add_parser("d2-offsets")
    p.add_argument("project")
    p.add_argument("sets")
    p.add_argument("out")
    p = sub.add_parser("d2-features")
    p.add_argument("project")
    p.add_argument("sets")
    p.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "reconstruct":
        reconstruct_cmd(a.stack_dir, a.nn, a.out, a.ctf, a.hand, a.sign, a.apix, a.nz, a.ctf_file,
                        tuple(float(x) for x in a.offset.split(",")),
                        tuple(int(x) for x in a.region.split(",")) if a.region else None, f16=a.f16)
    elif a.cmd == "run-job":
        run_job(a.project, a.type, a.label, a.chain, a.gpu, json.loads(a.kw))
    elif a.cmd == "d2-sets":
        d2_sets(a.project, a.out)
    elif a.cmd == "d2-score":
        d2_score(a.project, a.sets, a.out, a.ctf_file, a.emd, a.what, a.gpu_note)
    elif a.cmd == "d2-research":
        d2_research(a.project, a.sets, a.out, a.gpu_note)
    elif a.cmd == "d2-dynexport":
        d2_dynexport(a.project, a.sets, a.out, a.dyn_b4)
    elif a.cmd == "d2-dynscore":
        d2_dynscore(a.out_dir, a.dyn_b4, a.gpu, a.out)
    elif a.cmd == "d5":
        CROP_MAP.update({int(k): int(v) for k, v in (x.split("=") for x in a.crop_map.split(",") if x)})
        d5(a.project, dict(x.split("=", 1) for x in a.arm), a.out, a.model, a.pos_job, a.ctf_file,
           [tuple(p_.split(",")) for p_ in a.pair], a.gpu_note)
    elif a.cmd == "dynamo-abp":
        dynamo_abp(a.name, a.work, a.exp, ROUNDS[a.rounds], a.gpu, a.initial, a.templates.split(":"))
    elif a.cmd == "abp-links":
        print(abp_links(a.work, a.name, a.ite))
    elif a.cmd == "timing-audit":
        timing_audit(a.gpumon, json.load(open(a.runs)), a.out)
    elif a.cmd == "collect":
        collect(a.out, a.files, a.meta)
    elif a.cmd == "d2-verdict":
        d2_verdict(a.scores, a.dyn, a.research, a.iters, a.features, a.out)
    elif a.cmd == "d2-iters":
        d2_iters(a.project, a.sets, a.out, a.dyn_projects)
    elif a.cmd == "d2-offsets":
        d2_offsets(a.project, a.sets, a.out)
    elif a.cmd == "d2-features":
        d2_features(a.project, a.sets, a.out)
    elif a.cmd == "geomcheck":
        geomcheck(a.dep, a.ours, a.out, tuple(int(x) for x in a.region.split(",")), a.res,
                  ours_offset=tuple(float(x) for x in a.ours_offset.split(",")))


if __name__ == "__main__":
    main()

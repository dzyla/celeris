# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Map quality of Refine3D arms against a cryoSPARC refinement of the same particles, every map scored the same way.

    python scripts/mapquality_eval.py --project P --sym C4 --model 5U6O.cif --band 4.5 3.6 \\
        --cs-halves J41_half_A.mrc J41_half_B.mrc --cs-particles J41_006_particles.cs --out hcn1.jsonl \\
        --arm "def:reference_map=/path/ini.mrc,poses=none" --arm "lr:reference_map=...,poses=none,local_reg=true"

An arm is label:key=value,... of Refine3D settings (poses=JOB or none, particles=JOB; env_NAME=value sets an
environment variable while it runs). Arms run inline, one after another, in this process; an arm whose label has a
finished Refine3D is scored again, not re-run. The project must be a copy (scripts add jobs to it).

Every map pair - each arm's unfiltered half maps and the reference's (--cs-halves; RELION / cryoSPARC files) - is
scored by `score_halves`:
  - Sharpen's code (sharpen.postprocess via api.sharpen_maps) with the automatic mask from those halves: corrected
    masked FSC 0.143 / 0.5 (interpolated crossings), its mean in --band, B-factor;
  - the model placed by FitModel's global search (both hands) into the half-map average: map-model FSC in the model
    mask (0.5 crossing, mean in --band; validate), CC_mask of that average;
  - the model refined into the MASKED sharpened map (modelrefine.refine_model at the map's resolution) and scored by
    modelval.report on it: q_mean, cc_mask, cc_volume, cc_peaks, cc_box. Masked vs masked: an unmasked map's cc_box is
    its solvent (and a masked map's mostly the mask), so judge by q_mean / cc_mask / cc_peaks and the FSCs.
--cs-particles (a cryoSPARC .cs of the same particles): per-particle angle between each arm's pose and the
reference's (frame and hand found from the poses themselves; symmetry copies count as the same pose): median and the
share > 5 / 20 deg, matched by stack file and slice.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from celeris import gpu, modelval  # noqa: E402
from celeris.maputil import fsc_crossing, read_mrc  # noqa: E402


def kv(text: str) -> dict:
    out = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        elif "/" in v and not v.startswith("/") and re.fullmatch(r"[\d/]+", v):
            out[k] = tuple(int(x) for x in v.split("/") if x)
        else:
            try:
                out[k] = int(v) if v.lstrip("-").isdigit() else float(v)
            except ValueError:
                out[k] = v
    return out


def band_mean(curve, box_a: float, lo_a: float, hi_a: float) -> float:
    c = np.asarray(curve, float)
    i0, i1 = int(np.ceil(box_a / lo_a)), int(np.floor(box_a / hi_a))
    seg = c[i0:i1 + 1]
    seg = seg[np.isfinite(seg)]
    return float(seg.mean()) if len(seg) else float("nan")


def crossing_a(curve, box_a: float, thr: float) -> float:
    c = np.nan_to_num(np.asarray(curve, float), nan=0.0)
    return round(box_a / max(fsc_crossing(c, thr), 1e-6), 3)


def fit_dock(m, target, apix):
    """FitModel's global search, both hands (a placement in the mirrored map mirrored back)."""
    from dataclasses import replace
    from celeris import modelfit
    r = modelfit.fit_model(m, target, apix, search="global", check_hand=True, log=lambda *x: None)
    out = r["model"]
    if r["hand_flipped"]:
        xyz = np.array(out.xyz, np.float64)
        xyz[:, 2] = 2 * (target.shape[0] // 2) * apix - xyz[:, 2]
        out = replace(out, xyz=xyz)
    return out, dict(fit_cc=round(float(r["cc"]), 4), hand_flipped=bool(r["hand_flipped"]))


def score_halves(h1, h2, apix: float, model, band, refine_model: bool = True, b_factor: float = 0.0,
                 log=print, tag: str = "") -> dict:
    from celeris import api, modelrefine
    t0 = time.perf_counter()
    h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
    n = h1.shape[0]
    box_a = n * apix
    sh = api.sharpen_maps(h1, h2, apix, b_factor=b_factor)
    fc = sh["fsc"].curves["corrected"].to_numpy()
    res = float(sh["resolution_a"])
    row = dict(box=n, apix=round(float(apix), 4), res_a=round(res, 3), fsc143_a=crossing_a(fc, box_a, 0.143),
               fsc05_a=crossing_a(fc, box_a, 0.5), half_band=round(band_mean(fc, box_a, *band), 4),
               b_factor=round(float(sh["b_factor"]), 1), mask_vol_m=round(float(sh["mask"].sum()) * apix ** 3 / 1e6, 3),
               unmasked143_a=crossing_a(sh["fsc"].curves["unmasked"].to_numpy(), box_a, 0.143))
    if model is None:
        return row
    avg = 0.5 * (h1 + h2)
    docked, info = fit_dock(model, avg, apix)
    row.update(info)
    r = modelval.validate(avg, docked, apix, h1, h2, q=False, log=lambda *a: None)
    c = r["curves"]
    row.update(mm05_a=crossing_a(c["map_model_masked"], box_a, 0.5),
               mm_band=round(band_mean(c["map_model_masked"], box_a, *band), 4),
               mm_expected_band=round(band_mean(c["expected_map_model"], box_a, *band), 4),
               avg_cc_mask=round(float(r["summary"]["cc_mask"]), 4))
    del r
    gpu.empty_cache()
    if refine_model:
        mm = sh["map_masked"]
        rr = modelrefine.refine_model(docked, mm, apix, res, log=lambda *a: None)
        s = modelval.report(mm, rr["model"], apix, res_a=res, q=True, geometry=False, log=lambda *a: None)["summary"]
        row.update({f"m_{k}": (round(float(s[k]), 4) if s.get(k) is not None else None)
                    for k in ("q_mean", "cc_mask", "cc_volume", "cc_peaks", "cc_box")})
        del rr, s
        gpu.empty_cache()
    row["score_s"] = round(time.perf_counter() - t0, 1)
    log(f"[score] {tag} " + json.dumps(row, default=float), flush=True)
    return row


# --------------------------------------------------------------------------- poses vs a cryoSPARC refinement
def _rotvec_to_matrix(r: np.ndarray) -> np.ndarray:
    th = np.linalg.norm(r, axis=1)
    k = r / np.maximum(th, 1e-12)[:, None]
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


def _angle(Ra: np.ndarray, Rb: np.ndarray) -> np.ndarray:
    """Angle (deg) of Ra^T Rb, elementwise over leading dims."""
    tr = np.einsum("...ij,...ij->...", Ra, Rb)
    return np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))


def _axis(R: np.ndarray) -> np.ndarray:
    """Unit rotation axes (n, 3) of rotation matrices (n, 3, 3) (from the antisymmetric part; 0 for no rotation)."""
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def _stack_key(path: str) -> str:
    b = os.path.basename(str(path))
    return re.sub(r"^\d{6,}_", "", b)        # cryoSPARC's import prefix


def cs_reference(path: str):
    cs = np.load(path)
    keys = [_stack_key(p.decode() if isinstance(p, bytes) else p) for p in cs["blob/path"]]
    idx = cs["blob/idx"].astype(np.int64)
    A = np.transpose(_rotvec_to_matrix(cs["alignments3D/pose"].astype(np.float64)), (0, 2, 1))  # pose = rotvec(A^T)
    extra = {k.split("/")[-1]: np.asarray(cs[k]) for k in ("alignments3D/alpha", "alignments3D/error", "alignments3D/shift",
                                                          "alignments3D/split") if k in cs.dtype.names}
    return {(k, int(i)): j for j, (k, i) in enumerate(zip(keys, idx))}, A, extra


def pose_agreement(prj_store, job, ref, sym: str, log=print, save: str = "") -> dict:
    """Per-particle angle to the reference's pose, the frame (and hand) between them found from the poses. save: an
    .npz of the angle, this job's per-particle columns and the reference's (cs_alpha, cs_error, cs_split)."""
    from celeris import abinitio as ab
    from celeris.export import aligned_rows
    lookup, A_cs, cs_cols = ref
    pj, t, kind = aligned_rows(prj_store, prj_store.job(job.name))
    if kind != "3d":
        return {}
    parts = prj_store.particles(pj)
    p_of = dict(zip(parts["uid"].to_numpy(), zip(parts["stack"].map(_stack_key), parts["slice"].astype(int))))
    ours, theirs = [], []
    for i, u in enumerate(t["uid"]):
        key = p_of.get(int(u))
        if key is None:
            continue
        j = lookup.get(key)
        if j is None:
            j = lookup.get((key[0], key[1] - 1))     # 1-based slices
        if j is not None:
            ours.append(i)
            theirs.append(j)
    if len(ours) < 100:
        log(f"[poses] only {len(ours)} particles matched the reference", flush=True)
        return dict(pose_matched=len(ours))
    ours, theirs = np.asarray(ours), np.asarray(theirs)
    A = ab.euler_to_matrix(t["rot"][ours], t["tilt"][ours], t["psi"][ours]).double().numpy()
    B = A_cs[theirs]
    S = ab.symmetry_ops(sym).double().numpy()                     # (k, 3, 3), our frame
    D = np.diag([-1.0, -1.0, 1.0])
    rng = np.random.default_rng(0)
    sub = rng.choice(len(A), min(3000, len(A)), replace=False)
    best = None
    for flip in (False, True):
        Bf = D @ B @ D if flip else B
        for side in ("right", "left"):
            Q = np.transpose(Bf[sub], (0, 2, 1)) @ A[sub] if side == "right" else A[sub] @ np.transpose(Bf[sub], (0, 2, 1))
            cand = Q[rng.choice(len(Q), min(200, len(Q)), replace=False)]
            for q in cand:
                qs = q[None] @ S if side == "right" else S @ q[None]                 # its symmetry copies
                n_ok = int((_angle(qs[None], Q[:, None]).min(1) < 5).sum())
                if best is None or n_ok > best[0]:
                    best = (n_ok, flip, side, q)
    n_ok, flip, side, q = best
    Bf = D @ B @ D if flip else B
    pred = Bf @ q[None] if side == "right" else q[None] @ Bf
    # symmetry copies of our pose: A S_k and A are the same view of a symmetric map
    dk = _angle((A[:, None] @ S[None]), pred[:, None])
    d, kb = dk.min(1), dk.argmin(1)
    # the error's rotation axis: in the map frame (z = the symmetry axis: a turn about it) and in the image (z = the
    # viewing direction: an in-plane turn)
    As = A @ S[kb]
    ax_map = _axis(np.transpose(As, (0, 2, 1)) @ pred)
    ax_img = _axis(pred @ np.transpose(As, (0, 2, 1)))
    out = dict(pose_matched=int(len(A)), pose_median_deg=round(float(np.median(d)), 3),
               pose_le3=round(float((d <= 3).mean()), 4), pose_le10=round(float((d <= 10).mean()), 4),
               pose_gt5=round(float((d > 5).mean()), 4), pose_gt20=round(float((d > 20).mean()), 4),
               pose_frame=f"{'flip,' if flip else ''}{side}", pose_frame_support=round(n_ok / len(sub), 3))
    log(f"[poses] {job.name}: {json.dumps(out)}", flush=True)
    if save:
        cols = {k: np.asarray(v)[ours] for k, v in t.items() if np.asarray(v).dtype.kind in "fiub"}
        np.savez_compressed(save, angle=d, err_axis_map=ax_map, err_axis_img=ax_img, **cols,
                            **{f"cs_{k}": v[theirs] for k, v in cs_cols.items()})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--model", default="")
    ap.add_argument("--band", type=float, nargs=2, default=(4.5, 3.6))
    ap.add_argument("--particles", default="", help="the particle job (default: the poses job's)")
    ap.add_argument("--cs-halves", nargs=2, default=None)
    ap.add_argument("--cs-particles", default="")
    ap.add_argument("--cs-label", default="cryoSPARC")
    ap.add_argument("--score-jobs", nargs="*", default=[], help="finished jobs to score as they are (no run)")
    ap.add_argument("--no-model-refine", action="store_true")
    ap.add_argument("--set", default="", help="settings shared by every arm")
    ap.add_argument("--arm", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import celeris as cel
    prj = cel.open(a.project)
    st = prj.store
    model = modelval.read_model(a.model) if a.model else None
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line).get("arm"))
            except ValueError:
                pass

    def emit(row):
        with open(a.out, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print("[row] " + json.dumps(row, default=float), flush=True)

    ref = cs_reference(a.cs_particles) if a.cs_particles else None
    if a.cs_halves and a.cs_label not in done:
        (h1, apix), (h2, _) = read_mrc(a.cs_halves[0]), read_mrc(a.cs_halves[1])
        emit(dict(arm=a.cs_label, **score_halves(h1, h2, apix, model, a.band, not a.no_model_refine, tag=a.cs_label)))
    for jn in a.score_jobs:
        j = prj.job(int(jn) if str(jn).isdigit() else jn)
        if j.name in done:
            continue
        try:
            h1, h2, apix = j.half_maps()
        except Exception as e:          # purged half maps: nothing to score
            print(f"[score] {j.name}: {e!r}", flush=True)
            continue
        row = dict(arm=j.name, job=j.name, seconds=j.summary.get("seconds"))
        row.update(score_halves(h1, h2, apix, model, a.band, not a.no_model_refine, tag=j.name))
        if ref is not None:
            try:
                row.update(pose_agreement(st, j, ref, a.sym, save=os.path.splitext(a.out)[0] + f"_{j.name}_poses.npz"))
            except Exception as e:      # a diagnostic: never lose the arm's row over it
                import traceback
                traceback.print_exc()
                row["pose_error"] = repr(e)
        emit(row)
    for arm in a.arm:
        name, _, sets = arm.partition(":")
        if name in done:
            continue
        rs = dict(kv(a.set), **kv(sets))
        env = {k[4:]: str(v) for k, v in rs.items() if k.startswith("env_")}
        rs = {k: v for k, v in rs.items() if not k.startswith("env_")}
        label = f"mq_{name}"
        have = st.jobs("Refine3D")
        have = have[(have["label"] == label) & (have["status"] == "finished")]
        if len(have):
            j = prj.job(int(have["id"].iloc[-1]))
        else:
            old = {k: os.environ.get(k) for k in env}
            os.environ.update(env)
            try:
                if "particles" not in rs and a.particles:
                    rs["particles"] = int(a.particles)
                j = prj.run("Refine3D", sym=a.sym, label=label, inline=True, log=print, **rs)
            except Exception as e:      # one failed arm must not end the others
                import traceback
                traceback.print_exc()
                emit(dict(arm=name, settings=rs, env=env, error=repr(e)))
                continue
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        s = j.summary
        row = dict(arm=name, settings=rs, env=env, job=j.name, seconds=s.get("seconds"),
                   job_res_a=s.get("resolution_a"), job_res_interp_a=s.get("resolution_interp_a"),
                   particles=s.get("particles_used"), iterations=len(s.get("history") or []))
        h1, h2, apix = j.half_maps()
        row.update(score_halves(h1, h2, apix, model, a.band, not a.no_model_refine, tag=name))
        if ref is not None:
            try:
                row.update(pose_agreement(st, j, ref, a.sym, save=os.path.splitext(a.out)[0] + f"_{name}_poses.npz"))
            except Exception as e:      # a diagnostic: never lose the arm's row over it
                import traceback
                traceback.print_exc()
                row["pose_error"] = repr(e)
        emit(row)
        gpu.empty_cache()


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Tilt-series alignments scored against the truth of a simulated series (scripts/tomo_sim_truth.py).

    python scripts/tomo_align_truth.py run OUT.json --project P --tilts JOB --truth SIM_truth.json \
        [--arm celeris --settings 'k=v;...'] [--arm imod --alignments DIR] [--label L] [--case SIM_01]
    python scripts/tomo_align_truth.py score OUT.json [OUT2.json ...]

run: celeris = a TomoAlign job on the tilt-series job JOB (its settings overridden by --settings); any other arm = a
TomoImport of JOB with --alignments (IMOD .xf + .tlt, AreTomo .aln: tomo_external.py), so every arm is read through
the same tilt table.

Score (gauge-free): every particle centre and gold bead of the truth is seen in each tilt at its true image position
(the simulator's m_t [A_t X]_xy + s_t + warp_t). With an arm's geometry (A_t, s_t) each point's 3D position is
triangulated by least squares over the tilts it is seen in and projected again; the residual (Å) is what that
geometry cannot explain (a move, turn or scale of the arm's whole frame is absorbed by the triangulation). Per tilt:
the rms over its points; summary: median over tilts, 90th percentile, rms at |tilt| >= 40 deg, max. The oracle arm
(the truth's A_t, s_t without magnification or warp) is the floor of a rigid per-tilt model. Also the tilt-axis error
(z_rot - truth, deg, median) and the spread of the tilt-angle error after its mean (a common offset only turns the
tomogram).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def kv(text):
    out = {}
    for item in [x for x in (text or "").split(";") if x.strip()]:
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip()
    return out


def truth_positions(truth):
    """True image positions (T, M, 2) Å of the truth's points (particles, gold), visibility (T, M), truth A, s;
    tilts in z_value order."""
    import torch
    from celeris.tomo_io import tilt_matrices
    from tomo_sim_truth import warp
    tl = sorted(truth["tilts"], key=lambda t: t["z_value"])
    X = np.array([p[0] for p in truth["particles"]] + truth["gold"], np.float64).reshape(-1, 3)
    A = tilt_matrices(np.zeros(len(tl)), np.array([t["tilt"] for t in tl]), np.array([t["axis"] for t in tl]))
    half = truth["warp_half_a"]
    lim = truth["n"] * truth["apix"] / 2 * 0.95
    Y = np.zeros((len(tl), len(X), 2))
    for i, t in enumerate(tl):
        p = t["mag"] * np.einsum("ij,mj->mi", A[i, :2], X) + np.array(t["shift_a"])
        w = warp(torch.as_tensor(p, dtype=torch.float32), torch.as_tensor(np.array(t["warp"]), dtype=torch.float32),
                 half)
        Y[i] = p + w.numpy()
    vis = (np.abs(Y) < lim).all(2)
    return Y, vis, A, np.array([t["shift_a"] for t in tl]), tl


def residuals(A, s, Y, vis, ok_tilts):
    """Per tilt rms (T,) of the triangulate-and-reproject residual; tilts not ok: nan."""
    T, M, _ = Y.shape
    P = A[:, :2]
    res2 = np.full((T, M), np.nan)
    for m in range(M):
        tt = np.where(vis[:, m] & ok_tilts)[0]
        if len(tt) < 5:
            continue
        X = np.linalg.lstsq(P[tt].reshape(-1, 3), (Y[tt, m] - s[tt]).reshape(-1), rcond=None)[0]
        e = Y[tt, m] - (np.einsum("tij,j->ti", P[tt], X) + s[tt])
        res2[tt, m] = (e ** 2).sum(1)
    with np.errstate(invalid="ignore", all="ignore"):
        return np.sqrt(np.nanmean(res2, 1))


def summarise(rms, tilts):
    ok = np.isfinite(rms)
    hi = ok & (np.abs(tilts) >= 40)
    return dict(n_tilts=int(ok.sum()), median_rms=float(np.median(rms[ok])), p90_rms=float(np.percentile(rms[ok], 90)),
                rms_hi=float(np.sqrt(np.mean(rms[hi] ** 2))) if hi.any() else None, max_rms=float(np.max(rms[ok])))


def score_job(P, job, truth):
    from celeris.tomo_io import TiltSeriesSet, tilt_matrices
    ts = TiltSeriesSet.load(P, P.job(job))
    Y, vis, _, _, tl = truth_positions(truth)
    c = ts.tilts
    names = [x["name"] for x in ts.series]
    i = names.index(truth["name"]) if truth.get("name") in names else 0       # (the truth's series: z values repeat
    zi = {int(c["z_value"][r]): int(r) for r in ts.rows(i)}                    # between series)
    T = len(tl)
    A = np.zeros((T, 3, 3))
    s = np.zeros((T, 2))
    ok = np.zeros(T, bool)
    yt, zr = np.full(T, np.nan), np.full(T, np.nan)
    for i, t in enumerate(tl):
        r = zi.get(int(t["z_value"]))
        if r is None or not bool(c["enabled"][r]) or not np.isfinite(float(c["x_shift_a"][r])):
            continue
        A[i] = tilt_matrices(np.array([c["x_tilt"][r]]), np.array([c["y_tilt"][r]]), np.array([c["z_rot"][r]]))[0]
        s[i] = [c["x_shift_a"][r], c["y_shift_a"][r]]
        yt[i], zr[i] = float(c["y_tilt"][r]), float(c["z_rot"][r])
        ok[i] = True
    rms = residuals(A, s, Y, vis, ok)
    nom = np.array([t["nominal"] for t in tl])
    tt = np.array([t["tilt"] for t in tl])
    ax = np.array([t["axis"] for t in tl])
    turned = bool(np.nanmedian(np.abs(((zr - ax) + 180) % 360 - 180)) > 90)   # the same line, turned: tilts negated
    if turned:
        zr, yt = zr + 180, -yt
    dax = ((zr - ax) + 180) % 360 - 180
    dtl = yt - tt
    return dict(per_tilt=dict(nominal=nom.tolist(), rms=rms.tolist(), axis_err=dax.tolist(), tilt_err=dtl.tolist()),
                summary=summarise(rms, nom), axis_err_median=float(np.nanmedian(dax)),
                tilt_err_spread=float(np.nanstd(dtl - np.nanmean(dtl))), tilt_offset=float(np.nanmean(dtl)),
                turned=turned, left_out=int(T - ok.sum()))


def oracle(truth):
    Y, vis, A, s, tl = truth_positions(truth)
    rms = residuals(A, s, Y, vis, np.ones(len(tl), bool))
    return dict(summary=summarise(rms, np.array([t["nominal"] for t in tl])), per_tilt=dict(rms=rms.tolist()))


def cmd_run(a):
    from celeris import tomojobs
    from celeris.project import Project
    from public_record import public_arguments
    P = Project(a.project)
    truth = json.load(open(a.truth))
    out = json.load(open(a.out)) if os.path.isfile(a.out) else {}
    out.setdefault("runs", []).append(public_arguments(a, case=a.case or None))
    arms = out.setdefault("arms", {})
    arms.setdefault("oracle", oracle(truth))
    reg = tomojobs.tomo_registry()
    t0 = time.time()
    if a.arm == "celeris":
        j = tomojobs.new_job(P, "TomoAlign", {"tilts": int(a.tilts)}, kv(a.settings))
        reg["TomoAlign"].run(P, j)
    else:
        st = dict(alignments=a.alignments)
        st.update(kv(a.settings))
        j = tomojobs.new_job(P, "TomoImport", {"tilts": int(a.tilts)}, st)
        reg["TomoImport"].run(P, j)
    sec = time.time() - t0
    r = score_job(P, j.id, truth)
    summ = P.summary_of(j.id) or {}
    r.update(job=j.name, seconds=round(sec, 1), engine=summ.get("engine"))
    label = a.arm + (f"[{a.label}]" if a.label else "")
    arms[label] = r
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print(label, json.dumps(r["summary"]), f"axis {r['axis_err_median']:+.2f}", f"tilt sd {r['tilt_err_spread']:.2f}",
          f"({sec:.0f} s)", flush=True)


def cmd_score(a):
    for f in [a.out] + a.more:
        r = json.load(open(f))
        print(f"## {os.path.basename(f)}")
        print("| arm | tilts | median rms (A) | p90 | rms >= 40 deg | max | axis err (deg) | tilt err sd (deg) |")
        print("|---|---|---|---|---|---|---|---|")
        for k, v in r["arms"].items():
            s = v["summary"]
            print(f"| {k} | {s['n_tilts']} | {s['median_rms']:.1f} | {s['p90_rms']:.1f} | "
                  f"{(s['rms_hi'] or float('nan')):.1f} | {s['max_rms']:.1f} | "
                  f"{v.get('axis_err_median', float('nan')):+.2f} | {v.get('tilt_err_spread', float('nan')):.2f} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("out")
    ap.add_argument("more", nargs="*")
    ap.add_argument("--project")
    ap.add_argument("--tilts")
    ap.add_argument("--truth")
    ap.add_argument("--arm", default="celeris")
    ap.add_argument("--alignments", default="")
    ap.add_argument("--settings", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--case", default="")
    a = ap.parse_args()
    dict(run=cmd_run, score=cmd_score)[a.cmd](a)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Where landmark (patch) tilt-series alignment goes wrong, stage by stage, against a reference alignment of the same
tilts (IMOD .xf, RELION star): per tilt the observations kept after tracking / the first adjustment / measuring again,
the shift error after the gauge (tomo_align.gauge_difference) of the coarse shifts, the first and the final solution,
and the observations' residual under the reference geometry (each landmark's 3D position fitted to its observations
with the reference's angles and shifts): observations that fit the reference badly are tracking errors, observations
that fit it well while the solution is off mean an ill-determined adjustment.

usage: python scripts/tomo_align_diag.py OUT.json (the tomo_align_eval.py inputs: --stack / --tlt / --xf / --apix /
       --psi, --relion / --name or --project / --name [--xf --tlt --ref-map]) [--modes ...] [--align-apix 8]
"""
import json
import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from celeris import gpu                                                    # noqa: E402
from celeris import tomo_align as ta                                       # noqa: E402
import tomo_align_eval as ev                                               # noqa: E402


def per_tilt_error(ref, A_al, s_al, T):
    Ar, sr = ev.geometry(ref)
    _, diff = ta.gauge_difference(Ar, s_al, sr)
    return np.hypot(diff[:, 0], diff[:, 1])


def ref_fit_residual(obs, ref):
    """Each landmark's 3D position fitted to its observations under the reference geometry; residual (n,) Å."""
    Ar, sr = ev.geometry(ref)
    A2 = Ar[:, :2]
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    r = np.full(len(obs), np.nan)
    for k in np.unique(m):
        sel = np.flatnonzero(m == k)
        if len(sel) < 2:
            continue
        J = A2[t[sel]].reshape(-1, 3)
        y = (obs[sel, 2:4] - sr[t[sel]]).reshape(-1)
        P = np.linalg.lstsq(J, y, rcond=None)[0]
        r[sel] = np.linalg.norm(np.einsum("nij,j->ni", A2[t[sel]], P) + sr[t[sel]] - obs[sel, 2:4], axis=1)
    return r


def tilt_table(obs, used, resid, T):
    t = obs[used, 1].astype(int)
    n = np.bincount(t, minlength=T)
    res = np.array([np.nanmedian(resid[used][t == k]) if (t == k).any() else np.nan for k in range(T)])
    return n, res


def r1(x):
    return [None if not np.isfinite(v) else round(float(v), 1) for v in np.asarray(x, float)]


def diag(images, apix_img, tilt, psi0, ref, s, log):
    dev = gpu.default()
    T = len(tilt)
    out = {}
    ims = [ta.prepare(im(), apix_img, s.apix, dev) for im in images]
    patch_a = s.patch_a or 640.0
    bp = [ta.bandpass(x, s.apix, patch_a / 4, 0.6 * s.apix) for x in ims]
    coarse_in = [ta.bandpass(x, s.apix, 500.0, 1.5 * s.apix) for x in ims]
    psi = psi0
    if s.axis_search:
        ax = ta.find_tilt_axis(images, apix_img, tilt, psi0, dev, None, -1.0, log)
        if ax.get("found") and ax["off_nominal_deg"] > s.psi_range_deg and ax["nominal_worse"]:
            psi = float(ax["psi"])
    out["psi_start"] = psi
    A0 = ev.tilt_matrices(np.zeros(T), tilt, np.full(T, psi))
    t0 = time.time()
    coarse = ta.coarse_shifts(coarse_in, tilt, psi, s.apix)
    out["coarse_err"] = r1(per_tilt_error(ref, A0, coarse, T)) if ref is not None else None
    obs, shifts, M, info = ta.track(bp, tilt, psi, coarse, s.apix, s, log)
    n_track = np.bincount(obs[:, 1].astype(int), minlength=T)
    obs_s = ta._drop_sparse(obs, T, M, s.min_fraction)
    n_sparse = np.bincount(obs_s[:, 1].astype(int), minlength=T)
    out["seeded"] = int(M)
    out["landmarks_after_tracking"] = int(len(np.unique(obs_s[:, 0])))
    out["obs_tracking"] = n_track.tolist()
    out["obs_after_sparse"] = n_sparse.tolist()
    if ref is not None:
        out["tracked_shift_err"] = r1(per_tilt_error(ref, A0, shifts, T))
        rr = ref_fit_residual(obs, ref)
        tt = obs[:, 1].astype(int)
        out["tracking_obs_vs_ref_median_per_tilt"] = r1([np.nanmedian(rr[tt == k]) if (tt == k).any() else np.nan
                                                         for k in range(T)])
        out["tracking_obs_vs_ref_quantiles"] = r1(np.nanpercentile(rr, [50, 75, 90, 95]))
        ncc = obs[:, 4]
        bad = rr > 3 * np.nanmedian(rr)
        out["tracking_bad_share"] = round(float(np.nanmean(bad)), 3)
        out["ncc_good_bad_median"] = [round(float(np.median(ncc[~bad & np.isfinite(rr)])), 3) if (~bad).any() else None,
                                      round(float(np.median(ncc[bad])), 3) if bad.any() else None]
    scan = []                                         # a tilt-angle scale error: residual of the tracked observations
    for kap in np.linspace(-0.04, 0.04, 17):
        sk = ta.bundle_adjust(obs_s[:, :4], tilt * (1 + kap), psi, M, info["ref"], s.psi_range_deg, s.fit_psi)
        scan.append([round(float(kap), 3), round(float(np.nanmedian(sk.resid[sk.used])), 2), int(sk.used.sum())])
    out["kappa_scan"] = scan
    for sig in (0.25, 1.0, 3.0):
        sk = ta.bundle_adjust(obs_s[:, :4], tilt, psi, M, info["ref"], s.psi_range_deg, s.fit_psi, angle_sigma_deg=sig)
        k = np.polyfit(tilt, sk.dtheta, 1)[0]
        out[f"angles_sigma{sig:g}"] = dict(resid_median=round(float(np.nanmedian(sk.resid[sk.used])), 2),
                                           dtheta=r1(sk.dtheta * 100), dtheta_slope=round(float(k), 4),
                                           dpsi_rms=round(float(np.sqrt(np.mean(sk.dpsi ** 2))), 3))
    sol = ta.bundle_adjust(obs_s[:, :4], tilt, psi, M, info["ref"], s.psi_range_deg, s.fit_psi)
    A1 = sol.matrices(tilt)
    n1, res1 = tilt_table(obs_s, sol.used, sol.resid, T)
    out["first"] = dict(psi=round(sol.psi, 2), used=n1.tolist(), resid_median=r1(res1),
                        shift_err=r1(per_tilt_error(ref, A1, sol.shifts, T)) if ref is not None else None)
    obs_c = obs_s
    for k, radius in enumerate((4 * np.nanmedian(sol.resid[sol.used]) + 2 * s.apix, 2.5 * s.apix)):
        new = ta._drop_sparse(ta.remeasure(bp, sol, tilt, s.apix, s, info, M, radius), T, M, s.min_fraction)
        if len(new) == 0 or len(np.unique(new[:, 0])) < 3:
            out[f"remeasure{k}"] = dict(radius=round(radius, 1), landmarks=0)
            break
        sol2 = ta.bundle_adjust(new[:, :4], tilt, sol.psi, M, info["ref"], 1.0, s.fit_psi, angle_sigma_deg=ta.ANGLE_SIGMA_DEG)
        n2, res2 = tilt_table(new, sol2.used, sol2.resid, T)
        A2 = sol2.matrices(tilt)
        d = dict(radius=round(radius, 1), landmarks=int(len(np.unique(new[sol2.used, 0]))), psi=round(sol2.psi, 2),
                 used=n2.tolist(), resid_median=r1(res2),
                 shift_err=r1(per_tilt_error(ref, A2, sol2.shifts, T)) if ref is not None else None)
        if ref is not None:
            rr = ref_fit_residual(new[sol2.used], ref)
            tt = new[sol2.used, 1].astype(int)
            d["obs_vs_ref_median_per_tilt"] = r1([np.nanmedian(rr[tt == j]) if (tt == j).any() else np.nan for j in range(T)])
            d["obs_vs_ref_quantiles"] = r1(np.nanpercentile(rr, [50, 75, 90, 95]))
            d["own_resid_quantiles"] = r1(np.nanpercentile(sol2.resid[sol2.used], [50, 75, 90, 95]))
        out[f"remeasure{k}"] = d
        sol, obs_c = sol2, new
    out["seconds"] = round(time.time() - t0, 1)
    if ref is not None:
        e = np.asarray([x if x is not None else np.nan for x in out.get("remeasure1", out.get("remeasure0", out["first"]))
                        .get("shift_err") or []], float)
        if len(e):
            out["final_shift_rms"] = round(float(np.sqrt(np.nanmean(e ** 2))), 2)
    return out


def diag_contours(images, apix_img, tilt, psi0, ref, s, log):
    """Contour tracking, the bundle solved on all pieces and on the pieces of each height tercile / image region alone:
    does the disagreement with the reference depend on which features carry the alignment?"""
    dev = gpu.default()
    T = len(tilt)
    ims = [ta.prepare(im(), apix_img, s.apix, dev) for im in images]
    bp = [ta.bandpass(x, s.apix, (s.patch_a or 640.0) / 4, 0.6 * s.apix) for x in ims]
    coarse = ta.coarse_shifts([ta.bandpass(x, s.apix, 500.0, 1.5 * s.apix) for x in ims], tilt, psi0, s.apix)
    obs, shifts, M, info = ta.track_contours(bp, tilt, psi0, coarse, s.apix, s, log)
    out = {}

    def solve(sel_pieces, name):
        keep = np.isin(obs[:, 0].astype(int), sel_pieces)
        o = obs[keep]
        ids, inv = np.unique(o[:, 0], return_inverse=True)
        o = o.copy()
        o[:, 0] = inv
        sol = ta.bundle_adjust(o[:, :4], tilt, psi0, len(ids), info["ref"], s.psi_range_deg, True)
        sol = ta.bundle_adjust(o[:, :4], tilt, sol.psi, len(ids), info["ref"], 1.0, True, angle_sigma_deg=ta.ANGLE_SIGMA_DEG)
        n = np.bincount(o[sol.used, 1].astype(int), minlength=T)
        e = per_tilt_error(ref, sol.matrices(tilt), sol.shifts, T) if ref is not None else np.full(T, np.nan)
        out[name] = dict(pieces=int(len(ids)), psi=round(sol.psi, 2), resid=round(float(np.median(sol.resid[sol.used])), 2),
                         min_obs_per_tilt=int(n.min()), shift_rms=round(float(np.sqrt(np.mean(e ** 2))), 1),
                         shift_err=r1(e), shifts=sol.shifts)
        return sol
    def solve_affine(sel_pieces, name, sol0, n_iter=15):
        """The bundle with a per-tilt linear image term: u = (I + D_t) [A_t P]_xy + s_t, D_t a free 2 x 2 (zero mean
        over the tilts: a common scale or rotation belongs to the volume), alternated with the points."""
        keep = np.isin(obs[:, 0].astype(int), sel_pieces)
        o = obs[keep]
        ids, inv = np.unique(o[:, 0], return_inverse=True)
        m, t = inv, o[:, 1].astype(int)
        u = o[:, 2:4]
        A2 = sol0.matrices(tilt)[:, :2]
        P = np.zeros((len(ids), 3))
        D = np.zeros((T, 2, 2))
        s_ = np.zeros((T, 2))
        for it in range(n_iter):
            # points: u - s = (I + D) A P  -> per point least squares
            J = np.einsum("tab,tbc->tac", np.eye(2)[None] + D, A2)[t]          # (n, 2, 3)
            y = u - s_[t]
            H = np.zeros((len(ids), 3, 3))
            g = np.zeros((len(ids), 3))
            np.add.at(H, m, np.einsum("nai,naj->nij", J, J))
            np.add.at(g, m, np.einsum("nai,na->ni", J, y))
            P = np.linalg.solve(H + 1e-6 * np.eye(3), g[..., None])[..., 0]
            q = np.einsum("nij,nj->ni", A2[t], P[m])                         # (n, 2) projected
            for k in range(T):                                                  # per tilt: u = q + D q + s
                sel = t == k
                if sel.sum() < 4:
                    continue
                X = np.c_[q[sel], np.ones(sel.sum())]                           # (n_k, 3)
                for c in range(2):
                    b = np.linalg.lstsq(X, u[sel, c] - q[sel, c], rcond=None)[0]
                    D[k, c] = b[:2]
                    s_[k, c] = b[2]
            D -= D.mean(0)
        r = np.linalg.norm(np.einsum("nab,nb->na", (np.eye(2)[None] + D)[t], np.einsum("nij,nj->ni", A2[t], P[m]))
                           + s_[t] - u, axis=1)
        _, diff = ta.gauge_difference(sol0.matrices(tilt), s_, ev.geometry(ref)[1]) if ref is not None else (None, None)
        e = np.hypot(diff[:, 0], diff[:, 1]) if ref is not None else np.full(T, np.nan)
        out[name] = dict(pieces=int(len(ids)), resid=round(float(np.median(r)), 2), shift_rms=round(float(np.sqrt(np.mean(e ** 2))), 1),
                         mag_pct=r1(100 * 0.5 * (D[:, 0, 0] + D[:, 1, 1])), shift_err=r1(e))
        return s_
    sol = solve(np.arange(M), "all")
    order = np.argsort(tilt)
    seen = np.zeros((M, T), bool)
    seen[obs[:, 0].astype(int), obs[:, 1].astype(int)] = True
    out["obs_per_tilt"] = seen.sum(0)[order].tolist()
    out["pieces_linking_neighbours"] = [int((seen[:, order[k]] & seen[:, order[k + 1]]).sum()) for k in range(T - 1)]
    out["tracks"] = info.get("tracks")
    z = sol.points[:, 2]
    x = sol.points[:, 0] * np.cos(np.radians(sol.psi)) + sol.points[:, 1] * np.sin(np.radians(sol.psi))
    has = np.isfinite(z) & (np.bincount(obs[:, 0].astype(int), minlength=M) > 0)
    q = np.nanpercentile(z[has], [33.3, 66.7])
    out["z_percentiles"] = r1(np.nanpercentile(z[has], [5, 33.3, 50, 66.7, 95]))
    for name, sel in (("z_low", has & (z < q[0])), ("z_mid", has & (z >= q[0]) & (z <= q[1])), ("z_high", has & (z > q[1])),
                      ("left", has & (x < np.median(x[has]))), ("right", has & (x >= np.median(x[has])))):
        try:
            solve(np.flatnonzero(sel), name)
        except Exception as e:                                  # noqa: BLE001
            out[name] = dict(error=str(e)[:200])
    A = sol.matrices(tilt)

    def apart(a, b):
        _, d = ta.gauge_difference(A, a, b)
        return round(float(np.sqrt(np.mean((d ** 2).sum(1)))), 1)
    if "shifts" in out.get("left", {}) and "shifts" in out.get("right", {}):
        out["left_vs_right_rigid"] = apart(out["left"]["shifts"], out["right"]["shifts"])
    sa = {}
    for name, sel in (("affine_all", has), ("affine_left", has & (x < np.median(x[has]))),
                      ("affine_right", has & (x >= np.median(x[has])))):
        try:
            sa[name] = solve_affine(np.flatnonzero(sel), name, sol)
        except Exception as e:                                  # noqa: BLE001
            out[name] = dict(error=str(e)[:200])
    if "affine_left" in sa and "affine_right" in sa:
        out["left_vs_right_affine"] = apart(sa["affine_left"], sa["affine_right"])
    for v in out.values():
        if isinstance(v, dict):
            v.pop("shifts", None)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    for k in ("--stack", "--tlt", "--xf", "--relion", "--name", "--project", "--modes"):
        ap.add_argument(k)
    ap.add_argument("--apix", type=float, default=0.0)
    ap.add_argument("--psi", type=float, default=0.0)
    ap.add_argument("--ref-map", default="none")
    ap.add_argument("--align-apix", type=float, default=8.0)
    ap.add_argument("--contours", action="store_true", help="diag_contours instead of the seeded tracker's stages")
    args = ap.parse_args()
    ev.DEV = gpu.default()
    images, apix_img, tilt, psi0, ref = ev.load_stack(args)
    if "match" in ev.EXTRA:
        k = ev.EXTRA["match"]
        images, tilt = [images[t] for t in k], tilt[k]
        ref = {key: np.asarray(v)[k] for key, v in ref.items()}
    res = dict(tilt=tilt.tolist(), psi0=psi0)
    for name, kv in ev.parse_modes(args.modes or "landmarks").items():
        s = replace(ta.TomoAlignSettings(apix=args.align_apix, fiducial_nm=0.0), **kv)
        try:
            res[name] = (diag_contours if args.contours else diag)(images, apix_img, tilt, psi0, ref, s,
                                                                    lambda m: print(m, flush=True))
        except ValueError as e:
            res[name] = dict(error=str(e))
        print(name, json.dumps({k: v for k, v in res[name].items() if not isinstance(v, list)}, default=str), flush=True)
        json.dump(res, open(args.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()

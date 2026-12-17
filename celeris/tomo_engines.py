# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoAlign's alignment engines and the choice between them (`engine` auto).

One interface: an engine takes the tilt series (images, pixel size, nominal tilts and tilt axis, settings, context)
and returns a tomo_align.AlignResult with its diagnostics in `info`. Engines:

  gold        fiducial beads tracked against their mean image, bundle adjustment (tomo_align, fiducial_nm > 0)
  contours    texture patches followed from tilt to tilt, cut into pieces, bundle adjustment (tomo_align)
  grouped     the start's landmarks adjusted again by a robust bundle with grouped, interpolated per-tilt rotation,
              tilt-angle, magnification, stretch and skew, then local alignments in areas (tomo_grouped; Mastronarde &
              Held 2017)
  projection  each tilt against the reprojection of the tomogram without it (tomo_align._align_by_projection)
  reproject   contours, then rounds of patch-wise matching against whole-slab reprojections (refine_by_reprojection),
              the number of rounds chosen by the feature hold-out (a)
  features    compact 3D features (dense objects of the tomogram) measured in every tilt against their reconstruction
              from all other tilts, as landmarks of known depth, bundle-adjusted; repeated from the new geometry
  xcorr       the coarse alignment alone (each tilt cross-correlated with its neighbour, cosine-stretched, from 0 deg
              outwards): a second start for sharpness (sharpness@xcorr)
  sharpness   (autofocus) each tilt's shift moved to where the reconstruction of the others puts compact features,
              round after round, kept while the hold-out of other features improves
  bundle      the features' (or patches') landmarks adjusted with per-tilt magnification, skew and rotation and a smooth
              deformation over the image and the accumulated dose (cubic splines), its regularisation chosen by
              held-out landmarks and the landmark halves
  input       the input series' own alignment (an imported one, or TomoPolish's particle-refined shifts and warp)
  progressive AreTomo's projection matching (Zheng et al. 2022, J. Struct. Biol. X 6:100068; method reimplemented
              here from its description and the BSD-licensed AreTomo2 sources, (c) 2023 Chan Zuckerberg Institute for
              Advanced Biological Imaging; licence and notice: celeris/licenses/BSD-3-Clause-AreTomo2.txt): from the coarse (or the gold) shifts, each tilt from 0 deg outwards matched
              against the reprojection of the already aligned tilts near it in angle, back-projected into a slab of the
              specimen's thickness; passes repeated as prog_control says (aretomo since settings version 4: the
              first pass kept, stop under 2 px, a growing pass undone; settle: until the largest move is under half a
              pixel). Tilt axis from the landmarks (gold or contours) when they fit one, else the nominal; nominal tilt
              angles. With engine auto (auto_progressive, settings version 4) one more candidate of the referee on
              series without gold beads; with engine progressive the result, except where gold beads are found - then
              the engines of auto run and are chosen as by auto (bead tracks are the alignment there)

Selection (choose): every engine run is scored by the referee (tomo_quality: (a) feature hold-out on features none of
the engines aligned by, (c) common line along the tilt axis; (b) the landmark halves where the engine has landmarks);
the highest (a) score wins, the table of every engine's scores goes into the job's summary.
"""
from __future__ import annotations

import math
import time
from dataclasses import replace

import numpy as np

from . import gpu
from .tomo_io import tilt_matrices

FEATURE_ROUNDS = 4                       # features: measure / adjust rounds at most (stops when the shifts settle)
FEATURE_N = 300                          # features aligned by (as many more are found and kept for the referee)
FEATURE_SEARCH_PX = 6                    # each feature's offset searched within this many pixels (10 Å pixels)
FEATURE_MIN_PEAK = 0.1                   # weaker feature peaks are not observations
FEATURE_SCATTER = 1.5                    # features whose median offset exceeds this x the features' median are dropped
FEATURE_SETTLE_A = 0.3                   # stop when the shifts moved less than this (rms, Å, after the gauge)
FEATURE_ANGLES_MIN = 40                  # per-tilt angles (refine_tilt_angles) only with at least this many features
ENGINE_ORDER = ("gold", "contours", "grouped", "features", "bundle", "sharpness", "xcorr", "reproject", "projection",
                "input", "progressive")
CHEAP = ("gold", "contours", "xcorr", "grouped", "features", "sharpness", "bundle", "input")   # run by engine auto
MULTI_START = True                       # sharpness also from the cross-correlation start (engine name sharpness@xcorr)
POOR_A = 6.0                             # the chosen engine's halves above this (rms Å): poorly determined, said so


def _geom(r):
    T = len(r.shifts)
    return tilt_matrices(np.zeros(T), np.asarray(r.y_tilt, float), np.asarray(r.z_rot, float)), np.asarray(r.shifts, float)


# --------------------------------------------------------------------------------------------- features
def align_by_features(images, apix_img: float, tilt_deg: np.ndarray, start, s, dev=None, log=None, ims=None,
                      thickness_a: float = 3000.0, rounds: int = FEATURE_ROUNDS, n_features: int = FEATURE_N,
                      features: np.ndarray | None = None):
    """Engine features: from a start alignment (AlignResult), compact features found in its tomogram (every second
    one: the others are left to the referee) measured in every tilt against their own reconstruction from all other
    tilts (tomo_quality.feature_holdout, observe), these positions bundle-adjusted as landmarks (tilt axis, per-tilt
    angles, shifts, each feature's 3D position), and again from the new geometry until the shifts settle.
    features (n, 3) Å in the start's frame: given positions (picks) instead."""
    from . import tomo_align as ta
    from . import tomo_quality as tq
    t0 = time.time()
    dev = dev or gpu.default()
    tilt_deg = np.asarray(tilt_deg, np.float64)
    T = len(tilt_deg)
    ims = ims if ims is not None else tq.prepared(images, apix_img, tq.HOLDOUT_APIX, dev)
    A, sh = _geom(start)
    psi = float(start.psi)
    bounds = tuple((start.info or {}).get("psi_bounds") or (psi - s.psi_range_deg, psi + s.psi_range_deg))
    #        (the landmark route's range when the start has one: never wider than the nominal axis +- psi_range_deg)
    ref = int(np.argmin(np.abs(tilt_deg)))
    X = None if features is None else np.asarray(features, float)
    hist, sol, obs, held = [], None, None, None
    for r in range(rounds):
        fh = tq.feature_holdout(None, apix_img, A, sh, tilt_deg, ims=ims, features=X, thickness_a=thickness_a,
                                n_features=2 * n_features if (X is None and r == 0) else n_features,
                                observe=FEATURE_SEARCH_PX if r == 0 else max(2, FEATURE_SEARCH_PX // 2), device=dev)
        if fh.get("score") is None:
            if r == 0:
                raise ValueError(f"features: {fh.get('why', 'none found')}")
            break
        Xr, o = fh["_X"], fh["_obs"]
        if X is None:                              # every second feature aligns, the others are the referee's
            train = np.arange(0, len(Xr), 2)
            held = Xr[1::2]
            keep = np.isin(o[:, 0].astype(int), train)
            o = o[keep]
            o[:, 0] = np.searchsorted(train, o[:, 0].astype(int))
            Xr = Xr[train]
        o = o[o[:, 4] > FEATURE_MIN_PEAK]
        # features that do not hold together (their image positions scattered about the prediction: a feature in
        # clutter, or one that changed during the series) are left out: per feature the median offset from the
        # prediction against the others'
        u_pred = tq.tilt_positions(A, sh, Xr)
        e = np.linalg.norm(o[:, 2:4] - u_pred[o[:, 1].astype(int), o[:, 0].astype(int)], axis=1)
        fid = o[:, 0].astype(int)
        med = np.array([np.median(e[fid == f]) if (fid == f).any() else np.inf for f in range(len(Xr))])
        ok_f = med <= FEATURE_SCATTER * np.median(med[np.isfinite(med)]) if np.isfinite(med).any() else np.zeros(len(Xr), bool)
        o = o[ok_f[fid]]
        n = np.bincount(o[:, 0].astype(int), minlength=len(Xr))
        good = n >= max(ta.MIN_CONTOUR, 0.25 * T)
        o = o[good[o[:, 0].astype(int)]]
        if len(np.unique(o[:, 0])) < 6:
            if r == 0:
                raise ValueError(f"features: {int(good.sum())} features seen in a quarter of the tilts")
            break
        ids, inv = np.unique(o[:, 0].astype(int), return_inverse=True)
        o[:, 0] = inv
        sol = ta.bundle_adjust(o[:, :4], tilt_deg, psi, len(ids), ref, 1.0 if r else s.psi_range_deg, s.fit_psi,
                               angle_sigma_deg=ta.ANGLE_SIGMA_DEG if len(ids) >= FEATURE_ANGLES_MIN else 0.0,
                               psi_bounds=bounds, guide=sh)
        A_new = sol.matrices(tilt_deg)
        sh_new = ta.fill_missing_tilts(sol.shifts, sh, o, sol.used, tilt_deg)
        _, d = ta.gauge_difference(A_new, sh_new, sh)
        moved = float(np.sqrt((d ** 2).sum(1).mean()))
        hist.append(dict(features=int(len(ids)), observations=int(sol.used.sum()), psi=round(float(sol.psi), 3),
                         resid_median_a=round(float(np.nanmedian(sol.resid[sol.used])), 2), moved_a=round(moved, 2),
                         holdout=fh["score"]))
        if log:
            log(f"[tomo align] features round {r + 1}: {len(ids)} features, {int(sol.used.sum())} observations, "
                f"residual {hist[-1]['resid_median_a']:.2f} Å median, shifts moved {moved:.1f} Å rms, psi {sol.psi:.2f}")
        A, sh, psi, X, obs = A_new, sh_new, float(sol.psi), sol.points, o
        if moved < FEATURE_SETTLE_A:
            break
    if sol is None:
        raise ValueError("features: no adjustment")
    M = len(X)
    rt = np.array([np.mean(sol.resid[sol.used & (obs[:, 1] == t)]) if (sol.used & (obs[:, 1] == t)).any() else np.nan
                   for t in range(T)])
    try:
        hv = ta.halves_check(obs[sol.used], np.arange(M), tilt_deg, psi, M, ref, s.fit_psi,
                             ta.ANGLE_SIGMA_DEG if M >= FEATURE_ANGLES_MIN else 0.0)
    except Exception as e:                            # a measure never fails the alignment
        hv = dict(rms_a=None, why=repr(e)[:200])
    z_rot = psi + (np.zeros(T) if sol.dpsi is None else sol.dpsi)
    y_tilt = tilt_deg + (np.zeros(T) if sol.dtheta is None else sol.dtheta)
    info = dict(seconds=time.time() - t0, landmarks=int(M), history=hist, halves=hv, ref=ref, patch=0, search=0,
                quality=ta.adjustment_quality(obs, sol.used, T), method="features",
                train_u=tq.tilt_positions(A, sh, X), held_features=held)
    return ta.AlignResult(psi, sh, X, obs, sol.resid, sol.used, rt, start.coarse, info, z_rot, y_tilt)


# --------------------------------------------------------------------------------------------- sharpness
SHARP_ROUNDS = 20                        # sharpness: rounds at most (each kept only while the held-out score rises)
SHARP_STEP = 1.0                         # ... share of each tilt's offset applied per round
SHARP_WEDGE_DEG = 8.0                    # ... tilts within this angle of tilt k left out of the reconstruction it is moved
                                         # against (neighbours share a smooth error and hide it)


def align_by_sharpness(images, apix_img: float, tilt_deg: np.ndarray, start, s, dev=None, log=None, ims=None,
                       thickness_a: float = 3000.0, rounds: int = SHARP_ROUNDS, n_features: int = FEATURE_N,
                       features: np.ndarray | None = None):
    """Engine sharpness (autofocus): each tilt's shift moved to where the reconstruction of the others puts compact
    features (the offset of tilt k is the gradient of the features' summed energy in the band with respect to its
    shift: the tilt that makes them sharper), round after round; a round is kept only when the hold-out score (a) of
    other features - not used to move the tilts - rises. No 3D model: shifts only, the start's angles."""
    from . import tomo_align as ta
    from . import tomo_quality as tq
    t0 = time.time()
    dev = dev or gpu.default()
    tilt_deg = np.asarray(tilt_deg, np.float64)
    ims = ims if ims is not None else tq.prepared(images, apix_img, tq.HOLDOUT_APIX, dev)
    A, sh = _geom(start)
    if features is None:
        first = tq.feature_holdout(None, apix_img, A, sh, tilt_deg, ims=ims, thickness_a=thickness_a,
                                   n_features=2 * n_features, device=dev)
        if first.get("score") is None:
            raise ValueError(f"sharpness: {first.get('why', 'no features')}")
        X = first["_X"]
    else:                                                      # given positions (picks) in the start's frame
        X = np.asarray(features, np.float64)[np.random.default_rng(0).permutation(len(features))]
    Xt, Xh = X[0::2], X[1::2]
    wp, ws = start.warp, start.warp_shape
    score = lambda shifts: tq.feature_holdout(None, apix_img, A, shifts, tilt_deg, wp, ws, ims=ims, features=Xh,
                                              thickness_a=thickness_a, device=dev)["score"]
    best = score(sh)
    if best is None:
        raise ValueError(f"sharpness: too few features to score ({len(Xh)} held out)")
    hist = [dict(round=0, held_out=best)]
    for r in range(rounds):
        fh = tq.feature_holdout(None, apix_img, A, sh, tilt_deg, wp, ws, ims=ims, features=Xt, thickness_a=thickness_a,
                                device=dev, wedge_deg=SHARP_WEDGE_DEG)
        if fh.get("score") is None:
            break
        off = np.nan_to_num(np.asarray(fh["per_tilt_offset_a"], float))
        new = sh + SHARP_STEP * off
        d, _ = ta.gauge_difference(A, new, sh)                    # no move of the volume: the features keep their place
        new = new + np.einsum("tij,j->ti", A[:, :2], d)
        sc = score(new)
        hist.append(dict(round=r + 1, held_out=sc, moved_rms_a=round(float(np.sqrt((off ** 2).sum(1).mean())), 2)))
        if log:
            log(f"[tomo align] sharpness round {r + 1}: tilts moved {hist[-1]['moved_rms_a']:.1f} Å rms, held-out "
                f"features {_f(sc, 4)} (before {best:.4f})")
        if sc is None or sc <= best:
            break
        sh, best = new, sc
    # then each tilt's own axis and tilt angle with its shift: from the features' own offsets, robustly (the shift
    # rounds above move a tilt as a whole; an angle moves features by their depth and place)
    T = len(tilt_deg)
    z_rot, y_tilt = np.asarray(start.z_rot, float).copy(), np.asarray(start.y_tilt, float).copy()
    for r in range(rounds if SHARP_ANGLES else 0):
        fh = tq.feature_holdout(None, apix_img, A, sh, tilt_deg, wp, ws, ims=ims, features=Xt, thickness_a=thickness_a,
                                observe=4, device=dev)
        o = fh.get("_obs")
        if o is None or not len(o):
            break
        dz, dy, ds = _tilt_angle_fit(o, Xt, z_rot, y_tilt, sh)
        zr2, yt2 = z_rot + dz, y_tilt + dy
        yt2 -= np.mean(dy)                                     # a common tilt offset is a turn of the volume
        A2 = tilt_matrices(np.zeros(T), yt2, zr2)
        new = sh + ds
        d, _ = ta.gauge_difference(A2, new, sh)
        new = new + np.einsum("tij,j->ti", A2[:, :2], d)
        sc = tq.feature_holdout(None, apix_img, A2, new, tilt_deg, wp, ws, ims=ims, features=Xh, thickness_a=thickness_a,
                                device=dev)["score"]
        hist.append(dict(round=len(hist), held_out=sc, angles=True, dz_rms=round(float(np.sqrt(np.mean(dz ** 2))), 3),
                         dy_rms=round(float(np.sqrt(np.mean(dy ** 2))), 3)))
        if log:
            log(f"[tomo align] sharpness, angles round {r + 1}: axis {hist[-1]['dz_rms']:.3f}°, tilt {hist[-1]['dy_rms']:.3f}° "
                f"rms, held-out features {_f(sc, 4)} (before {best:.4f})")
        if sc is None or sc <= best:
            break
        A, sh, z_rot, y_tilt, best = A2, new, zr2, yt2, sc
    info = {k: v for k, v in start.info.items() if k not in ("halves", "model", "candidates", "two_surfaces", "train_u")}
    # the referee leaves out every feature this engine looked at: those it moved the tilts by and those that decided
    # which rounds to keep (given picks: the caller's other half is the referee's)
    info.update(method="sharpness", seconds=time.time() - t0, history=hist, rounds=len(hist) - 1,
                train_u=tq.tilt_positions(A, sh, X), start_engine=start.info.get("method"))
    return ta.AlignResult(float(np.median(z_rot)), sh, start.points, start.obs, start.resid, start.used,
                          start.resid_tilt, start.coarse, info, z_rot, y_tilt, start.warp, start.warp_shape)


SHARP_ANGLES = True                      # sharpness: also per-tilt axis / tilt angles from the features' own offsets
SHARP_ANGLE_SD = 0.25                    # ... their prior sd (deg)


def _tilt_angle_fit(obs: np.ndarray, X: np.ndarray, z_rot: np.ndarray, y_tilt: np.ndarray, shifts: np.ndarray):
    """Per tilt the change of axis angle, tilt angle (deg) and shift (Å) that best moves the features' predicted
    positions [Rz(z) Ry(y) X]_xy + s onto their observed ones (obs (n, 5): feature, tilt, u_x, u_y, peak), by
    Huber-weighted least squares with a Gaussian prior of SHARP_ANGLE_SD on the angles (in units of the offsets'
    robust scatter)."""
    from .tomo_align import _drot
    T = len(z_rot)
    Rz, Ry = tilt_matrices(np.zeros(T), np.zeros(T), z_rot), tilt_matrices(np.zeros(T), y_tilt, np.zeros(T))
    dZ, dY = _drot("z", z_rot) @ Ry, Rz @ _drot("y", y_tilt)
    A = Rz @ Ry
    dz, dy, ds = np.zeros(T), np.zeros(T), np.zeros((T, 2))
    for k in range(T):
        o = obs[obs[:, 1] == k]
        if len(o) < 8:
            continue
        Xn = X[o[:, 0].astype(int)]
        e = o[:, 2:4] - (Xn @ A[k, :2].T + shifts[k])
        J = np.stack([np.broadcast_to([1.0, 0.0], e.shape), np.broadcast_to([0.0, 1.0], e.shape),
                      Xn @ dZ[k, :2].T, Xn @ dY[k, :2].T], -1)                       # (n, 2, 4)
        w = np.clip(o[:, 4], 0, None)
        for _ in range(6):
            r = np.linalg.norm(e - np.einsum("nai,i->na", J, np.r_[ds[k], dz[k], dy[k]]), axis=1)
            sg = 1.4826 * float(np.median(r)) + 1e-3
            wh = w * np.minimum(1.0, 1.5 * sg / np.maximum(r, 1e-9))
            H = np.einsum("n,nai,naj->ij", wh, J, J)
            g = np.einsum("n,nai,na->i", wh, J, e)
            lam = float(wh.sum()) * (sg / math.radians(SHARP_ANGLE_SD)) ** 2 / max(1.0, float(len(o)))
            H[2, 2] += lam
            H[3, 3] += lam
            x = np.linalg.solve(H + 1e-9 * np.eye(4), g)
            ds[k], dz[k], dy[k] = x[:2], x[2], x[3]
        dz[k], dy[k] = math.degrees(dz[k]), math.degrees(dy[k])
    return dz, dy, ds


# --------------------------------------------------------------------------------------------- bundle with deformation
SMOOTH_SHIFTS = (0.1, 1.0, 10.0)         # grouped: strengths of the smooth-shift prior tried (tomo_grouped.solve smooth)
DEFORM_SPACE = 3                         # deformation: n x n control values over the image
DEFORM_DOSE = 4                          # ... natural cubic spline over the accumulated dose, this many knots (the first
                                         # exposure undeformed)
DEFORM_SIGMAS = ((0.0, 0.0), (0.001, 0.0), (0.003, 0.0), (0.001, 3.0), (0.001, 10.0), (0.0, 10.0))
                                         # (sd of the per-tilt linear terms, sd of the field's control values Å) tried:
                                         # (0, 0) is the rigid model
DEFORM_HOLDOUT = 0.25                    # share of the landmarks held out to choose
DEFORM_GAIN = 0.03                       # a model is taken over the rigid one when it lowers the held-out residual by this
DEFORM_ITERS = 25


def _space_weights(u: np.ndarray, extent: np.ndarray, n: int) -> np.ndarray:
    """Natural-spline weights (P, n * n) of image positions u (P, 2) Å from the centre over a field of half extent
    (x, y) Å (tomo_warp's grid: nodes from edge to edge)."""
    from .tomo_warp import field_weights
    xy = u + extent[None]
    return field_weights(xy, (2 * extent[1], 2 * extent[0]), n)


def _dose_weights(dose: np.ndarray, K: int) -> np.ndarray:
    """(T, K - 1): natural-spline weights over the accumulated dose with the first exposure's node removed (no
    deformation there)."""
    from .tomo_warp import spline_weights
    d = np.asarray(dose, np.float64)
    u = (d - d.min()) / max(np.ptp(d), 1e-9)
    return spline_weights(u, K)[:, 1:]


def _field_normal(B: np.ndarray, w: np.ndarray) -> np.ndarray:
    """B^T W B of the deformation field's weights B (n, G K1) - by torch on the CPU, as tomo_grouped._normal."""
    import torch
    Bt = torch.as_tensor(B)
    return ((Bt * torch.as_tensor(w)[:, None]).T @ Bt).numpy()


def _deform_normal(t: np.ndarray, q: np.ndarray, y: np.ndarray, w: np.ndarray, B: np.ndarray, BB, T: int,
                   use_lin: bool):
    """solve_deform's normal equations J^T W J (Np, Np) and J^T W y (Np,) by their structure, not from the dense
    (2 n, Np) design: an observation's x row holds its tilt's (1, q_x, q_y) at (s_x, D00, D01) and the field's B at
    the x coefficients, its y row the same values at (s_y, D10, D11) and the y coefficients - so J^T W J is a 3 x 3
    block per tilt (twice), BB = B^T W B (twice; _field_normal, the same in every iteration) and the tilts' sums of
    (1, q) x B. Parameters: per tilt (s_x, s_y[, D00, D01, D10, D11]), then the field's x and y coefficients. The dense
    product was most of the bundle engine's time (a 55-tilt, 270-landmark series: 35 - 51 s, 225 products)."""
    import torch
    from .tomo_align import _sum_at
    n, nf = len(t), B.shape[1]
    npt = 6 if use_lin else 2
    Np = T * npt + 2 * nf
    ix = np.arange(T)[:, None] * npt + (np.array([0, 2, 3]) if use_lin else np.array([0]))[None]      # (T, na)
    iy = np.arange(T)[:, None] * npt + (np.array([1, 4, 5]) if use_lin else np.array([1]))[None]
    fx, fy = T * npt + np.arange(nf), T * npt + nf + np.arange(nf)
    av = np.concatenate([np.ones((n, 1)), q], 1) if use_lin else np.ones((n, 1))                    # (n, na)
    wa = w[:, None] * av
    Haa = _sum_at(t, wa[:, :, None] * av[:, None, :], T)                    # (T, na, na)
    H = np.zeros((Np, Np))
    g = np.zeros(Np)
    H[ix[:, :, None], ix[:, None, :]] = Haa
    H[iy[:, :, None], iy[:, None, :]] = Haa
    g[ix] = _sum_at(t, wa * y[:, :1], T)
    g[iy] = _sum_at(t, wa * y[:, 1:], T)
    if nf:
        C = _sum_at(t, wa[:, :, None] * B[:, None, :], T)                   # (T, na, nf)
        H[ix[:, :, None], fx[None, None, :]] = C
        H[fx[None, None, :], ix[:, :, None]] = C
        H[iy[:, :, None], fy[None, None, :]] = C
        H[fy[None, None, :], iy[:, :, None]] = C
        H[np.ix_(fx, fx)] = BB
        H[np.ix_(fy, fy)] = BB
        g[fx], g[fy] = (torch.as_tensor(w[:, None] * B).T @ torch.as_tensor(y)).numpy().T
    return H, g


def solve_deform(A2: np.ndarray, obs: np.ndarray, M: int, T: int, dose: np.ndarray, extent: np.ndarray,
                 sig_lin: float, sig_c: float, w: np.ndarray | None = None, n_space: int = DEFORM_SPACE,
                 n_dose: int = DEFORM_DOSE, iters: int = DEFORM_ITERS, sigma_obs: float = 1.0, P0=None, s0=None):
    """Landmark observations obs (n, 4) = (m, t, u_x, u_y) Å under the rigid projections A2 (T, 2, 3) with per-tilt
    linear image terms D_t (2 x 2: magnification, skew, rotation; Gaussian prior sig_lin, zero mean over the tilts - a
    common scale or turn belongs to the volume and the tilt axis) and a deformation field over the image and the dose,
    d(u, t) = sum_jk phi_j(u) psi_k(dose_t) c_jk (prior sig_c Å; no constant over the image: that is the shift):
        u_mt = (I + D_t) A2_t P_m + s_t + d(u_mt, t)
    Alternating least squares: (s, D, c) for fixed points, then each point for fixed (s, D, c). sig_* 0: that term off.
    Returns P (M, 3), s (T, 2), D (T, 2, 2), c (G, K - 1, 2), residuals (n,)."""
    m, t = obs[:, 0].astype(int), obs[:, 1].astype(int)
    u = obs[:, 2:4]
    n = len(obs)
    w = np.ones(n) if w is None else w
    G = n_space * n_space if sig_c > 0 else 0
    K1 = n_dose - 1 if sig_c > 0 else 0
    Phi = _space_weights(u, extent, n_space) if G else np.zeros((n, 0))
    Psi = _dose_weights(dose, n_dose)[t] if G else np.zeros((n, 0))
    B = (Phi[:, :, None] * Psi[:, None, :]).reshape(n, G * K1)              # (n, G K1) per component
    use_lin = sig_lin > 0
    nl = 4 if use_lin else 0
    npt = 2 + nl                                                            # per tilt: s (2), D (4)
    ng = 2 * G * K1
    Np = T * npt + ng
    P = np.zeros((M, 3)) if P0 is None else P0.copy()
    if P0 is None:                                                           # a rigid start
        P, s_, _ = _rigid_points(A2, obs, w, M, T)
    D = np.zeros((T, 2, 2))
    c = np.zeros((G * K1, 2))
    s = np.zeros((T, 2)) if s0 is None else s0.copy()
    lam_lin = (sigma_obs / sig_lin) ** 2 if use_lin else 0.0
    lam_c = (sigma_obs / sig_c) ** 2 if G else 0.0
    from .tomo_align import _sum_at
    from .tomo_grouped import _solve                                   # torch on the CPU (numpy BLAS oversubscribes)
    BB = _field_normal(B, w) if G else None                            # (the same in every iteration)
    for _ in range(iters):
        q = np.einsum("nij,nj->ni", A2[t], P[m])                            # (n, 2) rigid projections about the shift
        y = u - q
        H, g = _deform_normal(t, q, y, w, B, BB, T, use_lin)
        reg = np.zeros(Np)
        reg[np.arange(T)[:, None] * npt + np.arange(2)[None]] = 1e-6
        if use_lin:
            reg[np.arange(T)[:, None] * npt + 2 + np.arange(4)[None]] = lam_lin
        if G:
            reg[T * npt:] = lam_c
        H[np.diag_indices(Np)] += reg
        if use_lin:                                                          # the linear terms' mean over tilts: 0 (a
            cl = 100.0 * float((w * (q ** 2).sum(1)).sum()) / T ** 2         # common scale is the volume's), held hard
            for a in range(4):
                idx = np.arange(T) * npt + 2 + a
                H[np.ix_(idx, idx)] += cl
        if G:                                                                # the field's mean over the image: 0 (that
            cf = 100.0 * float(w.sum())                                      # is the shift)
            for comp in range(2):
                for k in range(K1):
                    idx = T * npt + comp * G * K1 + np.arange(G) * K1 + k
                    H[np.ix_(idx, idx)] += cf / G ** 2
        x = _solve(H, g)
        sv = x[:T * npt].reshape(T, npt)
        s = sv[:, :2]
        if use_lin:
            D = sv[:, 2:].reshape(T, 2, 2)
        if G:
            c = np.stack([x[T * npt:T * npt + G * K1], x[T * npt + G * K1:]], -1)
        # points for fixed (s, D, c)
        Mt = np.einsum("tab,tbc->tac", np.eye(2)[None] + D, A2)              # (T, 2, 3)
        dd = (B @ c) if G else np.zeros((n, 2))
        yy = u - s[t] - dd
        J = Mt[t]
        Hp = _sum_at(m, np.einsum("n,nai,naj->nij", w, J, J), M)            # (np.add.at's sums, in its order)
        gp = _sum_at(m, np.einsum("n,nai,na->ni", w, J, yy), M)
        P = np.linalg.solve(Hp + 1e-6 * np.eye(3), gp[..., None])[..., 0]
    Mt = np.einsum("tab,tbc->tac", np.eye(2)[None] + D, A2)
    dd = (B @ c) if G else np.zeros((n, 2))
    pred = np.einsum("nij,nj->ni", Mt[t], P[m]) + s[t] + dd
    return P, s, D, c.reshape(G, K1, 2) if G else np.zeros((0, 0, 2)), np.linalg.norm(pred - u, axis=1)


def _rigid_points(A2, obs, w, M, T):
    from .tomo_align import solve_linear
    return solve_linear(A2, obs, w, M, T)


def _heldout_resid(A2, obs, M, T, dose, extent, sig_lin, sig_c, groups, seed=0):
    """The landmarks of DEFORM_HOLDOUT of the groups held out: the model fitted on the rest, each held-out landmark's
    position fitted with the model fixed, its residuals (rms, outliers bounded at 5 sigma)."""
    g = np.unique(groups)
    test_g = np.random.default_rng(seed).permutation(len(g))[:max(1, int(round(DEFORM_HOLDOUT * len(g))))]
    test_m = np.isin(groups, g[test_g])
    te = test_m[obs[:, 0].astype(int)]
    tr = ~te
    o_tr = obs[tr].copy()
    ids, inv = np.unique(o_tr[:, 0], return_inverse=True)
    o_tr[:, 0] = inv
    r0 = _rigid_points(A2, o_tr, np.ones(len(o_tr)), len(ids), T)[2]
    sig = 1.4826 * float(np.median(r0)) + 1e-3
    P, s, D, c, _ = solve_deform(A2, o_tr, len(ids), T, dose, extent, sig_lin, sig_c, sigma_obs=sig)
    ot = obs[te].copy()
    ids2, inv2 = np.unique(ot[:, 0], return_inverse=True)
    ot[:, 0] = inv2
    t = ot[:, 1].astype(int)
    G, K1 = (c.shape[0], c.shape[1]) if c.size else (0, 0)
    dd = (_space_weights(ot[:, 2:4], extent, DEFORM_SPACE)[:, :, None] * _dose_weights(dose, DEFORM_DOSE)[t][:, None, :]
          ).reshape(len(ot), -1) @ c.reshape(G * K1, 2) if G else np.zeros((len(ot), 2))
    Mt = np.einsum("tab,tbc->tac", np.eye(2)[None] + D, A2)
    J = Mt[t]
    yy = ot[:, 2:4] - s[t] - dd
    m2 = ot[:, 0].astype(int)
    Hp = np.zeros((len(ids2), 3, 3))
    gp = np.zeros((len(ids2), 3))
    np.add.at(Hp, m2, np.einsum("nai,naj->nij", J, J))
    np.add.at(gp, m2, np.einsum("nai,na->ni", J, yy))
    Pt = np.linalg.solve(Hp + 1e-6 * np.eye(3), gp[..., None])[..., 0]
    r = np.linalg.norm(np.einsum("nij,nj->ni", J, Pt[m2]) - yy, axis=1)
    return float(np.sqrt(np.mean(np.minimum(r, 5 * sig) ** 2))), sig


def deform_warps(D: np.ndarray, c: np.ndarray, shifts: np.ndarray, dose: np.ndarray, extent: np.ndarray, apix_img: float,
                 shape: tuple):
    """The adjusted linear terms and deformation as each tilt's image warp (tomo_warp field over the tilt images of
    `shape` pixels at apix_img: DEFORM_SPACE x DEFORM_SPACE control values, mean zero; the mean goes into the shift):
    the displacement at image position u is D_t (u - s_t) + d(u, t). Returns warps (T,) and the shifts."""
    from .tomo_warp import node_px
    T = len(shifts)
    n = DEFORM_SPACE
    nodes = (node_px(shape, n) - np.array([shape[1] // 2, shape[0] // 2])) * apix_img       # (G, 2) Å
    G = len(nodes)
    out, sh = [], shifts.copy()
    Psi = _dose_weights(dose, DEFORM_DOSE) if c.size else None
    Phi = _space_weights(nodes, extent, n) if c.size else None
    for t in range(T):
        V = np.einsum("ab,gb->ga", D[t], nodes - shifts[t])
        if c.size:
            V = V + (Phi[:, :, None] * Psi[t][None, None, :]).reshape(G, -1) @ c.reshape(-1, 2)
        mu = V.mean(0)
        sh[t] = shifts[t] + mu
        out.append((n, V - mu))
    return out, sh


def align_by_bundle(start, tilt_deg: np.ndarray, dose: np.ndarray | None, apix_img: float, image_shape: tuple,
                    s, log=None, groups: np.ndarray | None = None):
    """Engine bundle: the start's landmarks (obs) adjusted again with per-tilt linear terms and the dose-smooth
    deformation (solve_deform) at the regularisation of DEFORM_SIGMAS whose held-out landmarks fit best (at least
    DEFORM_GAIN better than rigid, else rigid), the result's warps for the tomograms and extraction."""
    from . import tomo_align as ta
    t0 = time.time()
    tilt_deg = np.asarray(tilt_deg, np.float64)
    T = len(tilt_deg)
    if start.obs is None or not len(start.obs):
        raise ValueError("bundle: the start has no landmarks")
    used = np.asarray(start.used, bool).copy()
    used[used] = ta.in_main_group(start.obs[used], T)     # (tilts sharing no landmark with the rest: as the start)
    obs = start.obs[used, :4].copy()
    ids, inv = np.unique(obs[:, 0].astype(int), return_inverse=True)
    obs[:, 0] = inv
    M = len(ids)
    grp = np.arange(M) if groups is None else np.asarray(groups)[ids]
    A, _ = _geom(start)
    A2 = A[:, :2]
    dose = np.argsort(np.argsort(np.abs(tilt_deg))).astype(float) if dose is None else np.asarray(dose, np.float64)
    extent = np.array([image_shape[1], image_shape[0]]) * apix_img / 2
    scores = {}
    for sl, sc in DEFORM_SIGMAS:
        try:
            scores[(sl, sc)] = _heldout_resid(A2, obs, M, T, dose, extent, sl, sc, grp)[0]
        except np.linalg.LinAlgError:
            continue
    rigid = scores.get((0.0, 0.0))
    best = min(scores, key=scores.get)
    if rigid is not None and scores[best] > (1 - DEFORM_GAIN) * rigid:
        best = (0.0, 0.0)
    sig = 1.4826 * float(np.median(_rigid_points(A2, obs, np.ones(len(obs)), M, T)[2])) + 1e-3
    w = np.ones(len(obs))
    for _ in range(3):                                                       # Huber
        P, sh, D, c, r = solve_deform(A2, obs, M, T, dose, extent, *best, w=w, sigma_obs=sig)
        sg = 1.4826 * float(np.median(r)) + 1e-6
        w = np.minimum(1.0, 1.5 * sg / np.maximum(r, 1e-9))
    has = np.ones(M, bool)
    ref = int(np.argmin(np.abs(tilt_deg)))
    P, sh = ta.regauge(P, sh, np.einsum("tab,tbc->tac", np.eye(2)[None] + D, A2), ref, has)   # the model's projections
    sh = ta.fill_missing_tilts(sh, start.shifts, obs, w > 0, tilt_deg)     # tilts without landmarks: as the start
    warps, sh_w = (None, sh)
    if best != (0.0, 0.0):
        warps, sh_w = deform_warps(D, c, sh, dose, extent, apix_img, image_shape)
    rr = np.full(len(start.obs), np.nan)
    rr[np.flatnonzero(used)] = r
    rt = np.array([np.nanmean(r[obs[:, 1] == k]) if (obs[:, 1] == k).any() else np.nan for k in range(T)])
    mag = 100 * 0.5 * (D[:, 0, 0] + D[:, 1, 1])
    info = {k: v for k, v in start.info.items() if k not in ("halves", "train_u", "model", "candidates")}
    info.update(method="bundle", seconds=time.time() - t0, heldout={f"{a:g}/{b:g}": round(v, 3) for (a, b), v in scores.items()},
                model=dict(lin_sd=best[0], field_sd_a=best[1]), mag_pct_range=[round(float(mag.min()), 3),
                                                                               round(float(mag.max()), 3)])
    if log:
        log(f"[tomo align] bundle: held-out landmarks " + ", ".join(f"{k} {v:.2f} Å" for k, v in info["heldout"].items())
            + f"; chosen linear sd {best[0]:g}, field sd {best[1]:g} Å (magnification {mag.min():+.2f} .. {mag.max():+.2f} %)")
    P_all = np.full((int(start.obs[:, 0].max()) + 1, 3), np.nan)                # by the start's landmark numbers
    P_all[ids] = P
    out = ta.AlignResult(start.psi, sh_w, P_all, start.obs, rr, used, rt, start.coarse, info, start.z_rot, start.y_tilt,
                         warps, tuple(image_shape) if warps is not None else None)
    return out


# --------------------------------------------------------------------------------------------- grouped (IMOD's ingredients)
def align_by_grouped(images, apix_img: float, tilt_deg: np.ndarray, start, s, image_shape: tuple, dev=None, log=None,
                     ims=None, thickness_a: float = 3000.0, sizes=None, local: bool = True, dose=None, picks_u=None):
    """Engine grouped: the start's landmarks adjusted again by the robust bundle with grouped, interpolated rotation,
    tilt-angle, magnification, stretch and skew (tomo_grouped.solve), for each group size of GROUP_SIZES and the
    Tukey-weighted rigid model; then local alignments in areas (tomo_grouped.local_warps). Which of them is kept: the
    feature hold-out (a) on every second compact feature of the start's tomogram (the referee later scores the others).
    The two-surface analysis of the kept landmarks goes into info."""
    from . import tomo_align as ta
    from . import tomo_grouped as tg
    from . import tomo_quality as tq
    t0 = time.time()
    dev = dev or gpu.default()
    tilt_deg = np.asarray(tilt_deg, np.float64)
    T = len(tilt_deg)
    if start.obs is None or not len(start.obs):
        raise ValueError("grouped: the start has no landmarks")
    ims = ims if ims is not None else tq.prepared(images, apix_img, tq.HOLDOUT_APIX, dev)
    used = np.asarray(start.used, bool).copy()
    used[used] = ta.in_main_group(start.obs[used], T)     # (tilts sharing no landmark with the rest: as the start)
    obs = start.obs[used, :4].copy()
    ids, inv = np.unique(obs[:, 0].astype(int), return_inverse=True)
    obs[:, 0] = inv
    M = len(ids)
    ref = int(np.argmin(np.abs(tilt_deg)))
    A0, sh0 = _geom(start)
    f0 = tq.feature_holdout(None, apix_img, A0, sh0, tilt_deg, ims=ims, thickness_a=thickness_a,
                            n_features=2 * FEATURE_N, device=dev)
    if f0.get("score") is None:
        raise ValueError(f"grouped: {f0.get('why', 'no features')}")
    Xs = f0["_X"][0::2]
    us = tq.tilt_positions(A0, sh0, Xs)                              # the scoring features' image positions in the start
    if picks_u is not None:                                          # particles: the engine's half of them choose
        us = picks_u

    def score(A, sh, warps, shape):
        X = tq.triangulate(A, sh, us)
        return tq.feature_holdout(None, apix_img, A, sh, tilt_deg, warps, shape, ims=ims, features=X,
                                  thickness_a=thickness_a, device=dev)["score"]
    cands = {"start": (score(A0, sh0, start.warp, start.warp_shape), None)}
    psi = float(start.psi)
    order = np.argsort(np.abs(tilt_deg) if dose is None else np.asarray(dose, np.float64), kind="stable")
    runs = [(size, fams, 0.0) for size in (tg.GROUP_SIZES if sizes is None else sizes)
            for fams in (("rot", "tilt", "mag", "stretch", "skew"),) + (((),) if size == 0 else ())]
    runs += [(8, ("rot", "tilt", "mag", "stretch", "skew"), k) for k in SMOOTH_SHIFTS]
    # the smooth prior's anchor: the cross-correlation chain moved into the landmarks' gauge (a 3D move of the volume)
    d_, _ = ta.gauge_difference(A0, np.asarray(start.coarse, float), sh0)
    anchor = np.asarray(start.coarse, float) + np.einsum("tij,j->ti", A0[:, :2], d_)
    for size, fams, sm in runs:
        key = (f"size{size}" if fams else "robust_rigid") + (f"_smooth{sm:g}" if sm else "")
        try:
            sol = tg.solve(obs, tilt_deg, psi, M, ref, size, families=fams, smooth=sm, dose_order=order,
                           anchor=anchor)
        except np.linalg.LinAlgError:
            continue
        z_rot, y_tilt = psi + sol["dpsi"], tilt_deg + sol["dtheta"]
        A = tilt_matrices(np.zeros(T), y_tilt, z_rot)
        lin = np.abs(sol["L"]).max() > 1e-6
        sol["shifts"] = ta.fill_missing_tilts(sol["shifts"], start.shifts, obs, sol["weights"] > 0, tilt_deg)
        warps, sh = tg.lin_warps(sol["L"], sol["shifts"], apix_img, image_shape) if lin else (None, sol["shifts"])
        cands[key] = (score(A, sh, warps, image_shape if lin else None), dict(sol=sol, z_rot=z_rot, y_tilt=y_tilt,
                                                                                shifts=sh, warps=warps, A=A))
        if log:
            mag = 100 * 0.5 * (sol["L"][:, 0, 0] + sol["L"][:, 1, 1])
            log(f"[tomo align] grouped {key}: {sol['groups']} groups, residual {np.median(sol['resid'][sol['weights'] > 0]):.2f} Å "
                f"median, {int((~sol['keep']).sum())} landmarks dropped, magnification {mag.min():+.3f} .. {mag.max():+.3f} %, "
                f"hold-out {_f(cands[key][0], 4)}")
    if len(cands) < 2:
        raise ValueError("grouped: no model could be solved")
    best = max((k for k in cands if k != "start"), key=lambda k: cands[k][0] if cands[k][0] is not None else -1)
    c = cands[best][1]
    if local:                                                       # local alignments on the best global model
        try:
            lw, lsh, n_used = tg.local_warps(obs, c["sol"], tilt_deg, psi, apix_img, image_shape,
                                             size=max(4, c["sol"]["size"] or 8))
            if n_used >= 4:
                sc = score(c["A"], lsh, lw, image_shape)
                cands["local"] = (sc, None)
                if log:
                    log(f"[tomo align] grouped local alignments ({n_used} areas): hold-out {_f(sc, 4)} (global "
                        f"{_f(cands[best][0], 4)})")
                if sc is not None and sc > (cands[best][0] if cands[best][0] is not None else -1.0):
                    c = dict(c, warps=lw, shifts=lsh)
                    best = best + "+local"
        except np.linalg.LinAlgError:
            pass
    sol = c["sol"]
    surf = tg.two_surfaces(sol["points"], sol["keep"])
    P_all = np.full((int(start.obs[:, 0].max()) + 1, 3), np.nan)
    P_all[ids] = sol["points"]
    rr = np.full(len(start.obs), np.nan)
    rr[np.flatnonzero(used)] = sol["resid"]
    w_used = np.zeros(len(start.obs), bool)
    w_used[np.flatnonzero(used)] = sol["weights"] > 0
    rt = np.array([np.nanmean(sol["resid"][(obs[:, 1] == k) & (sol["weights"] > 0)]) if ((obs[:, 1] == k) & (sol["weights"] > 0)).any()
                   else np.nan for k in range(T)])
    info = dict(start.info)
    info.update(method="grouped", seconds=time.time() - t0, model=best,
                candidates={k: (None if v[0] is None else round(float(v[0]), 4)) for k, v in cands.items()},
                two_surfaces=surf, train_u=us)
    try:
        grp = start.info.get("piece_track")
        grp = np.arange(len(P_all)) if grp is None or len(grp) < len(P_all) else np.asarray(grp)
        info["halves"] = ta.halves_check(start.obs[used], grp, tilt_deg, psi, len(P_all), ref, s.fit_psi,
                                         ta.ANGLE_SIGMA_DEG)
    except Exception as e:                                          # a measure never fails the alignment
        info["halves"] = dict(rms_a=None, why=repr(e)[:200])
    if log:
        log(f"[tomo align] grouped: kept {best}; specimen tilt {surf.get('tilt_about_y_deg')} / {surf.get('tilt_about_x_deg')} deg, "
            f"thickness {surf.get('thickness_a')} Å (landmarks' 10-90 % heights)")
    ws = c["warps"]
    return ta.AlignResult(float(np.median(c["z_rot"])), c["shifts"], P_all, start.obs, rr, w_used, rt, start.coarse, info,
                          c["z_rot"], c["y_tilt"], ws, tuple(image_shape) if ws is not None else None)


# --------------------------------------------------------------------------------------------- reprojection rounds
def align_by_reprojection(images, apix_img: float, tilt_deg: np.ndarray, start, s, dev=None, log=None, ims=None,
                          thickness_a: float = 3000.0, max_rounds: int = 4):
    """Engine reproject: the start, then rounds of patch-wise matching against whole-slab reprojections
    (tomo_align.refine_by_reprojection, one round at a time); the round count (1 .. max_rounds) whose feature hold-out
    (a) is best is kept."""
    from . import tomo_align as ta
    from . import tomo_quality as tq
    t0 = time.time()
    dev = dev or gpu.default()
    ra = max(s.apix, ta.REPROJ_APIX)
    low = [ta.prepare(im() if callable(im) else im, apix_img, ra, dev) for im in images]
    ims = ims if ims is not None else tq.prepared(images, apix_img, tq.HOLDOUT_APIX, dev)
    A, sh = _geom(start)
    best, scores = None, []
    for k in range(max_rounds):
        sh, _ = ta.refine_by_reprojection(low, ra, A, sh, tilt_deg, s.thickness_a, 1, None)
        fh = tq.feature_holdout(None, apix_img, A, sh, tilt_deg, ims=ims, thickness_a=thickness_a, device=dev)
        scores.append(fh["score"])
        sc = -1.0 if fh["score"] is None else fh["score"]
        if best is None or sc > best[0]:
            best = (sc, k + 1, sh.copy())
    del low
    if log:
        log(f"[tomo align] reprojection rounds: feature hold-out " + ", ".join(f"{x:.3f}" for x in scores if x is not None)
            + f"; {best[1]} kept")
    info = dict(start.info)
    info.update(method="reproject", rounds=best[1], round_scores=scores, seconds=time.time() - t0)
    info.pop("halves", None)
    return ta.AlignResult(start.psi, best[2], start.points, start.obs, start.resid, start.used, start.resid_tilt,
                          start.coarse, info, start.z_rot, start.y_tilt)


# --------------------------------------------------------------------------------------------- progressive
PROG_XCF_PX = 2048                       # progressive: the matching pixel makes the larger image side at most this many
                                         # pixels (AreTomo2's XcfSize), and is at least PROG_MATCH_A Å (the
PROG_MATCH_A = 5.4                       # EMPIAR-11983 tests: bin-4 stacks, 5.47 Å) and never finer than the images
PROG_COARSE_A = 16.0                     # ... first whole-series leave-one-out passes at this pixel (Å)
PROG_REF_RANGE_DEG = 20.5                # ... a tilt's reference: aligned tilts within this angle of it,
PROG_REF_STRETCH = 1.2                   # ... whose cosine ratio to it is at most this,
PROG_REF_MAX = 10                        # ... at most this many, nearest in angle first
PROG_BFACTOR = 500.0                     # ... Gaussian weight exp(-2 B r^2 / (nx^2 + ny^2)) on the correlation (r in px)
PROG_ITERS, PROG_TOL_PX = 10, 0.5        # ... passes at most; stop when the largest move is under this (px)
PROG_THICK_LEVEL = 0.5                   # ... specimen thickness (specimen_thickness_a 0): planes whose variance
PROG_THICK_PAD_A = 300.0                 # stands above this share of the profile's range, + this (EMPIAR-11983, 12
                                         # series: 990-2810 Å vs the particles' depth range + 300 Å, 1170-2000 Å; at
                                         # 0.25 without pad 930-3120 Å, which cost 0.0 - 0.035 of the held-out score)
# Opt-in parts (TomoAlignSettings), from a source-level comparison with AreTomo2 1.1.3 (BSD-3, (c) 2023 Chan Zuckerberg
# Institute for Advanced Biological Imaging; reimplemented, no code taken):
# prog_control "aretomo": AreTomo2's pass control and search window (CProcessThread::mProjAlign, GProjXcf::SearchPeak) -
#   the first pass kept whatever it moved, later passes stop (kept) once the largest move is under PROG_AT_STOP_PX, a
#   pass whose largest move grew is undone and ends the matching; the peak searched over the whole correlation map
#   less 1/20 of each side. The 200 Å window clipped the first pass's re-centring of the specimen in its slab (moves
#   in proportion to sin(tilt), up to ~70 px at 5.47 Å): a tilt whose peak lay on the border stayed, and the tilts
#   after it jumped by ~200 Å (EMPIAR-11983 TS_049 / 050 / 060 / 067).
# prog_reslab: the slab's thickness (unless given) and centre measured again after the first pass, from a 16 Å
#   tomogram at those shifts (the start's tomogram misplaced it by 300 - 580 Å on noisy halves of a series).
# Measured (EMPIAR-11983 neutral split, 47 lamellae, folds by IMOD tiltxcorr stripes, scored on the other fold):
#   prog_control aretomo better than settle on 31 / 34 of 47 series (mean / noise fill, p 0.002 / 8e-5); with
#   prog_reslab level with AreTomo2, not better (28 / 22 of 48, p 0.49 / 0.92). The slab laid along the lamella's tilt
#   (tilt-angle offset) was tried and lowered the noise-fill score (16 of 48, p 0.02): not included.
PROG_MEM_SHARE = 0.6                     # progressive: the slab volumes plan for this share of engine.gpu_free; a volume
                                         # that does not fit is built and reprojected a few planes at a time (the same
                                         # result: back-projection and reprojection are sums over the planes). Peak,
                                         # all planes at once -> under an 11 GB limit (same GPU): EMPIAR-10988 TS_027
                                         # (3838 x 3708) 22.8 -> 4.6 GB, shifts within 0.001 A; 4092 x 5760 at 2.7 A
                                         # 15.5 -> 4.9 GB (before: out of memory on 11 GB cards, the candidate dropped)
PROG_TEMP_PLANES = 192                   # ... planes' worth of the z-step grids of backproject_one / reproject
PROG_AT_STOP_PX = 2.0                    # aretomo: stop under this largest move (px of the matching images; AreTomo2's 2
                                         # px of its stack, the same pixel on the EMPIAR-11983 tests)
PROG_WHOLE_FRAC = 0.45                   # aretomo: the search window, this share of each image side either way
PROG_PEAK_2D = True                      # the matches' sub-pixel peak: the 2D quadratic over the 3 x 3 (peak2d_quad),
                                         # not a parabola per axis through the integer maximum (_peak2d). The peak is
                                         # broad (sigma ~6 / ~10 px) with axes off the pixel axes, so the per-axis fit
                                         # was biased by up to ~0.15 px and jumped 0.1 - 0.3 px when the integer
                                         # maximum changed row or column; the jump ran down the branch (EMPIAR-13735
                                         # J-024: start shifts moved 0.01 px -> final shifts 1.10 A max, the last pass
                                         # still moving 0.67 px; 2D: 0.0045 A, 0.10 px)


def run_passes(run_pass, shifts: np.ndarray, control: str = "settle", iters: int = PROG_ITERS,
               tol_px: float = PROG_TOL_PX, log=None, where: str = "") -> tuple[np.ndarray, list]:
    """At most iters passes of run_pass(shifts) -> (new shifts, largest move px). control settle: every pass kept,
    stop when the largest move is under tol_px; aretomo: AreTomo2's - the first pass kept, later ones stop (kept) under
    PROG_AT_STOP_PX, and a pass whose largest move exceeds the last kept pass's is undone and ends it. Returns the
    shifts and every pass's largest move (px, the undone one included)."""
    if control not in ("settle", "aretomo"):
        raise ValueError(f"prog_control: settle or aretomo, not {control!r}")
    shifts = np.asarray(shifts, np.float64).copy()
    moves, last = [], None
    for it in range(iters):
        new, worst = run_pass(shifts.copy())
        worst = float(worst)
        moves.append(round(worst, 2))
        if log:
            log(f"[tomo align] progressive pass {it + 1}{where}: largest move {worst:.2f} px")
        if control == "settle":
            shifts = new
            if worst < tol_px:
                break
        elif it == 0 or worst <= last or worst < PROG_AT_STOP_PX:
            shifts, last = new, worst
            if it > 0 and worst < PROG_AT_STOP_PX:
                break
        else:
            if log:
                log(f"[tomo align] progressive: pass {it + 1} moved more than the last kept one ({worst:.2f} > "
                    f"{last:.2f} px): undone")
            break
    return shifts, moves


def planes_per_chunk(dev, plane_shape: tuple, nz: int) -> int:
    """Planes of an (nz, h, w) slab volume built at once: all of them where two such volumes (the sum and one tilt's
    back-projection) and the z-steps' grids fit in PROG_MEM_SHARE of engine.gpu_free; else as many as fit (at least
    8). The CPU: all."""
    if not gpu.is_gpu(dev):
        return int(nz)
    from .engine import gpu_free
    plane = 4 * int(plane_shape[0]) * int(plane_shape[1])
    n = int((PROG_MEM_SHARE * gpu_free(dev) - PROG_TEMP_PLANES * plane) // (2 * plane))
    return int(max(8, min(int(nz), n)))


def z_chunks(nz: int, n: int):
    """(first plane, planes, centre offset in planes) of consecutive pieces of n planes of an nz-plane volume whose
    planes sit at (i - nz // 2) x apix: a piece's own plane j (centre j // 2) is the volume's plane first + j."""
    for start in range(0, int(nz), int(n)):
        k = min(int(n), int(nz) - start)
        yield start, k, start + k // 2 - int(nz) // 2


def backprojected(fil, apix: float, A, shifts, idx, shape: tuple, zc_a: float = 0.0):
    """Sum of backproject_one of the images fil[k], k in idx, into an (n, h, w) volume whose middle plane lies zc_a Å
    above z = 0: a move of the specimen by -zc_a along z, i.e. each shift + A[:2, 2] zc_a."""
    from . import tomo_align as ta
    vol = None
    for k in idx:
        b = ta.backproject_one(fil[k], apix, A[k], np.asarray(shifts[k], np.float64) + A[k][:2, 2] * zc_a, shape)
        vol = b if vol is None else vol.add_(b)
        del b
    return vol


def _plane_variance(fil, apix: float, A, shifts, nz: int):
    """Per-plane variance (nz,) of the back-projection of every image of fil (already filtered) into nz planes about
    z = 0, built planes_per_chunk planes at a time."""
    import torch
    from . import slabproj
    h, w = fil[0].shape
    if slabproj.enabled(fil[0], "var"):                     # the fused kernels (the same sums, a block of planes at a time)
        v = slabproj.plane_variance(torch.stack(list(fil)), range(len(fil)), A, shifts, apix, nz)
        if v is not None:
            return v
    out = []
    for start, k, zc in z_chunks(nz, planes_per_chunk(fil[0].device, (h, w), nz)):
        vol = backprojected(fil, apix, A, shifts, range(len(fil)), (k, h, w), zc * apix)
        out.append(vol.reshape(k, -1).var(1))
        del vol
    return torch.cat(out)


def _slab_from_profile(v, apix: float, level: float = PROG_THICK_LEVEL) -> tuple[float, float]:
    """(centre Å from the middle plane, thickness Å) of a per-plane signal profile v (nz,): the planes where it,
    smoothed over 100 Å, stands above `level` of its range (above its 10th percentile)."""
    import torch
    n = max(1, int(round(100.0 / apix)))
    v = torch.nn.functional.avg_pool1d(v[None, None], 2 * n + 1, stride=1, padding=n, count_include_pad=False)[0, 0]
    lo, hi = float(v.quantile(0.1)), float(v.max())
    keep = (v > lo + level * (hi - lo)).float()
    z = (torch.arange(len(v), device=v.device, dtype=torch.float32) - len(v) // 2) * apix
    th = float(keep.sum()) * apix
    zc = float((keep * z).sum() / keep.sum().clamp_min(1.0))
    return zc, max(th, 4 * apix)


def specimen_slab(vol, apix: float, level: float = PROG_THICK_LEVEL, pad_a: float = 0.0) -> tuple[float, float]:
    """(centre, thickness + pad_a) Å of the specimen in a tomogram (nz, ny, nx): where the planes' variance, smoothed
    over 100 Å, stands above `level` of its range (the smoothing widens a sharp slab by up to ~100 Å)."""
    zc, th = _slab_from_profile(vol.reshape(vol.shape[0], -1).var(1), apix, level)
    return zc, th + pad_a


def _slab_centre(ims, apix: float, A, shifts, thick_a: float) -> float:
    """Depth (Å) of the specimen's centre: the weighted mean of tomo_align.slab_of's plane weights in a tomogram of
    max(3000 Å, 2 x the thickness) at the matching pixel."""
    import torch
    from . import tomo_align as ta
    from .tomo_reconstruct import TiltFilter, filter_tilt
    nz = max(8, int(round(max(3000.0, 2 * thick_a) / apix / 2)) * 2)
    f = TiltFilter(thickness_a=thick_a)
    fil = [filter_tilt(ims[t], apix, apix, math.degrees(math.atan2(A[t][1, 0], A[t][0, 0])), f)[0]
           for t in range(len(ims))]
    wz = ta.slab_of_variance(_plane_variance(fil, apix, A, shifts, nz), apix)
    del fil
    return (float((wz * torch.arange(nz, device=wz.device)).sum() / wz.sum()) - nz // 2) * apix


def _match_whitened(ref, img, edge, bfac: float, lim):
    """Shift (dx, dy) px of img against ref: cross spectrum over sqrt(|F_ref| |F_img|), Gaussian-weighted, the peak
    searched within lim px (an int, or (ly, lx) per axis); None when it lies on the search border."""
    import torch
    from . import tomo_align as ta
    h, w = img.shape
    ly, lx = (lim, lim) if np.isscalar(lim) else (int(lim[0]), int(lim[1]))
    ly, lx = min(ly, (h - 1) // 2), min(lx, (w - 1) // 2)
    nrm = lambda x: (x - x.mean()) / x.std().clamp_min(1e-12) * edge
    f1, f2 = torch.fft.rfft2(nrm(ref)), torch.fft.rfft2(nrm(img))
    ky = torch.fft.fftfreq(h, device=img.device)[:, None] * h
    kx = torch.fft.rfftfreq(w, device=img.device)[None, :] * w
    g = torch.exp(-2.0 * bfac * (kx ** 2 + ky ** 2) / float(w * w + h * h))
    c = torch.fft.fftshift(torch.fft.irfft2(f1.conj() * f2 / (torch.sqrt(f1.abs() * f2.abs()) + 1e-4) * g, s=(h, w)))
    part = c[h // 2 - ly:h // 2 + ly + 1, w // 2 - lx:w // 2 + lx + 1]
    dy, dx, _ = (ta.peak2d_quad if PROG_PEAK_2D else ta._peak2d)(part[None])
    d = np.array([float(dx[0]), float(dy[0])])
    return None if abs(d[0]) >= lx - 0.5 or abs(d[1]) >= ly - 0.5 else d


def search_window(shape: tuple, apix: float, control: str = "settle", max_step_a: float = 200.0):
    """The peak search's half-size (ly, lx) px: max_step_a (settle) or PROG_WHOLE_FRAC of each side (aretomo)."""
    if control == "aretomo":
        return max(2, int(PROG_WHOLE_FRAC * shape[0])), max(2, int(PROG_WHOLE_FRAC * shape[1]))
    m = max(2, int(max_step_a / apix))
    return m, m


def progressive_match(ims, apix: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray, thick_a: float,
                      iters: int = PROG_ITERS, tol_px: float = PROG_TOL_PX, max_step_a: float = 200.0, log=None,
                      control: str = "settle"):
    """Shifts of every tilt by passes outwards from the tilt nearest 0 deg (alternating sides), each tilt against the
    reprojection of the tilts already placed in this pass within PROG_REF_RANGE_DEG / PROG_REF_STRETCH of it (at most
    PROG_REF_MAX), back-projected into a slab of thick_a about z = 0 (the frame of A). ims at apix, ordered by tilt
    angle. Passes and window by `control` (run_passes, search_window). Returns the shifts and each pass's largest move
    (px)."""
    import torch
    from . import slabproj
    from . import tomo_align as ta
    from .tomo_reconstruct import TiltFilter, filter_tilt
    dev = ims[0].device
    T = len(ims)
    h, w = ims[0].shape
    tilt = np.asarray(tilt_deg, np.float64)
    if np.any(np.diff(tilt) < 0):
        raise ValueError("progressive_match: tilts must be ordered by angle")
    z_rot = [math.degrees(math.atan2(A[t][1, 0], A[t][0, 0])) for t in range(T)]
    f = TiltFilter(thickness_a=thick_a)
    fil = torch.stack([filter_tilt(ims[t], apix, apix, z_rot[t], f)[0] for t in range(T)])
    shape = (max(8, int(round(thick_a / apix / 2)) * 2), h, w)
    edge = ta.soft_window(h, w, 0.08, dev)
    lim = search_window((h, w), apix, control, max_step_a)
    chunks = list(z_chunks(shape[0], planes_per_chunk(dev, (h, w), shape[0])))
    k0 = int(np.argmin(np.abs(tilt)))
    order = [k0] + [t for i in range(1, T) for t in (k0 + i, k0 - i) if 0 <= t < T]
    cosr = lambda a, b: math.cos(math.radians(tilt[a])) / max(math.cos(math.radians(tilt[b])), 1e-6)

    def one_pass(sh):
        placed = [k0]
        worst = 0.0
        for t in order[1:]:
            near = [k for k in placed if abs(tilt[k] - tilt[t]) <= PROG_REF_RANGE_DEG and cosr(k, t) <= PROG_REF_STRETCH]
            if not near:
                near = [min(placed, key=lambda k: abs(tilt[k] - tilt[t]))]
            near = sorted(near, key=lambda k: abs(tilt[k] - tilt[t]))[:PROG_REF_MAX]
            r = slabproj.reference(fil, near, A, sh, apix, shape[0], t)    # fused kernels: None without them
            if r is None:
                r = torch.zeros((h, w), device=dev)
                for _, n, zc in chunks:              # the reference slab a few planes at a time where it does not fit
                    vol = backprojected(fil, apix, A, sh, near, (n, h, w), zc * apix)
                    r += ta.reproject(vol, apix, A[t], sh[t] + A[t][:2, 2] * (zc * apix), (h, w))
                    del vol
            d = _match_whitened(r, ims[t], edge, PROG_BFACTOR, lim)
            if d is not None:
                sh[t] += d * apix
                worst = max(worst, float(np.hypot(*d)))
            placed.append(t)
        return sh, worst

    return run_passes(one_pass, shifts, control, iters, tol_px, log, f" at {apix:.2f} Å")


def _slab_profile(lo, apix: float, A, shifts, psi: float, nz: int):
    """Per-plane variance (nz,) of the weighted back-projection of the images lo (apix) at A / shifts: the tomogram
    the slab is read from (specimen_slab), built a few planes at a time where it does not fit."""
    from .tomo_reconstruct import TiltFilter, filter_tilt
    f = TiltFilter(thickness_a=nz * apix)
    fil = [filter_tilt(x, apix, apix, psi, f)[0] for x in lo]
    return _plane_variance(fil, apix, A, shifts, nz)


def align_by_progressive(images, apix_img: float, tilt_deg: np.ndarray, psi0: float, s, dev=None, log=None, base=None):
    """Engine progressive (see the module's docstring). base: the gold / contours result - its tilt axis when it
    fitted one, and with gold its shifts as the start (else the coarse stretch correlation's). Opt-in settings
    prog_control, prog_reslab: see PROG_AT_STOP_PX."""
    from . import tomo_align as ta
    t0 = time.time()
    dev = dev or gpu.default()
    control = str(getattr(s, "prog_control", "settle") or "settle")
    reslab = bool(getattr(s, "prog_reslab", False))
    given = float(getattr(s, "specimen_thickness_a", 0.0) or 0.0)
    tilt0 = np.asarray(tilt_deg, np.float64)
    T = len(tilt0)
    srt = np.argsort(tilt0, kind="stable")           # worked in tilt-angle order, returned in the input's order
    inv = np.empty(T, int)
    inv[srt] = np.arange(T)
    tilt = tilt0[srt]
    raw = [images[k]() if callable(images[k]) else images[k] for k in srt]
    psi, psi_from = float(psi0), "nominal"
    if base is not None and s.fit_psi and abs(float(base.psi) - psi0) > 1e-3:
        psi, psi_from = float(base.psi), base.info.get("method", "landmarks")
    elif base is not None and base.info.get("psi_from") == "common line" and abs(float(base.psi) - psi0) <= 1e-3:
        psi_from = "common line"
    A = tilt_matrices(np.zeros(T), tilt, np.full(T, psi))
    gold = base is not None and base.info.get("method") == "fiducials"
    ca = max(ta.COARSE_APIX, apix_img)
    cinfo = {}
    if gold:
        start = np.asarray(base.shifts, np.float64)[srt].copy()
    else:                                            # unmasked images (masks of dark areas: 0.036 -> 0.044 on one
        fm = [ta.prepare(x, apix_img, ca, dev) for x in raw]     # EMPIAR-11983 series)
        start = ta.coarse_shifts([ta.bandpass(x, ca, 500.0, ta.COARSE_LP) for x in fm], tilt, psi, ca, info=cinfo)
        del fm
    pc = max(PROG_COARSE_A, apix_img)
    lo = [ta.prepare(x, apix_img, pc, dev) for x in raw]
    sh, _ = ta.projection_match(lo, pc, A, start, tilt, max(3000.0, 1.5 * float(s.thickness_a)), 2, max_step_a=4 * pc)
    # the specimen's slab: its centre moved to z = 0 (a gauge), its thickness the matching's VolZ
    nz = int(max(4000.0, 1.5 * float(s.thickness_a)) / pc / 2) * 2
    _, thick = _slab_from_profile(_slab_profile(lo, pc, A, sh, psi, nz), pc)
    thick += PROG_THICK_PAD_A
    thick_from = "estimated"
    if given > 0:
        thick, thick_from = given, "given"
    h, w = raw[0].shape
    pf = max(apix_img, PROG_MATCH_A, max(h, w) * apix_img / PROG_XCF_PX)
    fi = [ta.prepare(x, apix_img, pf, dev) for x in raw]
    zc = _slab_centre(fi, pf, A, sh, thick)          # the specimen moved to z = 0 (a gauge)
    sh = sh + A[:, :2, 2] * zc
    slabs = [dict(thickness_a=round(thick, 1), centre_a=round(zc, 1))]
    if reslab:
        sh, passes = progressive_match(fi, pf, A, sh, tilt, thick, iters=1, log=log, control=control)
        z2, th = _slab_from_profile(_slab_profile(lo, pc, A, sh, psi, nz), pc)
        thick = given if given > 0 else th + PROG_THICK_PAD_A
        sh = sh + A[:, :2, 2] * z2
        zc += z2
        slabs.append(dict(thickness_a=round(thick, 1), centre_a=round(z2, 1)))
        sh, more = progressive_match(fi, pf, A, sh, tilt, thick, log=log, control=control)
        passes = passes + more
    else:
        sh, passes = progressive_match(fi, pf, A, sh, tilt, thick, log=log, control=control)
    del fi, raw, lo
    if log:
        log(f"[tomo align] progressive: tilt axis {psi:.2f} deg ({psi_from}), specimen {thick:.0f} Å thick ({thick_from}; "
            f"centre {zc:+.0f} Å), matched at {pf:.2f} Å ({control}{', slab again after pass 1' if reslab else ''}), {len(passes)} "
            f"passes, {time.time() - t0:.1f} s")
    cs = cinfo.get("shifts")
    info = dict(method="progressive", landmarks=0, seconds=time.time() - t0, psi_from=psi_from, thickness_a=thick,
                thickness_from=thick_from,
                slab_centre_a=zc, apix=pf, passes=passes, start="gold" if gold else "coarse",
                control=control, reslab=reslab, slabs=slabs,
                coarse_unlinked=[int(srt[k]) for k in cinfo.get("unlinked", [])],
                coarse_shifts=None if cs is None else np.asarray(cs)[inv],
                quality=dict(tilts_missing=0, tilts_thin=0, landmarks_per_tilt=0.0, obs_per_unknown=0.0))
    return ta.AlignResult(psi, sh[inv], np.zeros((0, 3)), np.zeros((0, 5)), np.zeros(T), np.ones(T, bool), np.zeros(T),
                          start[inv], info, np.full(T, psi), tilt0.copy())


# --------------------------------------------------------------------------------------------- the referee and the choice
def referee(images, apix_img: float, tilt_deg: np.ndarray, results: dict, dev=None, ims=None, thickness_a: float = 3000.0,
            exclude_u: np.ndarray | None = None, log=None, picks_u: np.ndarray | None = None) -> dict:
    """Every engine's alignment scored by (a) (features found in its own tomogram, those within half a box of the
    features an engine aligned by - exclude_u (T, n, 2) Å, their image positions under that engine - left out; or,
    with picks_u (T, n, 2) Å - particles' image positions -, those particles, placed in each alignment's frame by
    triangulation) and (c); (b) from its info. Returns {engine: brief scores}."""
    from . import tomo_quality as tq
    dev = dev or gpu.default()
    ims = ims if ims is not None else tq.prepared(images, apix_img, tq.HOLDOUT_APIX, dev)
    table = {}
    for name, r in results.items():
        A, sh = _geom(r)
        ex = tq.triangulate(A, sh, exclude_u) if exclude_u is not None and picks_u is None else None
        fx = tq.triangulate(A, sh, picks_u) if picks_u is not None else None
        fh = tq.feature_holdout(None, apix_img, A, sh, tilt_deg, r.warp, r.warp_shape, ims=ims, thickness_a=thickness_a,
                                exclude=ex, device=dev, features=fx)
        z0 = float(np.median(fh["_X"][:, 2])) if "_X" in fh else 0.0
        ax = tq.axial_consistency(None, apix_img, A, sh, tilt_deg, r.warp, r.warp_shape, ims=ims, device=dev, z0_a=z0)
        hv = (r.info.get("halves") or {}).get("rms_a")
        table[name] = dict(holdout=fh.get("score"), holdout_se=fh.get("score_se"), holdout_bands=fh.get("band_cc"),
                           holdout_high_tilt=fh.get("high_tilt"),
                           holdout_offset_rms_a=fh.get("offset_rms_a"), axial=ax.get("score"),
                           axial_offset_rms_a=ax.get("offset_rms_a"), halves_rms_a=hv,
                           seconds=round(float(r.info.get("seconds", 0.0)), 1),
                           landmarks=int(r.info.get("landmarks", 0) or 0))
        if log:
            log(f"[tomo align] referee · {name}: feature hold-out {_f(fh.get('score'))} (offsets {_f(fh.get('offset_rms_a'), 1)} Å), "
                f"common line {_f(ax.get('score'))}, landmark halves {_f(hv, 1)} Å")
    return table


def _f(v, d=3):
    return "-" if v is None else f"{v:.{d}f}"


AXIAL_TIE = 0.01                         # choose without hold-out scores for all: common-line scores this close are equal
                                         # (gold 0.819 / contours 0.809 / features 0.815 on one simulated series)


GOLD_FIRST = True                        # engine auto: a gold alignment whose beads are seen on every tilt (gold_covers) is
                                         # kept whatever the referee scores (truth series, 1.5 / 1.8 kA with gold: gold
                                         # 1.9 / 2.1 A median rms against truth, contours 2.7 / 2.6, grouped 4.4 / 3.9,
                                         # features 5.3 / 5.2; the referee chose features on one: its hold-out had no
                                         # score for gold and the common line ranked gold last; IMOD's beads 4.8 / 4.2)
GOLD_MIN_BEADS = 4


def gold_covers(r, T: int) -> bool:
    """A gold alignment with at least GOLD_MIN_BEADS beads and tomo_align.MIN_TILT_OBS bead observations on every
    tilt."""
    from . import tomo_align as ta
    obs, used = getattr(r, "obs", None), getattr(r, "used", None)
    if obs is None or not len(obs) or r.info.get("method") != "fiducials":
        return False
    o = obs[used] if used is not None and len(used) == len(obs) else obs
    n = np.bincount(o[:, 1].astype(int), minlength=T)
    return len(np.unique(o[:, 0])) >= GOLD_MIN_BEADS and bool((n >= ta.MIN_TILT_OBS).all())


def choose(table: dict) -> str:
    """The engine with the highest feature hold-out score; of those within that score's error (the features' halves)
    of it, the first in ENGINE_ORDER (gold and patches before the refinements built on them)."""
    ok = {k: v for k, v in table.items() if v.get("holdout") is not None}
    if not ok:
        return next(iter(table))
    if len(ok) < len(table):
        # some engines have no hold-out score (no features left once those they aligned by are set aside; an input
        # alignment sets none aside and so always has one): the scored ones do not win for being scored - a star's
        # alignment without shifts was kept at hold-out -0.03 over gold, which had none. The score every engine has
        # decides: the common line's, highest first, ENGINE_ORDER among equals
        ax = {k: v for k, v in table.items() if v.get("axial") is not None}
        if len(ax) > len(ok):
            rank = {k: i for i, k in enumerate(ENGINE_ORDER)}
            best = max(v["axial"] for v in ax.values())
            near = [k for k in ax if ax[k]["axial"] >= best - AXIAL_TIE]
            return min(near, key=lambda k: (rank.get(k.split("@")[0], len(rank)), -ax[k]["axial"]))
    top = max(ok, key=lambda k: ok[k]["holdout"])
    tol = float(ok[top].get("holdout_se") or 0.0)
    tol = tol if math.isfinite(tol) else 0.0
    near = [k for k in ok if ok[k]["holdout"] >= ok[top]["holdout"] - tol]
    rank = {k: i for i, k in enumerate(ENGINE_ORDER)}
    return min(near, key=lambda k: (rank.get(k.split("@")[0], len(rank)), -ok[k]["holdout"]))


BEAD_CHECK_TILTS = 3                     # beads_on_series: the tilts nearest 0 deg looked at, BEAD_CHECK_HITS of them
BEAD_CHECK_HITS = 2                      # showing gold = gold: one blank or noisy image near 0 deg neither hides beads
                                         # nor makes them (~1 s per image). Any single hit was tried: EMPIAR-11983
                                         # TS_094 (no gold) then counted as gold from its -6 deg tilt alone (11 strong
                                         # blobs, shapes 0.84; 0 and 0 on the two nearer tilts)


def beads_on_series(images, apix_img: float, tilt_deg: np.ndarray, s, dev=None) -> dict:
    """Whether the series carries gold beads, decided once from the BEAD_CHECK_TILTS tilts nearest 0 deg
    (tomo_align.bead_evidence at fiducial_nm, or at bead_seeds_nm when fiducial_nm is 0; nearest first, stopping once
    the answer is settled), whatever engines run and whether tracking them works: gold = at least BEAD_CHECK_HITS hits,
    a hit = n_strong >= BEAD_MIN and shapes agreeing >= BEAD_NCC (the gold check of align_tilt_series). A series with
    fewer tilts: all of them, at least one hit. fiducial_nm > 0 with find_beads off: the user states gold (found, not
    measured). No diameter at all: not found, not measured. A series whose looked-at images mostly fail (blank,
    noisy) is reported as without beads."""
    from . import tomo_align as ta
    nm = s.fiducial_nm if s.fiducial_nm > 0 else s.bead_seeds_nm
    if nm <= 0:
        return dict(found=False, checked=False)
    if s.fiducial_nm > 0 and not s.find_beads:
        return dict(found=True, checked=False)
    tilt = np.asarray(tilt_deg, np.float64)
    order = np.argsort(np.abs(tilt), kind="stable")[:BEAD_CHECK_TILTS]
    need = max(1, min(BEAD_CHECK_HITS, len(order)))
    looked = []
    for j, k in enumerate(order):
        ev = ta.bead_evidence(images[int(k)], apix_img, nm, s.apix, dev)
        hit = bool(ev["n_strong"] >= ta.BEAD_MIN and ev["ncc"] >= ta.BEAD_NCC)
        looked.append(dict(ev, tilt_deg=float(tilt[k]), hit=hit))
        hits = sum(x["hit"] for x in looked)
        if hits >= need or hits + len(order) - j - 1 < need:
            break
    return dict(found=sum(x["hit"] for x in looked) >= need, checked=True, tilts=looked)


def run_engines(images, apix_img: float, tilt_deg: np.ndarray, psi0: float, s, dev=None, log=None, slopes=None,
                hand: float = -1.0, dose=None, image_shape=None, input_alignment=None, picks_u=None,
                beads: dict | None = None) -> tuple:
    """Engine s.engine (or, for auto, every cheap engine) run and refereed. input_alignment: the input series' own
    alignment as an AlignResult (engine input). picks_u (T, n, 2) Å: image positions of picked particles (particle-
    driven: every second one moves the features / sharpness engines, the others are the referee's features).
    beads: the series' bead check from an earlier call (a rejection round of the same job): found there stays found
    (the tilt that showed the beads may have been left out since). Returns the chosen AlignResult (info: engine,
    engines = the table, poorly_determined, bead_check) and the table."""
    from . import tomo_align as ta
    from . import tomo_quality as tq
    dev = dev or gpu.default()
    tilt_deg = np.asarray(tilt_deg, np.float64)
    want = (list(s.auto_engines) or list(CHEAP)) if s.engine == "auto" else [s.engine]
    unknown = [e for e in want if e not in ENGINE_ORDER]
    if unknown:
        raise ValueError(f"unknown alignment engine(s) {unknown}: one of auto, classic, {', '.join(ENGINE_ORDER)}")
    results, errors = {}, {}
    base = None
    mode = s.engine
    # settings version 4 (bead_gate): progressive never runs on a series with gold beads - decided by the bead check
    # alone, not by which engines run, whether tracking the beads worked or whether auto_progressive is on (older
    # jobs: as before)
    gated = bool(getattr(s, "bead_gate", False))
    candidate = gated and bool(getattr(s, "auto_progressive", False))
    prior = beads if gated and beads and beads.get("found") else None
    beads = None
    if gated and ("progressive" in want or (mode == "auto" and candidate)):
        beads = dict(prior, kept=True) if prior else beads_on_series(images, apix_img, tilt_deg, s, dev)
        if beads["found"]:
            if mode == "progressive":                # gold beads: their tracks are the alignment, chosen as by auto
                mode = "auto"
                want = list(s.auto_engines) or list(CHEAP)
            if "progressive" in want:
                want = [e for e in want if e != "progressive"]
                errors["progressive"] = "gold beads on the series: progressive is not run (bead tracks align it)"
            if log:
                log("[tomo align] gold beads found: progressive is not a candidate")

    landmark_cache = {}

    def classic(fid):
        s2 = replace(s, engine="classic", fiducial_nm=s.fiducial_nm if fid else 0.0, patch_method="landmarks",
                     tracker="contours", reproject_rounds=0)
        return ta.align_tilt_series(images, apix_img, tilt_deg, psi0, s2, device=dev, log=log, slopes=slopes, hand=hand,
                                    _landmark_cache=landmark_cache)
    if ("gold" in want or "progressive" in want) and s.fiducial_nm > 0:   # progressive starts from gold where found
        try:
            r = classic(True)
            if r.info.get("method") == "fiducials":
                results["gold"] = base = r
            else:                                    # no beads: this is the contour alignment already
                results["contours"] = base = r
                if "contours" not in want:
                    errors["gold"] = "no gold beads found: aligned by patches"
        except ValueError as e:
            errors["gold"] = str(e)[:300]
    if mode == "progressive" and "gold" in results:  # gold beads: their tracks are the alignment, chosen as by auto
        mode = "auto"
        want = list(s.auto_engines) or list(CHEAP)
    if gated and "gold" in results:                  # tracked gold the check missed: still a gold series
        want = [e for e in want if e != "progressive"]
        if not (beads or {}).get("found"):
            beads = dict(beads or {}, found=True, gold_aligned=True)
    elif candidate and mode == "auto" and not (beads or {}).get("found") and "progressive" not in want:
        want.append("progressive")                   # no beads: progressive is one more candidate of the referee
    need_base = any(k in want for k in ("contours", "xcorr", "grouped", "features", "bundle", "reproject", "sharpness",
                                        "progressive"))
    if need_base and "contours" not in results:
        try:
            r = classic(False)
            results[r.info.get("method") if r.info.get("method") != "patches" else "contours"] = r
            base = base or r
        except ValueError as e:
            errors["contours"] = str(e)[:300]
    landmark_cache.clear()

    ims = None
    axis_cl = None
    gold_seen = "gold" in results or bool(beads and beads.get("found"))
    if getattr(s, "axis_common_line", False) and s.fit_psi and base is not None and not gold_seen:
        # the landmarks' tilt axis checked against the aligned images' common line; a clear peak elsewhere is adopted
        # and the engines start from it, the axis held (fit_psi off: the landmark fits do not move it back)
        T = len(tilt_deg)

        def angles(r):
            return (np.asarray(r.z_rot if r.z_rot is not None else np.full(T, r.psi), np.float64),
                    np.asarray(r.y_tilt if r.y_tilt is not None else tilt_deg, np.float64))

        try:
            ims = tq.prepared(images, apix_img, tq.HOLDOUT_APIX, dev)
            zr, yt = angles(base)
            axis_cl = tq.axis_by_common_line(ims, tq.HOLDOUT_APIX, zr, yt, np.asarray(base.shifts, float), tilt_deg,
                                             span_deg=min(tq.AXIS_CL_SPAN_DEG, float(s.psi_range_deg)))
        except (ValueError, RuntimeError) as e:      # (an optional check: the landmarks' alignment stands)
            axis_cl = None
            if log:
                log(f"[tomo align] the tilt axis could not be checked against the common line ({str(e)[:120]}): the "
                    "landmarks' axis kept")
    if axis_cl is not None:
        axis_cl["landmarks_psi"] = round(float(base.psi), 3)
        adopt = axis_cl["interior"] and axis_cl["agree"] and abs(axis_cl["turn_deg"]) >= tq.AXIS_CL_ADOPT_DEG
        axis_cl["adopted"] = bool(adopt)
        if log:
            log(f"[tomo align] tilt axis from the common line: {float(base.psi) + axis_cl['turn_deg']:.2f} deg (score "
                f"{axis_cl['score']:.3f}; at the landmarks' {float(base.psi):.2f} deg: {axis_cl['score_start']:.3f}; the "
                f"field's halves along the axis {axis_cl['halves_deg'][0]:+.2f} / {axis_cl['halves_deg'][1]:+.2f} deg)"
                + (": the patches are aligned again at it" if adopt else ": the landmarks' axis kept"))
        if adopt:
            kept = (s, psi0, base)
            key = next(k for k, v in results.items() if v is base)
            psi0 = float(base.psi) + axis_cl["turn_deg"]
            s = replace(s, fit_psi=False, axis_search=False)
            why = None
            try:
                r = classic(False)
                if r.info.get("method") != base.info.get("method"):
                    why = f"the patches gave a {r.info.get('method')} alignment at that axis"
                else:
                    # the shifts fitted at the new axis must put the common line there too (shifts fitted badly at
                    # the landmarks' axis can move the peak; a second estimate from the new shifts then lands
                    # elsewhere)
                    zr2, yt2 = angles(r)
                    again = tq.axis_by_common_line(ims, tq.HOLDOUT_APIX, zr2, yt2, np.asarray(r.shifts, float),
                                                   tilt_deg, span_deg=min(tq.AXIS_CL_SPAN_DEG, float(s.psi_range_deg)))
                    axis_cl["confirm_turn_deg"] = again["turn_deg"]
                    if not (again["interior"] and abs(again["turn_deg"]) <= tq.AXIS_CL_AGREE_DEG):
                        why = (f"the common line of the alignment at that axis peaks {again['turn_deg']:+.2f} deg "
                               "away from it")
            except (ValueError, RuntimeError) as e:  # the patches fail at that axis: the landmarks' kept
                why = str(e)[:200] or type(e).__name__
            if why is None:
                results[key] = base = r
                base.info["psi_from"] = "common line"
                axis_cl["psi"] = round(psi0, 3)
                if log:
                    log(f"[tomo align] the alignment at the common line's axis confirms it: the engines start from "
                        f"{psi0:.2f} deg")
            else:
                s, psi0, base = kept
                axis_cl.update(adopted=False, why=why)
                if log:
                    log("[tomo align] the alignment at the common line's axis does not confirm it: the landmarks' axis "
                        "kept")
    if "projection" in want:
        try:
            results["projection"] = ta.align_tilt_series(images, apix_img, tilt_deg, psi0,
                                                         replace(s, engine="classic", fiducial_nm=0.0,
                                                                 patch_method="projection"), device=dev, log=log,
                                                         slopes=slopes, hand=hand)
        except ValueError as e:
            errors["projection"] = str(e)[:300]
    skipped = {}
    if "progressive" in want:
        oom = None
        try:
            results["progressive"] = align_by_progressive(images, apix_img, tilt_deg, psi0, s, dev, log, base=base)
        except (ValueError, RuntimeError) as e:      # out of GPU memory (gpu.device_oom) is not silent: the job warns
            if gpu.device_oom(e):                    # (a candidate of auto missing)
                oom = str(e)[:200]
            else:
                errors["progressive"] = str(e)[:300]
        if oom is not None:                          # (out of the except block: the failed attempt's tensors freed,
            gpu.release_after_oom()                  # so the free memory read is what the next engines have)
            free = gpu.mem_get_info(dev)[0] / 1e9 if gpu.is_gpu(dev) else float("nan")
            skipped["progressive"] = f"out of GPU memory ({free:.1f} GB free)"
            errors["progressive"] = skipped["progressive"] + ": " + oom
            if log:
                log(f"[tomo align] warning: progressive engine skipped: {skipped['progressive']}")
    if input_alignment is not None and "input" in want:
        results["input"] = input_alignment
    start = base or results.get("projection") or results.get("input")
    ims = ims if ims is not None else tq.prepared(images, apix_img, tq.HOLDOUT_APIX, dev)
    thick = float(s.thickness_a)
    exclude_u = None
    if "xcorr" in want and base is not None:
        # the coarse alignment alone: each tilt cross-correlated with its neighbour, stretched by the cosines, from the
        # tilt nearest 0 deg outwards (tomo_align.coarse_shifts) - a start of its own for the refinements
        T = len(tilt_deg)
        results["xcorr"] = ta.AlignResult(float(base.psi), np.asarray(base.coarse, float).copy(), np.zeros((0, 3)),
                                          np.zeros((0, 5)), np.zeros(T), np.ones(T, bool), np.zeros(T),
                                          np.asarray(base.coarse, float).copy(),
                                          dict(method="xcorr", landmarks=0, seconds=0.0,
                                               quality=dict(tilts_missing=0, tilts_thin=0, landmarks_per_tilt=0.0,
                                                            obs_per_unknown=0.0)),
                                          np.full(T, float(base.psi)), tilt_deg.copy())
    if "grouped" in want and base is not None and image_shape is not None:
        try:
            results["grouped"] = align_by_grouped(images, apix_img, tilt_deg, base, s, image_shape, dev, log, ims=ims,
                                                  thickness_a=thick, dose=dose,
                                                  picks_u=None if picks_u is None else picks_u[:, 0::2])
            exclude_u = results["grouped"].info["train_u"]
            sc = results["grouped"].info["candidates"]
            if (sc.get(results["grouped"].info["model"].split("+")[0]) or -1) > (sc.get("start") or -1):
                start = results["grouped"]                     # the refinements start from the better global model
        except (ValueError, np.linalg.LinAlgError) as e:
            errors["grouped"] = str(e)[:300]
    if "features" in want and start is not None:
        try:
            r = align_by_features(images, apix_img, tilt_deg, start, s, dev, log, ims=ims, thickness_a=thick,
                                  features=None if picks_u is None else tq.triangulate(*_geom(start), picks_u[:, 0::2]))
            results["features"] = r
            u = r.info.get("train_u")
            exclude_u = u if exclude_u is None else np.concatenate([exclude_u, u], 1)
        except ValueError as e:
            errors["features"] = str(e)[:300]
    if "bundle" in want:
        src = results.get("features") or base
        if src is not None and src.obs is not None and len(src.obs):
            try:
                results["bundle"] = align_by_bundle(src, tilt_deg, dose, apix_img, image_shape, s, log,
                                                    groups=src.info.get("piece_track"))
            except (ValueError, np.linalg.LinAlgError) as e:
                errors["bundle"] = str(e)[:300]
    if "sharpness" in want and start is not None:
        starts = [("sharpness", start)] + ([("sharpness@xcorr", results["xcorr"])] if MULTI_START and "xcorr" in results
                                           and start is not results.get("xcorr") else [])
        for nm, st in starts:
            try:
                results[nm] = align_by_sharpness(
                    images, apix_img, tilt_deg, st, s, dev, log, ims=ims, thickness_a=thick,
                    features=None if picks_u is None else tq.triangulate(*_geom(st), picks_u[:, 0::2]))
                u = results[nm].info["train_u"]
                exclude_u = u if exclude_u is None else np.concatenate([exclude_u, u], 1)
            except ValueError as e:
                errors[nm] = str(e)[:300]
    if "reproject" in want and base is not None:
        try:
            results["reproject"] = align_by_reprojection(images, apix_img, tilt_deg, base, s, dev, log, ims=ims,
                                                         thickness_a=thick)
        except ValueError as e:
            errors["reproject"] = str(e)[:300]
    if not results:
        why = "; ".join(f"{k}: {v}" for k, v in errors.items()) or (
            "the input has no alignment of its own" if want == ["input"] else
            "gold needs fiducial_nm > 0" if want == ["gold"] else "nothing to run")
        raise ValueError("every alignment engine failed: " + why)
    table = referee(images, apix_img, tilt_deg, results, dev, ims, thick, exclude_u, log,
                    picks_u=None if picks_u is None else picks_u[:, 1::2])
    name = choose(table) if mode == "auto" else next(iter(results))
    if mode == "auto" and GOLD_FIRST and getattr(s, "retrack", False) and "gold" in results \
            and gold_covers(results["gold"], len(tilt_deg)):
        name = "gold"                                # beads on every tilt: their alignment, not the referee's choice
    if mode != "auto" and mode in results:
        name = mode
    best = results[name]
    best.info["engine"] = name
    best.info["engines"] = table
    best.info["engine_errors"] = errors
    best.info["engine_skipped"] = skipped
    if axis_cl is not None:
        best.info["axis_common_line"] = axis_cl
        if axis_cl.get("adopted") and best.info.get("method") != "input":
            best.info["psi_from"] = "common line"
    if beads is not None:
        best.info["bead_check"] = beads
    if base is not None:                             # tilts the coarse correlation could not link (tilt rejection)
        best.info["coarse_unlinked"] = list(base.info.get("coarse_unlinked", []))
        best.info["coarse_shifts"] = base.info.get("coarse_shifts")
    best.info["_results"] = results
    hv = table[name].get("halves_rms_a")
    best.info["poorly_determined"] = bool(hv is not None and hv > POOR_A)
    if log:
        log(f"[tomo align] engine {name} chosen (" + ", ".join(f"{k} {_f(v.get('holdout'))}" for k, v in table.items()) + ")")
    return best, table

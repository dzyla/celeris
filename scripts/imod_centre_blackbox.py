# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""IMOD's image and volume centres, measured from its programs' outputs (black box: no source read).

Synthetic stacks go through IMOD's own programs (IMOD on PATH, IMOD_DIR set); every position is measured on the output
in 0-based array indices (x = column, y = row of the MRC section, pixel i's centre at index i):

  rotation   newstack -xform -linear, pure turns: single pixels by +-90 deg (square even / odd images: a pixel lands on
             a pixel) and Gaussian blobs by 90 / 30 / 135 deg (even, odd, mixed sizes): the centre c of x' - c = M (x - c)
             (a 90 deg turn of a non-square image swaps its size: c_in given c_out = (n_out - 1) / 2)
  shift      newstack -xform "1 0 0 1 DX DY": the content's displacement and its sign; with -bin 2: the binned grid's
             position on the unbinned one and the units of DX
  xcorr      tiltxcorr + xftoxg on a stack of known shifts: the sign of the shifts in the resulting global transforms
  axis       tilt: one blob per view (13 views), each on its own row: each back-projects to a line
             i = Cx + (u - cu) / cos t - s tan t (k - Cz) in its slice; the lines' intercepts give the tilt axis in the
             views (cu) and in the volume (Cx, Cz) with no assumption on either; also with OFFSET 0,DELXX
  volume     tilt + trimvol -rx: consistent projections of points at known (X, Y, Z) about that axis: the volume's
             centre in x, y, z and the direction of z, even / odd width, height and thickness
  options    XAXISTILT / XTILTFILE (which x tilt of the views each undoes; the turn's centre), OFFSET (angle added to
             the tilts; the turn's centre), SHIFT
  rotate     trimvol -rx and clip rotx of a native-layout volume: where a voxel goes
  celeris    read_imod / to_columns on an identity .xf with XAXISTILT or an .xtilt file; views projected by Celeris's
             model from the imported columns, reconstructed by tilt with the same setting: offsets from IMOD's centre
  real       (--stack, optional) one real tilt series cut to odd and even sizes: IMOD coarse alignment (tiltxcorr,
             xftoxg, a turn by the tilt-axis angle) -> newstack + tilt + trimvol -rx, against Celeris's import of the
             same .xf / .tlt (read_imod, to_columns) and its weighted back-projection from the raw stack; the sub-pixel
             shift of the two tomograms (band-limited cross-correlation maximum) against the one the centres predict

    python scripts/imod_centre_blackbox.py --work /tmp/imodbb --out records/data/imod-centre-blackbox.json \
        [--stack TS_odd.st TS_even.st --tilts TS.rawtlt --axis 85.3 --apix 5.4 --thickness 301 300 --case T1]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402


# ------------------------------------------------------------------------------------------------ helpers
def run(args, cwd):
    p = subprocess.run([str(a) for a in args], cwd=cwd, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"{args[0]} failed ({p.returncode}):\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.stdout


def write_mrc(path, arr, apix=1.0):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.ascontiguousarray(arr, np.float32))
        m.voxel_size = apix


def read_mrc(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        return np.asarray(m.data, np.float64).copy()


def write_xf(path, lines):
    with open(path, "w") as f:
        for a11, a12, a21, a22, dx, dy in lines:
            f.write(f"{a11:12.7f}{a12:12.7f}{a21:12.7f}{a22:12.7f}{dx:12.3f}{dy:12.3f}\n")


def gauss2(shape, x, y, sigma):
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    return np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))


def centroid(a, r=3, frac=0.3, at=None):
    """Thresholded centroid of the peak of a (2D or 3D), in array index order; at: index to search around."""
    a = np.asarray(a, np.float64)
    if at is None:
        at = np.unravel_index(np.argmax(a), a.shape)
    else:
        sl = tuple(slice(max(0, int(round(c)) - r), int(round(c)) + r + 1) for c in at)
        sub = a[sl]
        at = tuple(int(i + s.start) for i, s in zip(np.unravel_index(np.argmax(sub), sub.shape), sl))
    sl = tuple(slice(max(0, c - r), c + r + 1) for c in at)
    w = a[sl]
    w = np.clip(w - frac * w.max(), 0, None)
    grids = np.meshgrid(*[np.arange(s.start, s.start + n) for s, n in zip(sl, w.shape)], indexing="ij")
    return np.array([float((g * w).sum() / w.sum()) for g in grids]), float(a[at])


def rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def fit_centre(M, xin, xout):
    """c with xout - c = M (xin - c), least squares over points (rows of (x, y))."""
    A = np.vstack([np.eye(2) - M for _ in xin])
    b = np.concatenate([xo - M @ xi for xi, xo in zip(xin, xout)])
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = np.concatenate([xo - (M @ (xi - c) + c) for xi, xo in zip(xin, xout)])
    return c, float(np.abs(res).max())


def fit_rotation(pin, pout):
    """2D rigid motion pout = R(theta) (pin - c) + c: (theta deg, c, max residual), points as rows."""
    pin, pout = np.asarray(pin, float), np.asarray(pout, float)
    a, b = pin - pin.mean(0), pout - pout.mean(0)
    th = math.degrees(math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum()))
    R = rot(th)
    t = pout.mean(0) - R @ pin.mean(0)              # pout = R pin + t = R (pin - c) + c: (I - R) c = t
    c = np.linalg.solve(np.eye(2) - R, t) if abs(th) > 1e-3 else np.full(2, np.nan)
    res = pout - (pin @ R.T + t)
    return th, c, float(np.abs(res).max())


# ------------------------------------------------------------------------------------------------ newstack
def exp_rotation(w):
    """newstack -xform -linear: 90 deg turns of single pixels (square images: a pixel lands on a pixel), and 90 / 30 /
    135 deg turns of Gaussian blobs (sigma 1.5 px) in even, odd and mixed sizes."""
    out = []
    rel = [(-9.0, -6.0), (8.0, -10.0), (-4.0, 7.0), (6.0, 5.0)]
    for nx, ny in ((64, 64), (65, 65), (64, 47), (47, 64)):
        pts = [(nx // 2 + x, ny // 2 + y) for x, y in rel]
        cases = [(90.0, "blob"), (30.0, "blob"), (135.0, "blob")]
        if nx == ny:
            cases = [(90.0, "pixel"), (-90.0, "pixel")] + cases
        for deg, kind in cases:
            stack = np.zeros((len(pts), ny, nx), np.float32)
            for i, (x, y) in enumerate(pts):
                if kind == "pixel":
                    stack[i, int(y), int(x)] = 100.0
                else:
                    stack[i] = 100 * gauss2((ny, nx), x + 0.3, y - 0.2, 1.5)
            write_mrc(os.path.join(w, "rin.mrc"), stack)
            M = rot(deg)
            write_xf(os.path.join(w, "r.xf"), [(M[0, 0], M[0, 1], M[1, 0], M[1, 1], 0.0, 0.0)])
            run(["newstack", "-xform", "r.xf", "-linear", "rin.mrc", "rout.mrc"], w)
            o = read_mrc(os.path.join(w, "rout.mrc"))
            xin, xout, kept = [], [], []
            for i, (x, y) in enumerate(pts):
                if kind == "pixel":
                    yy, xx = np.unravel_index(np.argmax(o[i]), o[i].shape)
                    xout.append(np.array([xx, yy], float))
                    kept.append(bool(abs(o[i].max() - 100) < 1e-3 and abs(o[i].sum() - 100) < 1e-3))
                    xin.append(np.array([x, y]))
                else:
                    (cy, cx), _ = centroid(o[i])
                    xout.append(np.array([cx, cy]))
                    (iy, ix), _ = centroid(stack[i])
                    xin.append(np.array([ix, iy]))
            ony, onx = o.shape[1:]
            if (onx, ony) == (nx, ny):
                c, res = fit_centre(M, xin, xout)
            else:                       # newstack swapped the size (a 90 deg turn): only c_out - M c_in is fixed;
                tt = np.mean([xo - M @ xi for xi, xo in zip(xin, xout)], 0)        # c_in given c_out = (n_out - 1) / 2
                c = np.linalg.solve(M, np.array([(onx - 1) / 2, (ony - 1) / 2]) - tt)
                res = float(np.abs(np.concatenate([xo - M @ xi - tt for xi, xo in zip(xin, xout)])).max())
            out.append(dict(nx=nx, ny=ny, out_nx=onx, out_ny=ony, turn_deg=deg, kind=kind, centre_x=round(c[0], 4),
                            centre_y=round(c[1], 4), n_minus_1_over_2=[(nx - 1) / 2, (ny - 1) / 2],
                            n_over_2=[nx / 2, ny / 2], max_residual_px=round(res, 4),
                            single_pixel_kept_whole=all(kept) if kind == "pixel" else None))
    return out


def exp_shift(w):
    """newstack -xform '1 0 0 1 DX DY' (sign of DX, DY) and with -bin 2 (grid position and units)."""
    out = {}
    nx, ny = 64, 65
    x0, y0 = 30.4, 28.7
    img = 100 * gauss2((ny, nx), x0, y0, 1.6)[None]
    write_mrc(os.path.join(w, "sin.mrc"), img)
    dx, dy = 3.25, -2.5
    write_xf(os.path.join(w, "s.xf"), [(1, 0, 0, 1, dx, dy)])
    run(["newstack", "-xform", "s.xf", "-linear", "sin.mrc", "sout.mrc"], w)
    (cy, cx), _ = centroid(read_mrc(os.path.join(w, "sout.mrc"))[0])
    (iy, ix), _ = centroid(img[0])
    out["unbinned"] = dict(nx=nx, ny=ny, dx=dx, dy=dy, moved_x=round(cx - ix, 4), moved_y=round(cy - iy, 4))
    rows = []
    for nx, ny in ((128, 128), (129, 129), (128, 131)):
        img = 100 * gauss2((ny, nx), 60.3, 57.6, 3.0)[None]
        write_mrc(os.path.join(w, "bin.mrc"), img)
        (iy, ix), _ = centroid(img[0], r=7)
        run(["newstack", "-bin", "2", "bin.mrc", "bout.mrc"], w)
        b0 = read_mrc(os.path.join(w, "bout.mrc"))[0]
        (by, bx), _ = centroid(b0, r=4)
        dx, dy = 6.5, -4.0
        write_xf(os.path.join(w, "s.xf"), [(1, 0, 0, 1, dx, dy)])
        run(["newstack", "-bin", "2", "-xform", "s.xf", "-linear", "bin.mrc", "bxout.mrc"], w)
        b1 = read_mrc(os.path.join(w, "bxout.mrc"))[0]
        (sy, sx), _ = centroid(b1, r=4)
        rows.append(dict(nx=nx, ny=ny, binned_size=[b0.shape[1], b0.shape[0]], unbinned_pos=[round(ix, 4), round(iy, 4)],
                         binned_pos=[round(bx, 4), round(by, 4)],
                         # binned index b <-> unbinned u: u = 2 b + k; k for (n - 1) / 2 <-> (nb - 1) / 2 alignment
                         offset_k=[round(ix - 2 * bx, 4), round(iy - 2 * by, 4)],
                         k_if_centres_match=[(nx - 1) / 2 - 2 * (b0.shape[1] - 1) / 2,
                                             (ny - 1) / 2 - 2 * (b0.shape[0] - 1) / 2],
                         dx=dx, dy=dy, moved_binned=[round(sx - bx, 4), round(sy - by, 4)]))
    out["bin2"] = rows
    return out


def exp_xcorr(w):
    """tiltxcorr + xftoxg -nfit 0 on three zero-tilt views of one texture, views 0 and 2 displaced by known shifts."""
    rng = np.random.default_rng(3)
    n = 256
    f = np.fft.rfft2(rng.normal(size=(n, n)))
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing="ij")
    f *= np.exp(-(kx ** 2 + ky ** 2) / (2 * 0.04 ** 2))
    disp = [(4.3, -2.6), (0.0, 0.0), (-3.1, 5.4)]          # content of view k moved by (dx, dy) px
    views = [np.fft.irfft2(f * np.exp(-2j * np.pi * (kx * dx + ky * dy)), s=(n, n)) for dx, dy in disp]
    write_mrc(os.path.join(w, "xc.mrc"), np.stack(views))
    np.savetxt(os.path.join(w, "xc.rawtlt"), [0.0, 0.0, 0.0], fmt="%.2f")
    run(["tiltxcorr", "-input", "xc.mrc", "-output", "xc.prexf", "-tiltfile", "xc.rawtlt", "-rotation", "0",
         "-sigma1", "0.03", "-radius2", "0.25", "-sigma2", "0.05"], w)
    run(["xftoxg", "-input", "xc.prexf", "-goutput", "xc.prexg", "-nfit", "0"], w)
    f_ = np.loadtxt(os.path.join(w, "xc.prexf"))
    g = np.loadtxt(os.path.join(w, "xc.prexg"))
    run(["newstack", "-xform", "xc.prexg", "xc.mrc", "xc_ali.mrc"], w)
    ali = read_mrc(os.path.join(w, "xc_ali.mrc"))
    resid = []
    for k in range(3):                      # aligned views against the middle one: residual displacement
        c = np.fft.irfft2(np.fft.rfft2(ali[k]) * np.conj(np.fft.rfft2(ali[1])), s=(n, n))
        (py, px), _ = centroid(np.fft.fftshift(c), r=2)
        resid.append([round(px - n // 2, 3), round(py - n // 2, 3)])
    return dict(content_displacement=disp, prexf_dxdy=f_[:, 4:6].round(3).tolist(), prexg_dxdy=g[:, 4:6].round(3).tolist(),
                aligned_residual=resid)


# ------------------------------------------------------------------------------------------------ tilt
TILTS = np.arange(-60.0, 60.01, 3.0)
SIG = 1.2
SIZES = ((64, 48, 40), (65, 49, 41), (64, 49, 41), (65, 48, 40))     # (nx, ny, thickness): even / odd mixes


def tilt_rec(w, stack, tilts, thickness, extra=(), rx=False):
    """tilt's weighted back-projection of stack (views, ny, nx) at tilts: the native PERPENDICULAR output [j, k, i]
    (slice = image row j, thickness index k, x index i), or with rx the trimvol -rx volume [z, y, x]."""
    write_mrc(os.path.join(w, "proj.mrc"), stack)
    np.savetxt(os.path.join(w, "proj.tlt"), tilts, fmt="%.4f")
    run(["tilt", "-InputProjections", "proj.mrc", "-OutputFile", "rec.mrc", "-TILTFILE", "proj.tlt",
         "-THICKNESS", str(thickness), "-RADIAL", "0.5,0.05", "-MODE", "2", "-PERPENDICULAR", *extra], w)
    if not rx:
        return read_mrc(os.path.join(w, "rec.mrc"))
    run(["trimvol", "-rx", "rec.mrc", "rec_rx.mrc"], w)
    return read_mrc(os.path.join(w, "rec_rx.mrc"))


def project_points(shape, pts, tilts, cu, cv, sgn=1.0, xtilt=0.0, sigma=SIG):
    """Views (T, ny, nx) of Gaussian points pts = [(X, Y, Z)] (px about the axis): u = cu + [Ry(t) Rx(a) P]_x,
    v = cv + [Ry(t) Rx(a) P]_y, right-handed active rotations (Ry(t): x' = x cos t + z sin t, Rx(a): y' = y cos a -
    z sin a, z' = y sin a + z cos a); sgn = -1 mirrors Z."""
    ny, nx = shape
    out = np.zeros((len(tilts), ny, nx), np.float32)
    ca, sa = math.cos(math.radians(xtilt)), math.sin(math.radians(xtilt))
    for ti, t in enumerate(tilts):
        c, s = math.cos(math.radians(t)), math.sin(math.radians(t))
        for X, Y, Z in pts:
            Z = sgn * Z
            Y1, Z1 = ca * Y - sa * Z, sa * Y + ca * Z
            out[ti] += gauss2(shape, cu + c * X + s * Z1, cv + Y1, sigma)
    return out


def line_fit(sl, ks):
    """i(k) = a + b k of a back-projected line in a native slice sl[k, i]: per row the centroid of the line."""
    ii = []
    for k in ks:
        (i,), _ = centroid(sl[k], r=6)
        ii.append(i)
    b, a = np.polyfit(ks, ii, 1)
    res = np.array(ii) - (a + b * np.asarray(ks))
    return a, b, float(np.abs(res).max())


LINE_TILTS = np.arange(-60.0, 60.01, 10.0)


def exp_axis(w):
    """One blob per view (13 views, -60..60 deg), each on its own image row, at column u: each view's back-projection
    is a line in that slice, i = Cx + (u - cu) / cos t - s tan t (k - Cz). Least squares over the views' intercepts
    a_t = Cx + (u - cu) / cos t + s Cz tan t gives the tilt axis in the image (cu) and in the volume (Cx, native
    thickness index Cz) with no assumption on either; two values of u check it (cu, Cx, Cz must not move). Repeated
    with OFFSET 0,2 (DELXX)."""
    rows = []
    T = LINE_TILTS
    for nx, _, th in SIZES:
        ny = 8 * len(T) + 8
        for delxx in (0.0, 2.0):
            for du in (3.3, -4.6):
                u = nx / 2 + du + delxx
                st = np.zeros((len(T), ny, nx), np.float32)
                for n_ in range(len(T)):
                    st[n_] = gauss2((ny, nx), u, 8 * n_ + 8, 1.5)
                r = tilt_rec(w, st, T, th, ("-OFFSET", f"0,{delxx}") if delxx else ())
                ks = list(range(th // 2 - 7, th // 2 + 8))
                fits = [line_fit(r[8 * n_ + 8], ks) for n_ in range(len(T))]
                A_ = np.array([f[0] for f in fits])
                B_ = np.array([f[1] for f in fits])
                tn = np.tan(np.radians(T))
                sgn = float(np.sign(np.sum(-B_ * tn)))             # b_t = -s tan t
                G = np.c_[np.ones(len(T)), 1 / np.cos(np.radians(T)), tn]
                (p, q, rr), *_ = np.linalg.lstsq(G, A_, rcond=None)
                res = A_ - G @ np.array([p, q, rr])
                i0 = int(np.argmin(np.abs(T)))
                rows.append(dict(nx=nx, thickness=th, delxx=delxx, u=round(u, 3), axis_u=round(u - q, 4),
                                 axis_x=round(p, 4), axis_k_native=round(rr / sgn, 4),
                                 zero_tilt_line_minus_u=round(A_[i0] - u, 4),
                                 slope_over_tan=round(float(np.mean(B_[tn != 0] / tn[tn != 0])), 4),
                                 intercept_residual_px=round(float(np.abs(res).max()), 4),
                                 line_residual_px=round(max(f[2] for f in fits), 4),
                                 n_minus_1_over_2=[(nx - 1) / 2, (th - 1) / 2], n_over_2=[nx / 2, th / 2]))
    return rows


PTS = [(0.0, 0.0, 0.0), (9.0, -5.0, 6.0), (-11.0, 4.0, -7.0), (6.0, 3.0, -9.0), (-7.0, -4.0, 8.0)]


def locate(r, pts, c, zdir=1.0, r_=4):
    """Measured (z, y, x) of each point in a trimvol -rx volume, searched near c + (zdir Z, Y, X)."""
    return np.array([centroid(r, r=r_, at=(c[0] + zdir * Z, c[1] + Y, c[2] + X))[0] for X, Y, Z in pts])


def exp_volume(w, ax):
    """Projections of points at known (X, Y, Z) about the measured axis (u = cu + X cos t + Z sin t, v = (ny - 1) / 2
    + Y), reconstructed by tilt and turned by trimvol -rx: where they land gives the volume's centre in x, y, z and the
    direction of z; the same views with Z mirrored land elsewhere."""
    rows = []
    for nx, ny, th in SIZES:
        cu = float(np.mean([a["axis_u"] for a in ax if a["nx"] == nx and a["thickness"] == th and not a["delxx"]]))
        cv = (ny - 1) / 2.0
        st = project_points((ny, nx), PTS, TILTS, cu, cv)
        r = tilt_rec(w, st, TILTS, th, rx=True)
        c0, _ = centroid(r, r=4, at=((th - 1) / 2, cv, cu))           # the point at the axis
        best = None
        for zdir in (1.0, -1.0):
            got = locate(r, PTS, c0, zdir)
            h = float(np.mean([r[tuple(np.round(g).astype(int))] for g in got]))
            if best is None or h > best[0]:
                best = (h, zdir, got, )
        h, zdir, got = best
        P = np.array([(zdir * Z, Y, X) for X, Y, Z in PTS])
        cen = got - P
        rows.append(dict(nx=nx, ny=ny, thickness=th, axis_u=cu, z_index_per_plus_Z=zdir,
                         centre_x=round(float(cen[:, 2].mean()), 4), centre_y=round(float(cen[:, 1].mean()), 4),
                         centre_z=round(float(cen[:, 0].mean()), 4), spread_px=round(float(np.ptp(cen, 0).max()), 4),
                         n_minus_1_over_2=[(nx - 1) / 2, (ny - 1) / 2, (th - 1) / 2],
                         n_over_2=[nx / 2, ny / 2, th / 2]))
    return rows


def turned(r, p0, c, deg, axes):
    """Measured positions in r of points p0 (z, y, x) after a turn by +-deg about c in the plane of axes (a1, a2):
    searched at both predictions, the one with the higher peaks kept."""
    best = None
    for d in (deg, -deg):
        R = rot(d)
        q = p0.copy()
        q[:, list(axes)] = (p0[:, list(axes)] - c[list(axes)]) @ R.T + c[list(axes)]
        got = [centroid(r, r=3, at=x) for x in q]
        h = sum(g[1] for g in got)
        if best is None or h > best[0]:
            best = (h, np.array([g[0] for g in got]))
    return best[1]


def exp_options(w, ax, vol):
    """XAXISTILT / XTILTFILE, OFFSET (angle), SHIFT on consistent views (trimvol -rx frame)."""
    out = {}
    for nx, ny, th in (SIZES[1], SIZES[0]):
        v = next(r for r in vol if (r["nx"], r["ny"], r["thickness"]) == (nx, ny, th))
        cu, cv = v["axis_u"], (ny - 1) / 2.0
        c = np.array([v["centre_z"], v["centre_y"], v["centre_x"]])
        zd = v["z_index_per_plus_Z"]
        st = project_points((ny, nx), PTS, TILTS, cu, cv)
        base = tilt_rec(w, st, TILTS, th, rx=True)
        p0 = locate(base, PTS, c, zd)
        want = np.array([c + (zd * Z, Y, X) for X, Y, Z in PTS])
        o = dict(base_offset_from_prediction_px=round(float(np.abs(p0 - want).max()), 4))
        for b in (6.0, -6.0):                              # views of the points x-tilted by b, about (cv, centre)
            stb = project_points((ny, nx), PTS, TILTS, cu, cv, xtilt=b)
            for a in (6.0, -6.0):
                r = tilt_rec(w, stb, TILTS, th, ("-XAXISTILT", str(a)), rx=True)
                p1 = np.array([centroid(r, r=5, at=p)[0] for p in p0])
                o[f"views_xtilt_{b:+.0f}_rec_XAXISTILT_{a:+.0f}_max_offset_px"] = round(float(np.abs(p1 - p0).max()), 4)
            np.savetxt(os.path.join(w, "x.xtilt"), np.full(len(TILTS), b / 2), fmt="%.2f")
            for a in (b / 2, -b / 2):                      # half from each: do they add, and with which sign?
                r = tilt_rec(w, stb, TILTS, th, ("-XTILTFILE", "x.xtilt", "-XAXISTILT", str(a)), rx=True)
                p1 = np.array([centroid(r, r=5, at=p)[0] for p in p0])
                o[f"views_xtilt_{b:+.0f}_rec_XTILTFILE_{b / 2:+.0f}_XAXISTILT_{a:+.0f}_max_offset_px"] = \
                    round(float(np.abs(p1 - p0).max()), 4)
            np.savetxt(os.path.join(w, "x.xtilt"), np.full(len(TILTS), b), fmt="%.2f")
            r = tilt_rec(w, stb, TILTS, th, ("-XTILTFILE", "x.xtilt"), rx=True)
            p1 = np.array([centroid(r, r=5, at=p)[0] for p in p0])
            o[f"views_xtilt_{b:+.0f}_rec_XTILTFILE_{b:+.0f}_max_offset_px"] = round(float(np.abs(p1 - p0).max()), 4)
        r = tilt_rec(w, st, TILTS, th, ("-XAXISTILT", "20"), rx=True)     # the turn XAXISTILT gives zero-tilt views
        p1 = turned(r, p0, c, 20.0, (1, 0))
        thd, cc, res = fit_rotation(p0[:, [1, 0]], p1[:, [1, 0]])          # (y, z) plane
        o["XAXISTILT_+20_turn"] = dict(deg_in_y_z=round(thd, 3), centre_y=round(cc[0], 3), centre_z=round(cc[1], 3),
                                      max_residual_px=round(res, 3))
        for dl in (5.0, -5.0):                             # views at t + dl, reconstructed with angles t and OFFSET dl
            std = project_points((ny, nx), PTS, TILTS + dl, cu, cv)
            for a in (dl, -dl):
                r = tilt_rec(w, std, TILTS, th, ("-OFFSET", str(a)), rx=True)
                p1 = np.array([centroid(r, r=5, at=p)[0] for p in p0])
                o[f"views_at_t{dl:+.0f}_rec_OFFSET_{a:+.0f}_max_offset_px"] = round(float(np.abs(p1 - p0).max()), 4)
        r = tilt_rec(w, st, TILTS, th, ("-OFFSET", "20"), rx=True)
        p1 = turned(r, p0, c, 20.0, (2, 0))
        thd, cc, res = fit_rotation(p0[:, [2, 0]], p1[:, [2, 0]])          # (x, z) plane
        o["OFFSET_+20_turn"] = dict(deg_in_x_z=round(thd, 3), centre_x=round(cc[0], 3), centre_z=round(cc[1], 3),
                                   max_residual_px=round(res, 3))
        r = tilt_rec(w, st, TILTS, th, ("-SHIFT", "2.5,1.5"), rx=True)
        p1 = np.array([centroid(r, r=5, at=p + np.array([0, 0, 2.5]))[0] for p in p0])
        o["SHIFT_2.5_1.5_moved_xyz"] = [round(float((p1 - p0)[:, i].mean()), 3) for i in (2, 1, 0)]
        out[f"{nx}x{ny}x{th}"] = o
    return out


def exp_rotate(w):
    """trimvol -rx and clip rotx of a native-layout volume [j, k, i] holding blobs at known voxels: where they go."""
    out = {}
    for nj, nk, ni in ((49, 41, 65), (48, 40, 64)):
        pts = [(10.3, 8.6, 20.2), (30.7, 25.4, 44.1), (22.0, 31.2, 12.8), (40.4, 15.9, 50.6)]
        jj, kk, ii = np.mgrid[0:nj, 0:nk, 0:ni]
        v = sum(np.exp(-((jj - j) ** 2 + (kk - k) ** 2 + (ii - i) ** 2) / (2 * 1.5 ** 2)) for j, k, i in pts)
        write_mrc(os.path.join(w, "base.mrc"), v.astype(np.float32))
        for name, cmd in (("trimvol_rx", ["trimvol", "-rx", "base.mrc", "base_rx.mrc"]),
                          ("clip_rotx", ["clip", "rotx", "base.mrc", "base_rx.mrc"])):
            run(cmd, w)
            r = read_mrc(os.path.join(w, "base_rx.mrc"))         # [z, y, x]
            got = []
            for j, k, i in pts:
                best = None
                for cand in ((k, j, i), (nk - 1 - k, j, i), (k, nj - 1 - j, i), (nk - 1 - k, nj - 1 - j, i)):
                    q, h = centroid(r, r=3, at=cand)
                    if best is None or h > best[1]:
                        best = (q, h)
                got.append(best[0])
            got = np.array(got)
            P = np.array(pts)
            fz, fy, fx = (np.polyfit(P[:, a_], got[:, b_], 1) for a_, b_ in ((1, 0), (0, 1), (2, 2)))
            out[f"{name}_{nj}x{nk}x{ni}"] = dict(native_shape_jki=[nj, nk, ni], shape_zyx=list(r.shape),
                                                z=f"{fz[0]:+.3f} k {fz[1]:+.3f}", y=f"{fy[0]:+.3f} j {fy[1]:+.3f}",
                                                x=f"{fx[0]:+.3f} i {fx[1]:+.3f}")
    return out


def exp_celeris_xtilt(w):
    """Celeris in the loop: an identity .xf, .tlt and a tilt.com with XAXISTILT a (or an .xtilt file of a) read by
    read_imod / to_columns; views of points made with Celeris's own projection of those columns (tomo_io
    project_points about pixel n // 2); IMOD's tilt with the same setting reconstructs them. With the import right
    the points land at IMOD's volume centre (imod_volume_centre) + (X, Y, Z); a wrong x-tilt sign moves them."""
    import pandas as pd
    from celeris import tomo_external as te
    from celeris.tomo_io import tilt_matrices, project_points as cel_project
    out = {}
    X = np.array([(x, y, z) for x, y, z in PTS])
    for nx, ny, th in (SIZES[1], SIZES[0]):
        for mode in ("XAXISTILT", "XTILTFILE"):
            for a in (6.0, -6.0):
                d = os.path.join(w, f"cx_{mode}_{a:+.0f}_{nx}")
                os.makedirs(d, exist_ok=True)
                T = len(TILTS)
                write_xf(os.path.join(d, "s.xf"), [(1, 0, 0, 1, 0, 0)] * T)
                np.savetxt(os.path.join(d, "s.tlt"), TILTS, fmt="%.2f")
                com = f"$tilt -StandardInput\nFULLIMAGE {nx} {ny}\nTHICKNESS {th}\n"
                if mode == "XAXISTILT":
                    com += f"XAXISTILT {a}\n"
                    extra = ("-XAXISTILT", str(a))
                else:
                    np.savetxt(os.path.join(d, "s.xtilt"), np.full(T, a), fmt="%.2f")
                    com += "XTILTFILE s.xtilt\n"
                    extra = ("-XTILTFILE", os.path.join(d, "s.xtilt"))
                with open(os.path.join(d, "tilt.com"), "w") as f:
                    f.write(com)
                al = te.read_alignment(os.path.join(d, "s.xf"))
                cols, _ = te.to_columns(al, pd.DataFrame(dict(tilt_deg=TILTS, z_value=np.arange(T))), (ny, nx), 1.0,
                                        by_section=True)
                A = tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
                pos = cel_project(A, np.c_[cols["x_shift_a"], cols["y_shift_a"]], X) + np.array([nx // 2, ny // 2])
                views = np.zeros((T, ny, nx), np.float32)
                for t in range(T):
                    for u, v in pos[t]:
                        views[t] += gauss2((ny, nx), u, v, SIG)
                r = tilt_rec(w, views, TILTS, th, extra, rx=True)
                want = imod_volume_centre(nx, ny, th) + X[:, ::-1]
                got = np.array([centroid(r, r=5, at=p)[0] for p in want])
                out[f"{nx}x{ny}x{th}_{mode}_{a:+.0f}"] = dict(
                    celeris_x_tilt=round(float(cols["x_tilt"][0]), 3),
                    max_offset_px=round(float(np.abs(got - want).max()), 4))
    return out


# ------------------------------------------------------------------------------------------------ real data
def subpixel_shift(a, b):
    """Shift d (z, y, x) with b(x) ~ a(x - d): the cross-correlation's maximum, refined on its band-limited
    (Fourier-series) interpolation, and the normalised correlation there."""
    from scipy.optimize import minimize
    a = a - a.mean()
    b = b - b.mean()
    X = (np.fft.rfftn(b) * np.conj(np.fft.rfftn(a))).astype(np.complex128)
    c = np.fft.irfftn(X, s=a.shape)
    p0 = np.array(np.unravel_index(np.argmax(c), c.shape), float)
    p0 = np.where(p0 > np.array(a.shape) / 2, p0 - np.array(a.shape), p0)
    nz, ny, nx = a.shape
    fz, fy, fx = np.fft.fftfreq(nz), np.fft.fftfreq(ny), np.fft.rfftfreq(nx)
    wx = np.where((fx == 0) | (fx == 0.5), 1.0, 2.0)
    Xw = X * wx

    def cc(d):
        s1 = Xw @ np.exp(2j * np.pi * fx * d[2])
        s2 = s1 @ np.exp(2j * np.pi * fy * d[1])
        return float((s2 @ np.exp(2j * np.pi * fz * d[0])).real) / a.size

    r = minimize(lambda d: -cc(d), p0, method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-12, initial_simplex=p0 + 0.3 * np.vstack([np.zeros(3), np.eye(3)])))
    norm = math.sqrt(float((a ** 2).sum()) * float((b ** 2).sum()))
    return r.x, cc(r.x) / norm


def imod_volume_centre(nx, ny, th):
    """The (z, y, x) voxel of the tilt axis at the image centre in tilt + trimvol -rx output, as measured (exp_axis,
    exp_volume, exp_rotate): x = nx // 2 - 0.5, y = (ny - 1) / 2, z = th - 1 - (th // 2 - 0.5)."""
    return np.array([th - 1 - (th // 2 - 0.5), (ny - 1) / 2.0, nx // 2 - 0.5])


def exp_real(w, a, stack, th, case):
    """A real tilt series: IMOD's coarse alignment and reconstruction against Celeris's import of the same files."""
    import torch
    from celeris import tomo_external as te
    from celeris.tomo_io import tilt_matrices
    from celeris.tomo_reconstruct import reconstruct, TiltFilter
    rw = os.path.join(w, f"real_{case}")
    os.makedirs(rw, exist_ok=True)
    name = "ts"
    st = os.path.join(rw, f"{name}.st")
    shutil.copy(stack, st)
    raw = np.loadtxt(a.tilts).ravel()
    np.savetxt(os.path.join(rw, f"{name}.rawtlt"), raw, fmt="%.2f")
    t0 = time.perf_counter()
    run(["tiltxcorr", "-input", f"{name}.st", "-output", f"{name}.prexf", "-tiltfile", f"{name}.rawtlt",
         "-rotation", str(a.axis), "-sigma1", "0.03", "-radius2", "0.25", "-sigma2", "0.05"], rw)
    run(["xftoxg", "-input", f"{name}.prexf", "-goutput", f"{name}.prexg", "-nfit", "0"], rw)
    # the .xf: the coarse shifts, then a turn by -axis so that the tilt axis is vertical (as an etomo .xf)
    g = np.loadtxt(os.path.join(rw, f"{name}.prexg")).reshape(-1, 6)
    R = rot(-a.axis)
    lines = []
    for row in g:
        M0 = row[:4].reshape(2, 2)
        d0 = row[4:6]
        M = R @ M0
        d = R @ d0
        lines.append((M[0, 0], M[0, 1], M[1, 0], M[1, 1], d[0], d[1]))
    write_xf(os.path.join(rw, f"{name}.xf"), lines)
    np.savetxt(os.path.join(rw, f"{name}.tlt"), raw, fmt="%.2f")
    import mrcfile
    with mrcfile.mmap(st, permissive=True, mode="r") as m:
        nx, ny, nz = int(m.header.nx), int(m.header.ny), int(m.header.nz)
    run(["newstack", "-xform", f"{name}.xf", "-linear", f"{name}.st", f"{name}.ali"], rw)
    with mrcfile.mmap(os.path.join(rw, f"{name}.ali"), permissive=True, mode="r") as m:
        ax_, ay_ = int(m.header.nx), int(m.header.ny)      # newstack swaps the size for a turn near 90 deg
    variants = {"plain": [],
                "fullimage_aligned_size": ["-FULLIMAGE", f"{ax_},{ay_}", "-SUBSETSTART", "0,0", "-AdjustOrigin"],
                "fullimage_raw_size": ["-FULLIMAGE", f"{nx},{ny}", "-SUBSETSTART", "0,0", "-AdjustOrigin"]}
    imods = {}
    for k, extra in variants.items():
        run(["tilt", "-InputProjections", f"{name}.ali", "-OutputFile", f"{name}_full.rec", "-TILTFILE",
             f"{name}.tlt", "-THICKNESS", str(th), "-RADIAL", "0.35,0.035", "-MODE", "2", "-PERPENDICULAR", *extra], rw)
        run(["trimvol", "-rx", f"{name}_full.rec", f"{name}.rec"], rw)
        imods[k] = read_mrc(os.path.join(rw, f"{name}.rec"))
    t_imod = time.perf_counter() - t0
    with open(os.path.join(rw, "tilt.com"), "w") as f:
        f.write(f"$tilt -StandardInput\nFULLIMAGE {nx} {ny}\nTHICKNESS {th}\n")
    # Celeris: import the .xf / .tlt, reconstruct from the raw stack (centre n // 2 of image and volume)
    t0 = time.perf_counter()
    al = te.read_alignment(os.path.join(rw, f"{name}.xf"))
    import pandas as pd
    table = pd.DataFrame(dict(z_value=np.arange(nz), tilt_deg=raw, nominal_tilt=raw))
    cols, info = te.to_columns(al, table, (ny, nx), a.apix, by_section=True)
    A = tilt_matrices(cols["x_tilt"], cols["y_tilt"], cols["z_rot"])
    sh = np.c_[cols["x_shift_a"], cols["y_shift_a"]]
    with mrcfile.mmap(st, permissive=True, mode="r") as m:
        ims = [np.asarray(m.data[t], np.float32) for t in range(nz)]
    ims = [im - im.mean() for im in ims]
    # IMOD's volume: x along the aligned image's x (its width), y its rows, z thickness: the same grid for Celeris
    shape = (th, ay_, ax_)
    cel = reconstruct(ims, a.apix, A, sh, shape, a.apix, filt=TiltFilter(), device=torch.device("cpu"))
    t_cel = time.perf_counter() - t0
    write_mrc(os.path.join(rw, "celeris.mrc"), cel, a.apix)
    # compare the inner part (the turned aligned views leave the corners empty; the ends differ by filter)
    m = [int(0.2 * s) for s in cel.shape]
    sl = tuple(slice(mm, s - mm) for mm, s in zip(m, cel.shape))
    res = {}
    for k, imod in imods.items():
        for flip in ("none", "z"):
            if flip == "z" and k != "plain":
                continue
            c2 = cel[::-1] if flip == "z" else cel
            d, cc = subpixel_shift(imod[sl], c2[sl])
            res[f"{k}_{flip}"] = dict(shift_zyx=[round(float(v), 4) for v in d], cc=round(cc, 4))
    best = "none" if res["plain_none"]["cc"] >= res["plain_z"]["cc"] else "z"
    # Celeris puts the tilt axis at voxel n // 2 of each axis, IMOD at imod_volume_centre: the expected shift
    expect = np.array([n // 2 for n in shape], float) - imod_volume_centre(ax_, ay_, th)
    if best == "z":
        expect[0] = (th - 1 - th // 2) - imod_volume_centre(ax_, ay_, th)[0]     # Celeris's volume read z-flipped
    got = {k: np.array(v["shift_zyx"]) for k, v in res.items() if k.endswith(best)}
    return dict(case=case, raw_stack_px=[nx, ny, nz], aligned_stack_px=[ax_, ay_], apix=a.apix, thickness=th, tilt_axis_deg=a.axis,
                tilts=int(nz), tilt_range=[float(raw.min()), float(raw.max())], imod_seconds=round(t_imod, 1),
                celeris_seconds=round(t_cel, 1), comparisons=res, hand=best,
                expected_shift_zyx=[round(float(v), 4) for v in expect],
                measured_minus_expected_zyx={k: [round(float(v), 4) for v in g - expect] for k, g in got.items()},
                import_info=dict(
                    scale=info.get("scale"), matched=info.get("matched")))


def summarise(rec):
    """The conventions in words, each with the largest deviation the measurements leave."""
    rot_dev = max(max(abs(r["centre_x"] - r["n_minus_1_over_2"][0]), abs(r["centre_y"] - r["n_minus_1_over_2"][1]))
                  for r in rec["rotation"])
    pix_dev = max(max(abs(r["centre_x"] - r["n_minus_1_over_2"][0]), abs(r["centre_y"] - r["n_minus_1_over_2"][1]))
                  for r in rec["rotation"] if r["kind"] == "pixel")
    ax = [r for r in rec["axis"] if not r["delxx"]]
    ax_dev = max(abs(r["axis_u"] - r["n_minus_1_over_2"][0]) for r in ax)
    vx_dev = max(abs(r["axis_x"] - (r["nx"] // 2 - 0.5)) for r in ax)
    k_dev = max(abs(r["axis_k_native"] - (r["thickness"] // 2 - 0.5)) for r in ax)
    dx_dev = max(abs(r["axis_u"] - 2.0 - next(q["axis_u"] for q in ax if (q["nx"], q["thickness"], q["u"]) ==
                                               (r["nx"], r["thickness"], round(r["u"] - 2.0, 3))))
                 for r in rec["axis"] if r["delxx"])
    sh = rec["shift"]["unbinned"]
    out = {
        "image_centre": f"(n - 1) / 2 for even and odd n: newstack -xform turns single pixels by +-90 deg about it "
                        f"exactly ({pix_dev:.4f} px), Gaussian blobs by 30 / 90 / 135 deg within {rot_dev:.3f} px; a "
                        "turn near 90 deg of a non-square image swaps the output size, each image about its own "
                        "(n - 1) / 2",
        "xf_shift": f"x' = M (x - c_in) + d + c_out: the content moves by +d (DX {sh['dx']} -> {sh['moved_x']:+.3f}, "
                    f"DY {sh['dy']} -> {sh['moved_y']:+.3f} px, linear interpolation); with -bin 2, d is in unbinned "
                    "pixels; tiltxcorr + xftoxg transforms move each view's content back onto the reference",
        "bin2_grid": "newstack -bin 2: even n, the binned centre (nb - 1) / 2 is the unbinned (n - 1) / 2; odd n, it is "
                     "the unbinned (n - 1) / 2 - 0.5",
        "tilt_axis_in_image": f"x = (nx - 1) / 2 of the aligned views for even and odd nx (within {ax_dev:.3f} px); "
                              f"OFFSET 0,DELXX moves it by +DELXX (within {dx_dev:.3f} px)",
        "tilt_volume_native": f"PERPENDICULAR output [slice j = view row, thickness index k, x index i]: the axis at "
                              f"i = floor(nx / 2) - 0.5 (within {vx_dev:.3f} px; so an odd nx puts voxel i at view x i + 0.5) "
                              f"and k = floor(th / 2) - 0.5 (within {k_dev:.3f} px), for even and odd th",
        "trimvol_rx": "trimvol -rx and clip rotx: z = th - 1 - k, y = j, x = i; volume centre (z, y, x) = "
                      "(th - 1 - (floor(th / 2) - 0.5), (ny - 1) / 2, floor(nx / 2) - 0.5) "
                      f"(max deviation over the sizes {rec['volume_rule']['max_deviation_px']:.3f} px)",
        "projection_model": "in the trimvol -rx frame a point P (voxels from that centre) is seen at view position "
                            "(c_x, c_y) + [Ry(tilt) Rx(b) P]_xy, c = ((nx - 1) / 2, (ny - 1) / 2), right-handed active "
                            "rotations (Ry: x' = x cos t + z sin t), b = the XTILTFILE value - XAXISTILT; OFFSET adds "
                            "DELANG to every tilt angle",
    }
    if rec.get("real"):
        dev = max(abs(v) for r in rec["real"] for v in r["measured_minus_expected_zyx"]["plain_none"])
        out["real_data"] = (f"IMOD's reconstruction (newstack + tilt + trimvol -rx) and Celeris's (read_imod + "
                            f"to_columns + weighted back-projection from the raw stack) of one tilt series, odd and even "
                            f"crops: the measured shift equals the one predicted from the centres above within "
                            f"{dev:.3f} px on every axis")
    cx = rec.get("celeris_xtilt", {})
    if cx:
        xt = max(v["max_offset_px"] for k, v in cx.items() if "XTILTFILE" in k)
        xa = min(v["max_offset_px"] for k, v in cx.items() if "XAXISTILT" in k)
        out["celeris_import"] = (f"read_imod / to_columns: image centre and .xtilt (XTILTFILE) agree with IMOD (points "
                                 f"within {xt:.3f} px); tilt.com XAXISTILT b is taken as x_tilt = +b, IMOD's geometry "
                                 f"is x_tilt = -b (points {xa:.2f} px or more off at 6 deg)")
    return out


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True, help="scratch folder (removed at the end unless --keep)")
    ap.add_argument("--out", required=True, help="record JSON")
    ap.add_argument("--stack", nargs="*", default=[], help="optional real raw tilt stacks (MRC), one series cut to "
                    "different sizes, for the real-data check")
    ap.add_argument("--tilts", default="", help="its tilt angles, one per section")
    ap.add_argument("--axis", type=float, default=0.0, help="its tilt-axis angle (deg, IMOD's -rotation)")
    ap.add_argument("--apix", type=float, default=1.0, help="its pixel size, Å")
    ap.add_argument("--thickness", type=int, nargs="*", default=[300], help="reconstruction thickness per stack, px")
    ap.add_argument("--case", default="T1", help="anonymous case ID of the real series")
    ap.add_argument("--skip-synthetic", action="store_true", help="only the real-data check (volume rule as measured)")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(argv)
    w = os.path.abspath(a.work)
    os.makedirs(w, exist_ok=True)
    vfile = os.path.join(os.environ.get("IMOD_DIR", ""), "VERSION")
    version = open(vfile).read().strip() if os.path.isfile(vfile) else "unknown"
    rec = dict(record="IMOD image / volume centre conventions measured from its programs' outputs (black box)",
               date="2026-12-11", imod_version=version, arguments=public_arguments(a),
               conventions="0-based array indices; x = column, y = row of an MRC section; pixel i's centre at i")
    t0 = time.perf_counter()
    if a.skip_synthetic:
        for i, stk in enumerate(a.stack):
            th = a.thickness[min(i, len(a.thickness) - 1)]
            print("real", exp_real(w, a, stk, th, f"{a.case}{'abcdefgh'[i]}"), flush=True)
        return
    rec["rotation"] = exp_rotation(w)
    print("rotation", json.dumps(rec["rotation"], indent=None)[:2000], flush=True)
    rec["shift"] = exp_shift(w)
    print("shift", rec["shift"], flush=True)
    rec["xcorr"] = exp_xcorr(w)
    print("xcorr", rec["xcorr"], flush=True)
    rec["axis"] = exp_axis(w)
    print("axis", rec["axis"], flush=True)
    rec["volume"] = exp_volume(w, rec["axis"])
    print("volume", rec["volume"], flush=True)
    rec["tilt_options"] = exp_options(w, rec["axis"], rec["volume"])
    print("options", rec["tilt_options"], flush=True)
    rec["rotate"] = exp_rotate(w)
    print("rotate", rec["rotate"], flush=True)
    rule = [float(np.abs(np.array([v["centre_z"], v["centre_y"], v["centre_x"]])
                         - imod_volume_centre(v["nx"], v["ny"], v["thickness"])).max()) for v in rec["volume"]]
    rec["volume_rule"] = dict(rule="tilt + trimvol -rx: x = floor(nx / 2) - 0.5, y = (ny - 1) / 2, z = th - 1 - "
                              "(floor(th / 2) - 0.5) (native thickness index floor(th / 2) - 0.5)", max_deviation_px=round(max(rule), 4))
    rec["celeris_xtilt"] = exp_celeris_xtilt(w)
    print("celeris_xtilt", rec["celeris_xtilt"], flush=True)
    rec["synthetic_seconds"] = round(time.perf_counter() - t0, 1)
    if a.stack:
        rec["real"] = []
        for i, stk in enumerate(a.stack):
            th = a.thickness[min(i, len(a.thickness) - 1)]
            rec["real"].append(exp_real(w, a, stk, th, f"{a.case}{'abcdefgh'[i]}"))
            print("real", rec["real"][-1], flush=True)
    rec["summary"] = summarise(rec)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    if not a.keep:
        shutil.rmtree(w, ignore_errors=True)


if __name__ == "__main__":
    main()

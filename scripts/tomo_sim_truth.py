# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulated tilt series with known CTF and alignment (truth set for TomoMotionCtf / TomoAlign evaluations).

    python scripts/tomo_sim_truth.py OUT_DIR --mdoc TILT_SCHEME.mdoc --models A.cif.gz B.cif.gz ... \
        [--name SIM_01] [--seed 1] [--n 3840] [--apix 1.35] [--thickness 1800] [--particles 300] [--gold 40] \
        [--defocus-um 4.0] [--hand -1] [--axis-true 84.3] [--tilt-offset 2.0] [--warp-a 3.0] [--quick]

The specimen is a slab of ice `thickness` Å thick (mid-plane z = 0 of the tomogram frame) holding copies of deposited
atomic models at random positions and orientations (atoms weighted by their electrons' excess over water), gold beads
(10 nm, mostly near the two surfaces) and a white, zero-mean ice texture (pseudo-atoms). The tilt scheme (angles,
acquisition order, dose per tilt, nominal axis and defocus) is read from a real .mdoc.

Image formation per tilt t (projection approximation, weak phase), in the RELION 5 geometry celeris uses: a point X
(Å) is seen at p = m_t [A_t X]_xy + s_t + w_t(p) with A_t = Rz(psi_t) Ry(theta_t), its defocus is
df0_t + hand x [A_t X]_z (+ the astigmatism of the image frame). Points are binned by their camera height into slabs
`dz` Å thick; each slab is splatted, Fourier transformed and multiplied by its own CTF, so the defocus gradient of a
tilted specimen and the CTF averaging through a thick one come out of the geometry. Then: atom form factor, envelope
(B), exposure filter for the tilt's pre-exposure and dose (Grant & Grigorieff 2015), detector MTF (pixel sinc), beam
attenuation exp(-thickness / (cos(tilt) mfp)), Poisson counts.

Truth per tilt (acquisition order) in SIM_truth.json: true tilt angle (nominal + offset + jitter), tilt axis (true +
jitter), shift s_t (Å, x_img = [A X]_xy + s), magnification, warp control points, defocus at the image centre on the
specimen mid-plane (U, V, angle: the value TomoMotionCtf / CTFFIND report) and at the tomogram origin, the hand,
thickness, dose. Written: SIM.st (int16 counts, tilts sorted by angle as IMOD stacks are), SIM.rawtlt (nominal
angles), SIM.order (nominal angle, pre-exposure), SIM.st.mdoc (ZValue sections with nominal angle, defocus, dose,
axis), SIM_truth.json, SIM_spec.json (the arguments; no paths).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

Z_OF = dict(H=1, C=6, N=7, O=8, P=15, S=16, MG=12, ZN=30, FE=26, K=19, NA=11, CL=17, CA=20, MN=25, SE=34)
PROTEIN_EXCESS = 0.25          # share of an atom's electrons above the water it displaces (0.43 vs 0.334 e/A^3)
PHASE_PER_E = 0.0195           # rad per excess e/A^2 projected (sigma 0.00065 rad/(V A) x ~30 V per e/A^3)
GOLD_E_PER_A3 = 4.3            # excess electron density of gold (A^-3)


def exposure_filter(k, pre, dose, kv=300.0):
    """Mean signal amplitude of a tilt exposed from pre to pre + dose e/A^2 (Grant & Grigorieff 2015 critical
    exposure; 0.8 x at 200 kV)."""
    ne = 0.245 * np.power(np.maximum(k, 1e-4), -1.665) + 2.81
    if kv < 250:
        ne = ne * 0.8
    a = 2 * ne
    return a / dose * (np.exp(-pre / a) - np.exp(-(pre + dose) / a))


def parse_mdoc(path):
    secs, cur, head = [], None, {}
    for line in open(path):
        s = line.strip()
        if s.startswith("[ZValue"):
            cur = {"ZValue": int(s.split("=")[1].strip(" ]"))}
            secs.append(cur)
        elif "=" in s and not s.startswith("["):
            k, _, v = s.partition("=")
            (cur if cur is not None else head)[k.strip()] = v.strip()
        elif s.startswith("[T =") and ("Tilt axis angle" in s or "TiltAxisAngle" in s):
            key = "Tilt axis angle =" if "Tilt axis angle" in s else "TiltAxisAngle ="
            head["axis"] = float(s.split(key)[1].replace(",", " ").split()[0])
    from datetime import datetime
    tilts = np.array([float(x["TiltAngle"]) for x in secs])
    try:
        t = [datetime.strptime(x["DateTime"], "%d-%b-%y  %H:%M:%S").timestamp() for x in secs]
        order = np.argsort(t, kind="stable")
    except Exception:
        order = np.arange(len(secs))
    dose = np.array([float(x.get("ExposureDose", 0) or 0) for x in secs])
    df = np.array([float(x.get("TargetDefocus", "nan")) for x in secs])
    apix = float(secs[0].get("PixelSpacing", "nan"))
    return dict(tilts=tilts[order], dose=dose[order], target_df=df[order], apix=apix, axis=head.get("axis"))


def bspline3(t):
    """Cubic B-spline weights (4,) per t in [0, 1): (n, 4)."""
    t = t[:, None]
    return torch.cat([(1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t ** 2 + 4) / 6, (-3 * t ** 3 + 3 * t ** 2 + 3 * t + 1) / 6,
                      t ** 3 / 6], 1)


def warp(p, coef, half):
    """Displacement (n, 2) A at image positions p (n, 2) A of a cubic B-spline field with control points coef
    (G, G, 2) spanning [-half, half] in x and y (clamped outside)."""
    G = coef.shape[0]
    h = 2 * half / (G - 3)
    out = torch.zeros_like(p)
    gx = ((p[:, 0] + half) / h).clamp(0, G - 3 - 1e-4)
    gy = ((p[:, 1] + half) / h).clamp(0, G - 3 - 1e-4)
    ix, iy = gx.floor().long(), gy.floor().long()
    wx, wy = bspline3(gx - ix), bspline3(gy - iy)
    for a in range(4):
        for b in range(4):
            c = coef[(iy + a).clamp(max=G - 1), (ix + b).clamp(max=G - 1)]
            out += (wy[:, a] * wx[:, b])[:, None] * c
    return out


def load_atoms(paths, rng):
    from celeris.modelval import read_model
    mols = []
    for p in paths:
        m = read_model(p)
        xyz = np.asarray(m.xyz, np.float32)
        z = np.array([Z_OF.get(str(e).upper(), 6) for e in m.element], np.float32) * PROTEIN_EXCESS
        xyz = xyz - (xyz * z[:, None]).sum(0) / z.sum()
        r = float(np.sqrt((xyz ** 2).sum(1)).max())
        mols.append(dict(xyz=xyz, q=z, r=r, name=os.path.basename(p).split(".")[0]))
    return mols


def random_rotations(n, rng):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def build_specimen(a, rng, half_x, half_y, dev):
    """Points (N, 3) A and weights (N,) excess electrons; gold separately (positions, weights)."""
    T = a.thickness
    pts, qs, placed = [], [], []
    mols = load_atoms(a.models, rng) if a.models else []
    n_tries = 0
    while mols and len(placed) < a.particles and n_tries < 50 * a.particles:
        n_tries += 1
        m = mols[rng.integers(len(mols))]
        c = np.array([rng.uniform(-half_x, half_x), rng.uniform(-half_y, half_y),
                      rng.uniform(-T / 2 + m["r"], T / 2 - m["r"]) if T > 2 * m["r"] else 0.0])
        if any(np.linalg.norm(c - pc) < 0.8 * (m["r"] + pr) for pc, pr, _ in placed):
            continue
        R = random_rotations(1, rng)[0].astype(np.float32)
        pts.append(m["xyz"] @ R.T + c.astype(np.float32))
        qs.append(m["q"])
        placed.append((c, m["r"], m["name"]))
    # ice texture: zero-mean white pseudo-atoms
    vol = (2 * half_x) * (2 * half_y) * T
    n_ice = int(vol / a.ice_a3)
    ice = np.c_[rng.uniform(-half_x, half_x, n_ice), rng.uniform(-half_y, half_y, n_ice),
                rng.uniform(-T / 2, T / 2, n_ice)].astype(np.float32)
    pts.append(ice)
    qs.append((rng.normal(size=n_ice) * a.ice_sigma).astype(np.float32))
    # gold: 10 nm beads, 70 % near a surface
    gold = []
    for _ in range(a.gold):
        rb = a.gold_nm * 5
        zc = (rng.choice([-1, 1]) * (T / 2 - rb - rng.uniform(0, 100)) if rng.random() < 0.7
              else rng.uniform(-T / 2 + rb, T / 2 - rb))
        gold.append([rng.uniform(-0.8 * half_x, 0.8 * half_x), rng.uniform(-0.8 * half_y, 0.8 * half_y), zc])
    P = torch.as_tensor(np.concatenate(pts), device=dev)
    Q = torch.as_tensor(np.concatenate(qs), device=dev)
    return P, Q, np.array(gold, np.float64).reshape(-1, 3), [(list(map(float, c)), n) for c, _, n in placed]


def gold_points(centres, r_a, dev, rng, per_a3=0.05):
    """Points uniformly inside the beads; weight = excess electrons each."""
    n = int(4 / 3 * math.pi * r_a ** 3 * per_a3)
    out = []
    for c in centres:
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        out.append(c + u * r_a * rng.random(n)[:, None] ** (1 / 3))
    if not out:
        return torch.zeros(0, 3, device=dev), torch.zeros(0, device=dev)
    P = torch.as_tensor(np.concatenate(out), dtype=torch.float32, device=dev)
    return P, torch.full((len(P),), GOLD_E_PER_A3 / per_a3, device=dev)


def splat(img, u, v, q):
    """Bilinear splat of weights q at pixel positions (u = column, v = row) into img (n, n) (in place)."""
    n = img.shape[0]
    x0, y0 = u.floor(), v.floor()
    fx, fy = u - x0, v - y0
    x0, y0 = x0.long(), y0.long()
    flat = img.view(-1)
    for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < n) & (yi >= 0) & (yi < n)
        flat.index_add_(0, (yi[ok] * n + xi[ok]), (q[ok] * w[ok]))


def render_tilt(P, Q, G, GQ, A, s, mag, coef, df0, astig, a, dev, optics, gen):
    """One tilt image: counts (n, n) int16 and the noiseless intensity's mean. P / Q: every point (gold included,
    its phase weight scaled by gold_phase); G / GQ: the gold points for the amplitude term."""
    n, apix = a.n, a.apix
    half = n * apix / 2
    At = torch.as_tensor(A, dtype=torch.float32, device=dev)
    sh = torch.as_tensor(s, dtype=torch.float32, device=dev)
    box_a = n * apix
    fy = torch.fft.fftfreq(n, d=1.0 / n, device=dev)
    fx = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32)
    sy, sx = (fy / box_a)[:, None], (fx / box_a)[None, :]
    s2 = sx * sx + sy * sy
    cos2 = torch.cos(2 * (torch.atan2(sy.expand_as(s2), sx.expand_as(s2)) - math.radians(astig[1])))
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    k3 = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2))
    base = -0.5 * math.pi * cs * lam ** 3 * s2 * s2 + k3 + math.pi * lam * 0.5 * astig[0] * cos2 * s2
    acc = torch.zeros(n, n // 2 + 1, dtype=torch.complex64, device=dev)

    def place(X):
        cam = X @ At.T
        p = mag * cam[:, :2] + sh
        p = p + warp(p, coef, half)
        return p[:, 0] / apix + n // 2, p[:, 1] / apix + n // 2, cam[:, 2]

    b = torch.empty(len(P), dtype=torch.int32, device=dev)
    for c0 in range(0, len(P), a.chunk):
        b[c0:c0 + a.chunk] = torch.floor((P[c0:c0 + a.chunk] @ At[2]) / a.dz).to(torch.int32)
    order = torch.argsort(b)
    bs = b[order]
    uniq, cnt = torch.unique_consecutive(bs, return_counts=True)
    del b, bs
    starts = (torch.cumsum(cnt, 0) - cnt).tolist()
    img = torch.zeros(n, n, device=dev)
    for bi, st, c in zip(uniq.tolist(), starts, cnt.tolist()):
        img.zero_()
        for c0 in range(st, st + c, a.chunk):
            idx = order[c0:min(st + c, c0 + a.chunk)]
            u, v, _ = place(P[idx])
            ok = (u > -2) & (u < n + 1) & (v > -2) & (v < n + 1)
            splat(img, u[ok], v[ok], Q[idx][ok] / apix ** 2)
        d = df0 + a.hand * (bi + 0.5) * a.dz
        acc += torch.fft.rfft2(img) * torch.sin(math.pi * lam * d * s2 + base)
    del order
    amp = torch.zeros(n, n, device=dev)                       # gold amplitude term (projected excess e/A^2)
    if len(G):
        u, v, _ = place(G)
        ok = (u > -2) & (u < n + 1) & (v > -2) & (v < n + 1)
        splat(amp, u[ok], v[ok], GQ[ok] / apix ** 2)
    k = torch.sqrt(s2)
    filt = (torch.exp(-(a.bfactor + a.atom_b) * s2 / 4)
            * torch.as_tensor(exposure_filter(k.cpu().numpy(), a._pre, a._dose, a.kv), dtype=torch.float32,
                              device=dev)
            * torch.sinc(fy[:, None] / n) * torch.sinc(fx[None, :] / n))
    contrast = 2 * PHASE_PER_E * torch.fft.irfft2(acc * filt, s=(n, n))
    if len(G):
        amp = torch.fft.irfft2(torch.fft.rfft2(amp) * filt, s=(n, n))
    I0 = a._dose * apix ** 2 * math.exp(-a.thickness / (max(math.cos(math.radians(a._theta)), 0.2) * a.mfp))
    inten = (I0 * (1 + contrast) * torch.exp(-a.gold_absorb * amp)).clamp_min(0)
    counts = torch.poisson(inten, generator=gen)
    return counts.clamp(max=32767).to(torch.int16).cpu().numpy(), float(inten.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--mdoc", required=True)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--name", default="SIM_01")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n", type=int, default=3840)
    ap.add_argument("--apix", type=float, default=1.35)
    ap.add_argument("--kv", type=float, default=300.0)
    ap.add_argument("--cs", type=float, default=2.7)
    ap.add_argument("--q0", type=float, default=0.07)
    ap.add_argument("--thickness", type=float, default=1800.0)
    ap.add_argument("--particles", type=int, default=300)
    ap.add_argument("--gold", type=int, default=40)
    ap.add_argument("--gold-nm", type=float, default=10.0)
    ap.add_argument("--gold-absorb", type=float, default=0.004, help="amplitude absorption per excess e/A^2 of gold")
    ap.add_argument("--gold-phase", type=float, default=0.1, help="gold's phase weight (x its excess electrons)")
    ap.add_argument("--ice-a3", type=float, default=2500.0, help="ice pseudo-atom volume (A^3 each)")
    ap.add_argument("--ice-sigma", type=float, default=20.0, help="ice pseudo-atom weight sd (excess electrons)")
    ap.add_argument("--defocus-um", type=float, default=0.0, help="target defocus (0: the mdoc's)")
    ap.add_argument("--df-jitter", type=float, default=200.0, help="per-tilt defocus error sd (A)")
    ap.add_argument("--df-sin", type=float, default=300.0, help="defocus change x sin(tilt) (A): eucentric error")
    ap.add_argument("--astig", type=float, default=500.0, help="astigmatism |U - V| (A)")
    ap.add_argument("--astig-angle", type=float, default=30.0)
    ap.add_argument("--hand", type=int, default=-1)
    ap.add_argument("--axis-true", type=float, default=None, help="true tilt axis (deg; default nominal - 0.7)")
    ap.add_argument("--axis-jitter", type=float, default=0.1)
    ap.add_argument("--tilt-offset", type=float, default=2.0, help="true - nominal tilt (deg), every tilt")
    ap.add_argument("--tilt-jitter", type=float, default=0.15)
    ap.add_argument("--shift-sd", type=float, default=150.0, help="per-tilt shift sd (A)")
    ap.add_argument("--mag-sd", type=float, default=0.001)
    ap.add_argument("--warp-a", type=float, default=3.0, help="local warp control-point sd (A)")
    ap.add_argument("--warp-grid", type=int, default=6, help="B-spline control points per side (>= 4)")
    ap.add_argument("--bfactor", type=float, default=40.0)
    ap.add_argument("--atom-b", type=float, default=10.0)
    ap.add_argument("--mfp", type=float, default=3500.0, help="inelastic mean free path (A), zero-loss filter")
    ap.add_argument("--dz", type=float, default=40.0)
    ap.add_argument("--chunk", type=int, default=20_000_000)
    ap.add_argument("--quick", action="store_true", help="every 4th tilt, n 1024 (a smoke test)")
    a = ap.parse_args()
    if a.quick:
        a.n = 1024
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    md = parse_mdoc(a.mdoc)
    nom = md["tilts"]
    if a.quick:
        nom = nom[::4]
    T = len(nom)
    dose_t = float(np.median(md["dose"])) if np.isfinite(md["dose"]).all() and md["dose"].max() > 0 else 3.0
    pre = np.arange(T) * dose_t
    target = a.defocus_um * 1e4 if a.defocus_um else abs(float(np.nanmedian(md["target_df"]))) * 1e4
    axis_nom = float(md["axis"]) if md["axis"] is not None else 85.0
    axis_true = a.axis_true if a.axis_true is not None else axis_nom - 0.7
    theta = nom + a.tilt_offset + rng.normal(0, a.tilt_jitter, T)
    psi = axis_true + rng.normal(0, a.axis_jitter, T)
    s = rng.normal(0, a.shift_sd, (T, 2)) + np.cumsum(rng.normal(0, 20, (T, 2)), 0)
    s -= s.mean(0)
    mag = 1 + rng.normal(0, a.mag_sd, T)
    G = max(4, a.warp_grid)
    coef = rng.normal(0, a.warp_a, (T, G, G, 2))
    from celeris.tomo_io import tilt_matrices
    A = tilt_matrices(np.zeros(T), theta, psi)
    # defocus at the image centre on the mid-plane (what per-tilt estimators report), and at the origin
    df_c = target + rng.normal(0, a.df_jitter, T) + a.df_sin * np.sin(np.radians(theta))
    zc = np.array([-(A[t, 2, :2] @ np.linalg.solve(A[t, :2, :2], s[t] / mag[t])) for t in range(T)])
    df_o = df_c - a.hand * zc
    ast = np.c_[a.astig + rng.normal(0, 40, T), a.astig_angle + rng.normal(0, 3, T)]
    from celeris.engine import Optics
    optics = Optics(voltage_kv=a.kv, cs_mm=a.cs, q0=a.q0)
    half = a.n * a.apix / 2
    th_max = math.radians(min(70.0, float(np.max(np.abs(theta)))))
    half_x = (half * 1.45 + a.thickness / 2 * math.sin(th_max)) / math.cos(th_max)
    t0 = time.time()
    P, Q, gold_c, placed = build_specimen(a, rng, half_x, half * 1.45, dev)
    Gp, GQ = gold_points(gold_c, a.gold_nm * 5, dev, rng)
    P, Q = torch.cat([P, Gp]), torch.cat([Q, GQ * a.gold_phase])
    print(f"specimen: {len(P):,} points, {len(placed)} particles, {len(gold_c)} beads ({time.time() - t0:.0f} s)",
          flush=True)
    os.makedirs(a.out, exist_ok=True)
    imgs = np.zeros((T, a.n, a.n), np.int16)
    means = np.zeros(T)
    for t in range(T):
        a._pre, a._dose, a._theta = pre[t], dose_t, theta[t]
        imgs[t], means[t] = render_tilt(P, Q, Gp, GQ, A[t], s[t], mag[t],
                                        torch.as_tensor(coef[t], dtype=torch.float32, device=dev), df_o[t],
                                        ast[t], a, dev, optics, gen)
        print(f"tilt {t + 1}/{T} {nom[t]:+5.1f}: df {df_c[t]:.0f} A, mean {means[t]:.2f} ({time.time() - t0:.0f} s)",
              flush=True)
    import mrcfile
    by_angle = np.argsort(nom, kind="stable")
    base = os.path.join(a.out, a.name)
    with mrcfile.new(base + ".st", overwrite=True) as m:
        m.set_data(imgs[by_angle])
        m.voxel_size = a.apix
    np.savetxt(base + ".rawtlt", nom[by_angle], fmt="%.2f")
    np.savetxt(base + ".order", np.c_[nom, pre], fmt="%.2f")
    with open(base + ".st.mdoc", "w") as f:
        f.write(f"PixelSpacing = {a.apix}\nVoltage = {a.kv:g}\nImageFile = {a.name}.st\nImageSize = {a.n} {a.n}\n"
                f"DataMode = 1\n\n[T = Tilt axis angle = {axis_nom:.1f}, binning = 1  spot = 9  camera = 0]\n\n")
        for z, t in enumerate(by_angle):
            f.write(f"[ZValue = {z}]\nTiltAngle = {nom[t]:.2f}\nExposureDose = {dose_t:.3f}\nPixelSpacing = {a.apix}\n"
                    f"TargetDefocus = {-target / 1e4:.2f}\nPriorRecordDose = {pre[t]:.3f}\n\n")
    truth = dict(name=a.name, apix=a.apix, n=a.n, kv=a.kv, cs_mm=a.cs, q0=a.q0, hand=a.hand,
                 thickness_a=a.thickness, dose_per_tilt=dose_t, axis_nominal=axis_nom, axis_true=axis_true,
                 target_defocus_a=target, gold=[list(map(float, g)) for g in gold_c], particles=placed,
                 warp_grid=G, warp_half_a=half,
                 tilts=[dict(order=int(t), z_value=int(np.where(by_angle == t)[0][0]), nominal=float(nom[t]),
                             tilt=float(theta[t]), axis=float(psi[t]), shift_a=list(map(float, s[t])),
                             mag=float(mag[t]), pre_exposure=float(pre[t]), dose=dose_t,
                             defocus_centre=float(df_c[t]), defocus_origin=float(df_o[t]),
                             defocus_u=float(df_c[t] + ast[t, 0] / 2), defocus_v=float(df_c[t] - ast[t, 0] / 2),
                             astig=float(ast[t, 0]), astig_angle=float(ast[t, 1] % 180), mean_counts=float(means[t]),
                             warp=coef[t].round(3).tolist()) for t in range(T)])
    json.dump(truth, open(base + "_truth.json", "w"), indent=1)
    spec = {k: v for k, v in vars(a).items() if not k.startswith("_") and k not in ("out", "mdoc", "models")}
    spec["models"] = [os.path.basename(m).split(".")[0] for m in a.models]
    json.dump(spec, open(base + "_spec.json", "w"), indent=1)
    print(f"written {base}.st ({T} tilts, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()

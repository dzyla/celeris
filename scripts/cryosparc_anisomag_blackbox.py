# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Black-box measurement of the convention of cryoSPARC's ctf/anisomag (Global CTF Refinement's anisotropic
magnification), on cryoSPARC's own outputs: the evidence for optics.relion_row_from_cryosparc's rlnMagMat = I + anisomag
(the projection sampled at q = M k, k the detector frequency) and for the CTF frame Celeris reads with it.

Per particle, the image's spectrum x(k) (Celeris's reading of the stack: sources.CryosparcSource, rfft2, Fourier-cropped
to --box) is compared with a model m(k) = sin(chi(q_c)) exp(i phi(q_c)) P(q_p) exp(-2 pi i k.t / box) of the OTHER half
map (cryoSPARC's half A / B times its mask; the particle's alignments3D/split picks the half it did not enter), P the
central slice at Celeris's import of the .cs's pose (CryosparcSource.poses), q_p = M_p k and q_c = M_c k. chi: defocus,
astigmatism, Cs (ctf/cs_mm) and ctf/tetra_A; phi: ctf/tilt_A and ctf/trefoil_A (optics.py's measured field model). The
score per particle and resolution band is the normalised correlation Re sum x conj(m) / sqrt(sum |x|^2 sum |m|^2); each
arm's gain over the arm with no magnification (M_p = M_c = I) is the mean of the per-particle differences (paired: the
same images), with its standard error.

Arms: the magnification matrix M from A = ctf/anisomag (2 x 2, row by row) as I + A, I - A, I + A^T, (I + A)^-1,
I + S A S (off-diagonal sign flipped, S = diag(1, -1)), I + P A P (x and y swapped), I - S A S; each applied to the
projection and the CTF (proj+ctf), the projection only, or the CTF only. A scale scan of one convention (--scan, I + f A
at f = 0 ... 5: the positive control, the score should peak at f = 1), the aberration fields zeroed / sign-flipped at
that convention, and Celeris's own import of the .cs (relion_row_from_cryosparc -> relion_import -> defocus_rows: the
projection at fit.mag k, the odd phase as fitted at k, the defocus in the detector frame, the quartic at ctf_mag k).

    python scripts/cryosparc_anisomag_blackbox.py measure --cs J_particles.cs --half-a H_A.mrc --half-b H_B.mrc \
        --mask MASK.mrc --box 372 --n 6000 --work DIR
    python scripts/cryosparc_anisomag_blackbox.py report --case case_A --work DIR [--out record.json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

BANDS_A = (20.0, 8.0, 5.0, 4.0, 3.5, 3.0, 2.7, 2.4, 0.0)        # band edges in A (0: Nyquist)
SCAN = (0.5, 0.75, 1.25, 1.5, 2.0, 3.0, 5.0)


def mags(A: np.ndarray) -> dict:
    """The candidate matrices M (projection / CTF sampled at M k) of A = anisomag (2 x 2)."""
    I, S, P = np.eye(2), np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [1.0, 0.0]])
    return {"I+A": I + A, "I-A": I - A, "I+A^T": I + A.T, "inv(I+A)": np.linalg.inv(I + A),
            "I+SAS": I + S @ A @ S, "I+PAP": I + P @ A @ P, "I-SAS": I - S @ A @ S}


def arm_table(A: np.ndarray, scan: str, A_mean: np.ndarray) -> dict:
    """name -> dict(p = M_proj, c = M_ctf, odd = (tilt sign, trefoil sign), even = (tetra sign, cs mode)), for one
    exposure group's A; A_mean: the particle-weighted mean over the groups (one matrix for every group)."""
    I = np.eye(2)
    base = dict(odd=(1, 1), even=(1, "given"))
    arms = {"zero": dict(p=I, c=I, **base), "I+mean(A) proj+ctf": dict(p=I + A_mean, c=I + A_mean, **base)}
    for n, M in mags(A).items():
        arms[f"{n} proj+ctf"] = dict(p=M, c=M, **base)
        arms[f"{n} proj only"] = dict(p=M, c=I, **base)
        arms[f"{n} ctf only"] = dict(p=I, c=M, **base)
    fam, mode = scan.split(":")                       # e.g. "I+A:proj+ctf"
    sign = {"I+A": 1.0, "I-A": -1.0}[fam]
    for f in SCAN:
        M = I + sign * f * A
        arms[f"scan {fam} x{f:g}"] = dict(p=M if mode != "ctf only" else I, c=M if mode != "proj only" else I, **base)
    M = I + sign * A
    pc = dict(p=M if mode != "ctf only" else I, c=M if mode != "proj only" else I)
    for n, odd, even in (("odd zero", (0, 0), (1, "given")), ("tilt flipped", (-1, 1), (1, "given")),
                         ("trefoil flipped", (1, -1), (1, "given")), ("odd flipped", (-1, -1), (1, "given")),
                         ("tetra zero", (1, 1), (0, "given")), ("tetra flipped", (1, 1), (-1, "given")),
                         ("Cs nominal 2.7", (1, 1), (1, "nominal")),
                         ("aberrations zero", (0, 0), (0, "nominal"))):
        arms[f"aberr {n}"] = dict(**pc, odd=odd, even=even)
    return arms


def measure(a):
    import torch
    from celeris import sources
    from celeris.abinitio import Volume, euler_to_matrix
    from celeris.engine import Optics, freqs, ft_resize
    from celeris.jobs_refine3d import map_to_box
    from celeris.maputil import read_mrc
    from celeris.optics import _cs_quartic_basis, ctf_phase, defocus_rows, relion_import
    log = lambda *x: print(*x, flush=True)                                    # noqa: E731
    os.makedirs(a.work, exist_ok=True)
    dev = torch.device("cuda:0")
    src = sources.CryosparcSource(a.cs, project_dir=a.project_dir)
    cs = src.cs
    N0 = src.N
    rows_opt = src.blocks["optics"].to_dict("records")
    split = cs["alignments3D/split"].astype(np.int64) % 2
    rng = np.random.default_rng(a.seed)
    pick = np.sort(np.concatenate([rng.choice(np.flatnonzero(split == h), a.n // 2, replace=False) for h in (0, 1)]))
    # Celeris's own import of the fields (whole set's optics table), per picked particle
    og = src.optics_group
    groups = np.unique(og)
    by = {int(r["rlnOpticsGroup"]): r for r in rows_opt}
    idx_rows = {i: by[int(g)] for i, g in enumerate(groups)}
    gidx_all = np.searchsorted(groups, og)
    B, apix = src.box, src.apix
    imp = relion_import(idx_rows, src.optics, 1 / (2 * apix), {i: int((gidx_all == i).sum()) for i in idx_rows})
    ctf_imp = defocus_rows(src.ctf, gidx_all, imp, src.optics) if imp is not None else src.ctf.copy()
    per_all_aniso = np.asarray(src.cs["ctf/anisomag"], np.float64).reshape(N0, 4)
    src.subset(pick)
    cs = src.cs
    n = src.N
    gidx = gidx_all[pick]
    ctf_imp = ctf_imp[pick]
    poses = src.poses()
    half = poses["half"]
    b = a.box
    box_a = B * apix
    log(f"[setup] {N0} particles, {n} picked (half sets {np.bincount(half).tolist()}), box {B} -> {b}, "
        f"{box_a / b:.4f} A/px, Nyquist {2 * box_a / b:.3f} A")

    def per(name, k):
        return np.asarray(cs[name], np.float64).reshape(n, k)
    A_all = per("ctf/anisomag", 4)
    if np.ptp(A_all, 0).max() > 1e-9:
        log("[setup] note: anisomag differs between particles: each exposure group's own (median) in the arms")
    tilt, tref, tetra, csmm = per("ctf/tilt_A", 2), per("ctf/trefoil_A", 2), per("ctf/tetra_A", 4), per("ctf/cs_mm", 1)
    kv, q0 = float(cs["ctf/accel_kv"][0]), float(cs["ctf/amp_contrast"][0])
    Amed = np.median(A_all, 0).reshape(2, 2)
    A_mean = np.mean(per_all_aniso, 0).reshape(2, 2)          # (particle-weighted over the whole set's groups)
    A_grp = {int(g): np.median(A_all[gidx == g], 0).reshape(2, 2) for g in np.unique(gidx)}
    arms = arm_table(Amed, a.scan, A_mean)
    names = list(arms)
    # Celeris import arm
    M_imp = np.asarray(imp["fit"].mag, np.float64) if imp is not None and imp["mag_applied"] else np.eye(2)
    names.append("celeris import")
    log(f"[setup] anisomag (median) {Amed.ravel().round(6).tolist()}; Celeris import mag {M_imp.ravel().round(6).tolist()}"
        f" (applied {bool(imp and imp['mag_applied'])}); {len(names)} arms")

    # images: read once, cropped spectra on the host
    t0 = time.perf_counter()
    X = torch.empty((n, b, b // 2 + 1), dtype=torch.complex64)
    for rows, imgs in src.chunks():
        t = torch.as_tensor(np.ascontiguousarray(imgs), device=dev).float()
        X[torch.as_tensor(rows)] = ft_resize(torch.fft.rfft2(t, norm="forward"), b).cpu()
    log(f"[images] {n} read in {time.perf_counter() - t0:.0f} s")

    fy, fx = freqs(b, dev)
    KX = fx[None, :].expand(b, -1).reshape(-1)
    KY = fy[:, None].expand(-1, b // 2 + 1).reshape(-1)
    s_k = torch.sqrt(KX ** 2 + KY ** 2)
    shell = torch.round(s_k).long()
    nyq = b // 2
    keep = (shell >= 1) & (shell < nyq)
    w = torch.where(KX == 0, 0.5, 1.0)[keep]
    KXk, KYk, shk = KX[keep], KY[keep], shell[keep]
    res_a = box_a / torch.clamp(s_k[keep], min=1e-6)
    edges = [e for e in BANDS_A[:-1] if e > 2 * box_a / b] + [2 * box_a / b * 0.999]
    band = torch.full_like(shk, -1)
    for i in range(len(edges) - 1):
        band[(res_a <= edges[i]) & (res_a > edges[i + 1])] = i
    nb_ = len(edges) - 1
    lam = Optics(kv, 2.7, q0).wavelength
    ph = 2 * math.pi / box_a
    qcache = {}

    def ctf_model(p_rows, M, odd_s, even_s, cs_rows, tilt_r, tref_r, tetra_r):
        """sin(chi) exp(i phi) at q = M k for rows (nb, ...): (nb, F) complex."""
        Mt = torch.as_tensor(M, dtype=torch.float32, device=dev)
        qx, qy = Mt[0, 0] * KXk + Mt[0, 1] * KYk, Mt[1, 0] * KXk + Mt[1, 1] * KYk
        out = []
        cmode = even_s[1]
        for cval in np.unique(cs_rows if cmode == "given" else [2.7]):
            sel = np.flatnonzero(cs_rows == cval) if cmode == "given" else np.arange(len(p_rows))
            chi, _ = ctf_phase(p_rows[sel], Optics(kv, float(cval), q0), qx, qy, box_a)
            out.append((sel, chi))
        chi = torch.empty((len(p_rows), len(KXk)), device=dev)
        for sel, c in out:
            chi[torch.as_tensor(sel, device=dev)] = c
        sx, sy = qx / box_a, qy / box_a
        if even_s[0]:
            key = tuple(np.round(np.asarray(M).ravel(), 12))
            if key not in qcache:
                qcache[key] = torch.as_tensor(_cs_quartic_basis(sx.double().cpu().numpy(), sy.double().cpu().numpy(),
                                                                lam)[:, 1:], dtype=torch.float32, device=dev)  # (F, 4)
            Bq = qcache[key]
            chi = chi + even_s[0] * (tetra_r @ Bq.T)
        z = torch.sin(chi).to(torch.complex64)
        if odd_s[0] or odd_s[1]:
            s2 = sx * sx + sy * sy
            l2 = 2 * math.pi * lam ** 2
            phi = (odd_s[0] * l2 * s2[None] * (tilt_r[:, :1] * sx[None] + tilt_r[:, 1:] * sy[None])
                   + odd_s[1] * l2 / 3 * (tref_r[:, :1] * (sx ** 3 - 3 * sx * sy ** 2)[None]
                                          + tref_r[:, 1:] * (3 * sx ** 2 * sy - sy ** 3)[None]))
            z = z * torch.exp(1j * phi)
        return z

    def celeris_rows(r):
        """Celeris's import of the fields for rows r: sin(chi) exp(i phi) at the detector's k (nb, F)."""
        p = torch.as_tensor(ctf_imp[r], dtype=torch.float32, device=dev)
        p[:, 4], p[:, 5] = 0.0, 1.0
        if imp is None:
            o = Optics(kv, src.optics.cs_mm, q0)
        else:
            o = Optics(kv, src.optics.cs_mm, q0, even_u4=tuple(imp["even_u4"]), even_s_max=imp["even_s_max"],
                       ctf_mag=tuple(M_imp.ravel()) if imp["mag_applied"] else ())
        chi, _ = ctf_phase(p, o, KXk, KYk, box_a)
        z = torch.sin(chi).to(torch.complex64)
        if imp is not None:
            fit = imp["fit"]
            u = s_k[keep] / box_a / fit.s_max
            th = torch.atan2(KYk, KXk)
            odd = torch.stack([fit.odd_phase(u, th, g) for g in range(len(fit.odd))])     # (G, F)
            z = z * torch.exp(1j * odd[torch.as_tensor(gidx[r], device=dev)])
        return z

    num = np.zeros((n, nb_, len(names)), np.float64)
    xx = np.zeros((n, nb_), np.float64)
    mm = np.zeros((n, nb_, len(names)), np.float64)
    pnum = np.zeros((len(names), nyq), np.float64)
    pxx = np.zeros(nyq, np.float64)
    pmm = np.zeros((len(names), nyq), np.float64)
    hA, apA = read_mrc(a.half_a)
    hB, _ = read_mrc(a.half_b)
    mask = read_mrc(a.mask)[0] if a.mask else 1.0
    rot = torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]), torch.as_tensor(poses["psi"])
    Aall = euler_to_matrix(*rot).float()
    tsh = torch.as_tensor(np.stack([poses["shift_x_a"], poses["shift_y_a"]], 1)).float()
    p_all = torch.as_tensor(src.ctf, dtype=torch.float32)
    p_all[:, 4], p_all[:, 5] = 0.0, 1.0
    log(f"[setup] {len(A_grp)} exposure group(s) among the picked particles; mean anisomag "
        f"{A_mean.ravel().round(6).tolist()}")
    t0 = time.perf_counter()
    for h in (0, 1):
        rows_h = np.flatnonzero(half == h)
        ref = hB if h == 0 else hA                                   # the half map the particle did not enter
        v = map_to_box(ref * mask, apA, b, box_a / b)
        vol = Volume(b, dev, pad=2, spectrum=False)
        vol.set_real(v)
        del v
        torch.cuda.empty_cache()
        log(f"[score] half {h}: {len(rows_h)} particles against half {'B' if h == 0 else 'A'}; GPU free "
            f"{torch.cuda.mem_get_info()[0] / 1e9:.1f} GB")
        batches = [rows_h[gidx[rows_h] == g][i:i + a.batch] for g in A_grp
                   for i in range(0, int((gidx[rows_h] == g).sum()), a.batch)]
        for bi, r in enumerate(batches):
            arms = arm_table(A_grp[int(gidx[r[0]])], a.scan, A_mean)     # (this group's A)
            pkeys = {}
            for nm in names[:-1]:
                pkeys.setdefault(tuple(np.round(arms[nm]["p"].ravel(), 12)), arms[nm]["p"])
            pkeys.setdefault(tuple(np.round(M_imp.ravel(), 12)), M_imp)
            rt = torch.as_tensor(r)
            x = X[rt].to(dev).reshape(len(r), -1)[:, keep]
            Ab = Aall[rt].to(dev)
            tb = tsh[rt].to(dev)
            shift = torch.exp(-1j * ph * (KXk[None] * tb[:, :1] + KYk[None] * tb[:, 1:]))
            proj = {}
            for key, M in pkeys.items():
                vol.mag = None if np.allclose(M, np.eye(2), atol=0, rtol=0) else \
                    torch.as_tensor(M, dtype=torch.float32, device=dev)
                proj[key] = vol.project(Ab).reshape(len(r), -1)[:, keep] * shift
            vol.mag = None
            pr = p_all[rt].to(dev)
            cs_r = csmm[r, 0]
            ti, tr_, te = (torch.as_tensor(z[r], dtype=torch.float32, device=dev) for z in (tilt, tref, tetra))
            xw = (x.abs() ** 2) * w
            xxb = torch.zeros((len(r), nb_), device=dev, dtype=torch.float64)
            bsel = band >= 0
            xxb.index_add_(1, band[bsel], xw[:, bsel].double())
            xx[r] = xxb.cpu().numpy()
            pxx_ = torch.zeros(nyq, device=dev, dtype=torch.float64).index_add_(0, shk, xw.sum(0).double())
            pxx[:] += pxx_.cpu().numpy()
            for ai, nm in enumerate(names):
                if nm == "celeris import":
                    m = celeris_rows(r) * proj[tuple(np.round(M_imp.ravel(), 12))]
                else:
                    ar = arms[nm]
                    m = ctf_model(pr, ar["c"], ar["odd"], ar["even"], cs_r, ti, tr_, te) * \
                        proj[tuple(np.round(ar["p"].ravel(), 12))]
                cr = (x.conj() * m).real * w
                mw = (m.abs() ** 2) * w
                nb_t = torch.zeros((len(r), nb_), device=dev, dtype=torch.float64).index_add_(1, band[bsel],
                                                                                               cr[:, bsel].double())
                mb_t = torch.zeros((len(r), nb_), device=dev, dtype=torch.float64).index_add_(1, band[bsel],
                                                                                               mw[:, bsel].double())
                num[r, :, ai], mm[r, :, ai] = nb_t.cpu().numpy(), mb_t.cpu().numpy()
                pnum[ai] += torch.zeros(nyq, device=dev, dtype=torch.float64).index_add_(
                    0, shk, cr.sum(0).double()).cpu().numpy()
                pmm[ai] += torch.zeros(nyq, device=dev, dtype=torch.float64).index_add_(
                    0, shk, mw.sum(0).double()).cpu().numpy()
            del proj, x
            if bi % 20 == 0:
                log(f"[score] half {h}: batch {bi + 1} / {len(batches)} ({time.perf_counter() - t0:.0f} s)")
        del vol
        torch.cuda.empty_cache()
    arms0 = arm_table(Amed, a.scan, A_mean)
    np.savez_compressed(os.path.join(a.work, "scores.npz"), num=num.astype(np.float32), xx=xx.astype(np.float32),
                        mm=mm.astype(np.float32), pnum=pnum, pxx=pxx, pmm=pmm, names=np.array(names),
                        edges=np.array(edges), half=half, box_a=box_a, b=b)
    meta = dict(n=int(n), n_total=int(N0), box=int(B), apix=float(apix), b=int(b), box_a=float(box_a),
                nyquist_a=float(2 * box_a / b), anisomag=Amed.ravel().tolist(), anisomag_mean=A_mean.ravel().tolist(),
                anisomag_groups={str(g): A_grp[g].ravel().tolist() for g in A_grp},
                tilt_A=np.median(tilt, 0).tolist(), trefoil_A=np.median(tref, 0).tolist(),
                tetra_A=np.median(tetra, 0).tolist(), cs_mm=float(np.median(csmm)), kv=kv,
                celeris_import_mag=M_imp.ravel().tolist(), celeris_import_applied=bool(imp and imp["mag_applied"]),
                celeris_rows=[{k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                               for k, v in r_.items() if k.startswith("rlnMag") or k.startswith("rlnBeam")}
                              for r_ in rows_opt],
                arms_at_median={nm: (dict(p=arms0[nm]["p"].ravel().tolist(), c=arms0[nm]["c"].ravel().tolist(),
                                odd=list(arms0[nm]["odd"]), even=list(arms0[nm]["even"])) if nm in arms0 else "import")
                      for nm in names},
                scan=a.scan, seconds=float(time.perf_counter() - t0))
    with open(os.path.join(a.work, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    log("[done]")


def report(a):
    from public_record import public_arguments
    d = np.load(os.path.join(a.work, "scores.npz"))
    with open(os.path.join(a.work, "meta.json")) as fh:
        meta = json.load(fh)
    names = [str(s) for s in d["names"]]
    edges = np.maximum(d["edges"], meta["nyquist_a"] * 0.999)   # (an edge finer than Nyquist: that band is empty)
    num, xx, mm = d["num"].astype(np.float64), d["xx"].astype(np.float64), d["mm"].astype(np.float64)
    c = num / np.sqrt(np.clip(xx[:, :, None] * mm, 1e-300, None))          # (n, bands, arms)
    z = names.index("zero")
    sgn = float(np.sign(np.mean(c[:, 1, z])))                              # contrast: the images' sign vs the model
    c *= sgn
    n = c.shape[0]
    bands = [f"{edges[i]:.2f}-{edges[i + 1]:.2f} A" for i in range(len(edges) - 1)]
    out = {}
    for ai, nm in enumerate(names):
        dlt = c[:, :, ai] - c[:, :, z]
        out[nm] = dict(mean_cc=[round(float(v), 5) for v in c[:, :, ai].mean(0)],
                       gain_vs_zero=[round(float(v), 5) for v in dlt.mean(0)],
                       gain_se=[round(float(v), 5) for v in dlt.std(0, ddof=1) / math.sqrt(n)])
    # the scan, aberration and import arms against the scanned convention at f = 1 (paired, the same images)
    ref = a.ref or f"{meta.get('scan', 'I+A:proj+ctf').split(':')[0]} {meta.get('scan', 'I+A:proj+ctf').split(':')[1]}"
    r_ = names.index(ref)
    vs_ref = {}
    for ai, nm in enumerate(names):
        if nm.startswith(("aberr", "scan")) or nm in ("celeris import", "zero"):
            dlt = c[:, :, ai] - c[:, :, r_]
            vs_ref[nm] = dict(gain=[round(float(v), 5) for v in dlt.mean(0)],
                              se=[round(float(v), 5) for v in dlt.std(0, ddof=1) / math.sqrt(n)])
    # pooled FRC per shell (all particles summed)
    frc = sgn * d["pnum"] / np.sqrt(np.clip(d["pxx"][None] * d["pmm"], 1e-300, None))
    hi = [i for i, e in enumerate(edges[:-1]) if e <= 5.0]                  # bands at 5 A and finer
    summ = {nm: dict(gain_5A_to_nyquist=round(float(np.mean([out[nm]["gain_vs_zero"][i] for i in hi])), 5),
                     z_3_to_5A=None) for nm in names}
    for nm in names:
        ai = names.index(nm)
        sel = [i for i, e in enumerate(edges[:-1]) if 3.0 <= e <= 5.0]
        dlt = (c[:, sel, ai] - c[:, sel, z]).mean(1)
        summ[nm]["gain_3_to_5A"] = round(float(dlt.mean()), 5)
        summ[nm]["z_3_to_5A"] = round(float(dlt.mean() / (dlt.std(ddof=1) / math.sqrt(n) + 1e-30)), 1)
    rank = sorted(names, key=lambda k: -summ[k]["gain_5A_to_nyquist"])
    rec = dict(arguments=public_arguments(a, case=a.case),
               method="per-particle normalised correlation of the image with the CTF-modulated projection of the other "
                      "half map (cryoSPARC's, masked) at cryoSPARC's poses as Celeris imports them; arms differ only in "
                      "the magnification matrix M (projection and / or CTF sampled at M k) or the aberration fields",
               particles=n, particles_total=meta["n_total"], box=meta["box"], apix=meta["apix"], working_box=meta["b"],
               nyquist_a=round(meta["nyquist_a"], 3), contrast_sign=sgn,
               fields=dict(anisomag=meta["anisomag"], tilt_A=meta["tilt_A"], trefoil_A=meta["trefoil_A"],
                           tetra_A=meta["tetra_A"], cs_mm=meta["cs_mm"], kv=meta["kv"]),
               celeris_import=dict(mag=meta["celeris_import_mag"], applied=meta["celeris_import_applied"]),
               bands=bands, ranking_by_gain_5A_to_nyquist=rank, summary=summ, arms=out,
               reference_arm=ref, vs_reference=vs_ref,
               pooled_frc_shells=dict(res_a=[round(float(meta["box_a"] / s), 3) if s else None
                                              for s in range(frc.shape[1])],
                                      frc={nm: [round(float(v), 5) for v in frc[i]] for i, nm in enumerate(names)}))
    txt = json.dumps(rec, indent=1)
    if a.out:
        with open(a.out, "w") as fh:
            fh.write(txt)
    print(f"{'arm':28s} " + " ".join(f"{b_:>14s}" for b_ in bands))
    for nm in rank:
        print(f"{nm:28s} " + " ".join(f"{g:+.4f}({s:.4f})" for g, s in zip(out[nm]['gain_vs_zero'],
                                                                         out[nm]['gain_se'])))
    print("zero mean cc:", out["zero"]["mean_cc"])
    print(f"vs {ref}:")
    for nm, v in vs_ref.items():
        print(f"{nm:28s} " + " ".join(f"{g:+.4f}({s:.4f})" for g, s in zip(v['gain'], v['se'])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--cs", required=True)
    m.add_argument("--project-dir")
    m.add_argument("--half-a", required=True)
    m.add_argument("--half-b", required=True)
    m.add_argument("--mask")
    m.add_argument("--box", type=int, required=True)
    m.add_argument("--n", type=int, default=6000)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--batch", type=int, default=32)
    m.add_argument("--scan", default="I+A:proj+ctf")
    m.add_argument("--work", required=True)
    r = sub.add_parser("report")
    r.add_argument("--case", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--out")
    r.add_argument("--ref", help="the arm the scan / aberration arms are compared with (default: --scan at f = 1)")
    a = ap.parse_args()
    measure(a) if a.cmd == "measure" else report(a)


if __name__ == "__main__":
    main()

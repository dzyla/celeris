# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Imported tilt-series alignments (TomoImport `alignments`, celeris/tomo_external.py) checked on real data.

  roundtrip  an aligned tilt-series job of a project (TomoAlign, or an aligned TomoImport) exported to AreTomo .aln,
             IMOD .xf / .tlt / tilt.com and Warp .xml / .tomostar, each imported again onto the same tilt images
             (TomoImport with that job as `tilts`), each reconstructed with the same TomoReconstruct settings: the
             tomograms' correlation and FSC against the original alignment's (1 = the same reconstruction)
  compare    two tomograms (e.g. a Celeris reconstruction from an imported alignment and the other program's own
             reconstruction): the second brought onto the first by the axis permutation / sign and translation of
             best correlation at --lowpass Å (both binned to --apix), then their NCC and FSC by shell

usage: python scripts/tomo_external_eval.py roundtrip PROJECT --job N --out DIR [--apix 10] [--case case_01] [--json R]
       python scripts/tomo_external_eval.py compare A.mrc B.mrc [--apix 13.48] [--lowpass 40] [--json R]
Records keep no paths (scripts/public_record.public_arguments).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------ export
def export_alignment(project, job, out: str) -> dict:
    """Every aligned series of a job written in the three formats under out/{aretomo,imod,warp}."""
    from celeris import tomo_external as te
    from celeris.tomo_io import TiltSeriesSet
    ts = TiltSeriesSet.load(project, job)
    files = {}
    for i, ser in enumerate(ts.series):
        if not ser.get("aligned"):
            continue
        tab = ts.table(i)
        shape, apix = te.image_shape_of(project, ts, i)
        ny, nx = shape
        en = tab["enabled"].to_numpy(bool)
        t = tab[en]
        sh = np.c_[t["x_shift_a"], t["y_shift_a"]].astype(np.float64)
        order = np.argsort(t["tilt_deg"].to_numpy(), kind="stable")            # the programs' usual order: by angle
        t, sh = t.iloc[order], sh[order]
        name = ser["name"]
        te.write_aln(os.path.join(out, "aretomo", f"{name}.aln"), t["y_tilt"].to_numpy(), t["z_rot"].to_numpy(),
                     sh / apix, (nx, ny))
        te.write_imod(os.path.join(out, "imod"), name, t["y_tilt"].to_numpy(), t["z_rot"].to_numpy(), sh / apix,
                      x_tilt=t["x_tilt"].to_numpy(), image_px=(nx, ny), raw_tilt_deg=t["tilt_deg"].to_numpy())
        movies = [os.path.basename(m) for m in t["micrograph"]] if "micrograph" in t else [f"{name}_{k}" for k in range(len(t))]
        df = t[["defocus_u", "defocus_v", "defocus_angle"]].to_numpy(np.float64) if "defocus_u" in t else None
        te.write_warp(os.path.join(out, "warp"), name, t["y_tilt"].to_numpy(), t["z_rot"].to_numpy(), sh, movies,
                      t["pre_exposure"].to_numpy(), x_tilt=t["x_tilt"].to_numpy(), image_a=(nx * apix, ny * apix),
                      defocus=df, apix=apix, kv=ser["kv"], cs_mm=ser["cs_mm"], amp_contrast=ser["amp_contrast"])
        files[name] = dict(tilts=int(len(t)), apix=apix, shape=[ny, nx])
    return files


# ------------------------------------------------------------------------------------------------ volumes
def load(path: str):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        return np.asarray(m.data, np.float32), float(m.voxel_size.x)


def rebin(v: np.ndarray, apix: float, want: float) -> np.ndarray:
    """v Fourier-cropped to voxel `want` (want >= apix)."""
    if abs(want - apix) < 1e-3 * apix:
        return v
    f = np.fft.fftshift(np.fft.fftn(v))
    n = np.array(v.shape)
    m = np.maximum(2, (np.round(n * apix / want / 2) * 2).astype(int))
    c = n // 2
    sl = tuple(slice(ci - mi // 2, ci - mi // 2 + mi) for ci, mi in zip(c, m))
    return np.real(np.fft.ifftn(np.fft.ifftshift(f[sl]))).astype(np.float32) * float(np.prod(m) / np.prod(n))


def lowpass(v: np.ndarray, apix: float, res: float) -> np.ndarray:
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n, apix) for n in v.shape], indexing="ij")))
    return np.real(np.fft.ifftn(np.fft.fftn(v) * np.exp(-0.5 * (k * res) ** 2 * 4))).astype(np.float32)


def fsc(a: np.ndarray, b: np.ndarray, apix: float, nbins: int = 20):
    fa, fb = np.fft.fftn(a - a.mean()), np.fft.fftn(b - b.mean())
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n, apix) for n in a.shape], indexing="ij")))
    edges = np.linspace(0, 0.5 / apix, nbins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (k >= lo) & (k < hi)
        if lo == 0:
            m &= k > 0
        num = np.real(np.sum(fa[m] * np.conj(fb[m])))
        den = np.sqrt(np.sum(np.abs(fa[m]) ** 2)) * np.sqrt(np.sum(np.abs(fb[m]) ** 2))
        out.append((float(1 / hi), float(num / den) if den > 0 else float("nan")))
    return out


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum())))


def _crop_common(a, b):
    n = np.minimum(a.shape, b.shape)
    ca = tuple(slice((s - m) // 2, (s - m) // 2 + m) for s, m in zip(a.shape, n))
    cb = tuple(slice((s - m) // 2, (s - m) // 2 + m) for s, m in zip(b.shape, n))
    return a[ca], b[cb]


def register(a: np.ndarray, b: np.ndarray):
    """b turned (axis permutation x signs) and shifted onto a by the best FFT correlation; (b aligned, info)."""
    best = None
    for perm in itertools.permutations(range(3)):
        bp = np.transpose(b, perm)
        for signs in itertools.product((1, -1), repeat=3):
            bs = bp[tuple(slice(None, None, s) for s in signs)]
            x, y = _crop_common(a, bs)
            if min(x.shape) < 4:
                continue
            x, y = x - x.mean(), y - y.mean()
            cc = np.real(np.fft.ifftn(np.fft.fftn(x) * np.conj(np.fft.fftn(y))))
            i = np.unravel_index(int(np.argmax(cc)), cc.shape)
            v = float(cc[i] / (np.sqrt((x * x).sum()) * np.sqrt((y * y).sum())))
            if best is None or v > best[0]:
                sh = [int(k if k <= n // 2 else k - n) for k, n in zip(i, cc.shape)]
                best = (v, perm, signs, sh)
    v, perm, signs, sh = best
    bb = np.transpose(b, perm)[tuple(slice(None, None, s) for s in signs)]
    x, y = _crop_common(a, bb)
    y = np.roll(y, sh, axis=(0, 1, 2))
    return x, y, dict(perm=list(perm), signs=list(signs), shift_vox=sh, ncc_search=v)


def compare(a_path: str, b_path: str, apix: float, lp: float, do_register: bool = True) -> dict:
    a, pa = load(a_path)
    b, pb = load(b_path)
    apix = apix or max(pa, pb)
    a, b = rebin(a, pa, apix), rebin(b, pb, apix)
    al, bl = lowpass(a, apix, lp), lowpass(b, apix, lp)
    if do_register:
        coarse = max(apix, min(max(max(a.shape), max(b.shape)) / 128, min(min(a.shape), min(b.shape)) / 16) * apix)
        # (the orientation search at <= 128 voxels, >= 16 across the thinnest axis)
        _, _, info = register(rebin(al, apix, coarse), rebin(bl, apix, coarse))
        bb = np.transpose(b, info["perm"])[tuple(slice(None, None, s) for s in info["signs"])]
        xa, yb = _crop_common(a, bb)
        x, y = _crop_common(al, np.transpose(bl, info["perm"])[tuple(slice(None, None, s) for s in info["signs"])])
        x, y = x - x.mean(), y - y.mean()
        cc = np.real(np.fft.ifftn(np.fft.fftn(x) * np.conj(np.fft.fftn(y))))
        i = np.unravel_index(int(np.argmax(cc)), cc.shape)
        info["shift_vox"] = [int(k if k <= n // 2 else k - n) for k, n in zip(i, cc.shape)]
        yb = np.roll(yb, info["shift_vox"], axis=(0, 1, 2))
    else:
        xa, yb = _crop_common(a, b)
        info = {}
    m = tuple(slice(s // 8, s - s // 8) for s in xa.shape)             # (the inner part: no wrapped edges)
    xa, yb = xa[m], yb[m]
    out = dict(info, apix=apix, shape=list(xa.shape), ncc=ncc(xa, yb),
               ncc_lowpass=ncc(lowpass(xa, apix, lp), lowpass(yb, apix, lp)), fsc=fsc(xa, yb, apix))
    return out


# ------------------------------------------------------------------------------------------------ round trip
def roundtrip(args) -> dict:
    from celeris import tomojobs
    from celeris.project import Project
    P = Project(args.project)
    reg = tomojobs.tomo_registry()
    base = P.job(args.job)
    out = os.path.abspath(args.out)
    t0 = time.perf_counter()
    files = export_alignment(P, base, out)
    rec = dict(case=args.case, series=files, export_s=round(time.perf_counter() - t0, 2), formats={})
    rs = dict(apix=args.apix, halves=False, thickness_a=args.thickness)

    def recon(tilts):
        j = tomojobs.new_job(P, "TomoReconstruct", dict(tilts=tilts.id), rs)
        reg["TomoReconstruct"].run(P, j)
        return j

    ref = recon(base)
    from celeris.tomo_io import TiltSeriesSet
    names = [s["name"] for s in TiltSeriesSet.load(P, base).series if s.get("aligned")]
    for fmt in ("aretomo", "imod", "warp"):
        imp = tomojobs.new_job(P, "TomoImport", dict(tilts=base.id), dict(alignments=os.path.join(out, fmt)))
        j = recon(imp)
        per = {}
        for n in names:
            a = os.path.join(P.job(ref).data_path, "Tomograms", f"{n}.mrc")
            b = os.path.join(P.job(j).data_path, "Tomograms", f"{n}.mrc")
            c = compare(a, b, args.apix, 40.0, do_register=False)
            per[n] = dict(ncc=round(c["ncc"], 6), fsc_min=round(min(v for _, v in c["fsc"]), 6),
                          fsc=[[round(r, 1), round(v, 6)] for r, v in c["fsc"]])
        rec["formats"][fmt] = dict(import_job=imp.id, reconstruct_job=j.id, series=per,
                                   summary=P.summary_of(imp).get("alignments"))
        print(fmt, {n: (v["ncc"], v["fsc_min"]) for n, v in per.items()}, flush=True)
    return rec


def main(argv=None):
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("roundtrip")
    r.add_argument("project")
    r.add_argument("--job", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--apix", type=float, default=10.0)
    r.add_argument("--thickness", type=float, default=3000.0)
    r.add_argument("--case", default="case_01")
    r.add_argument("--json")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--apix", type=float, default=0.0)
    c.add_argument("--lowpass", type=float, default=40.0)
    c.add_argument("--no-register", action="store_true")
    c.add_argument("--case", default="case_01")
    c.add_argument("--label", default="")
    c.add_argument("--json")
    args = ap.parse_args(argv)
    if args.cmd == "roundtrip":
        rec = roundtrip(args)
    else:
        rec = dict(case=args.case, label=args.label,
                   **compare(args.a, args.b, args.apix, args.lowpass, not args.no_register))
        print(json.dumps({k: v for k, v in rec.items() if k != "fsc"}), flush=True)
        print("fsc", [(round(a, 1), round(b, 3)) for a, b in rec["fsc"]])
    rec["arguments"] = public_arguments(args)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
    return rec


if __name__ == "__main__":
    main()

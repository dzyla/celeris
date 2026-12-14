# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Held-out comparison of 2D template matching: Celeris cascade / exhaustive, Leopard-EM, cisTEM
(records/benchmarks/tm2d-heldout-comparison.md, its protocol).

Every step reads and writes under one work folder W (on the cluster); the sets are L (EMPIAR-11063 lamellae), C
(EMPIAR-10727 whole cells), S (EMPIAR-10421 apoferritin).

    python scripts/tm2d_heldout.py select   W L|C|S [--n 8]      # downloads, selection, crops, null copies, truth
    python scripts/tm2d_heldout.py template W L|C|S              # template map (L: deposited; C, S: ModelMap)
    python scripts/tm2d_heldout.py ctf      W L|C|S              # one Celeris CTF fit per image -> ctf.star (+ nulls)
    python scripts/tm2d_heldout.py celeris  W SET fast|exhaustive real|null --images 0:3 --tag T
    python scripts/tm2d_heldout.py lprep    W SET real|null --images 0:3 --tag T --from-run RUN
    python scripts/tm2d_heldout.py leopard  W SET TAG [--batch 64] [--probe]   # (Leopard-EM env)
    python scripts/tm2d_heldout.py cistem   W SET TAG --from-tag LEOPARD_TAG --exe .../match_template_gpu [--images 0:2]
    python scripts/tm2d_heldout.py eval     W [--out JSON]
    python scripts/tm2d_heldout.py figure   JSON PNG

select is CPU only; template / ctf / celeris need a GPU; leopard runs in Leopard-EM's own environment (imports
leopard_em, torch, numpy, mrcfile, yaml only). Selection order, crop windows and truth go to W/data/SET/selection.json
and W/data/SET/truth/*.npz (x, y in A from the searched image's corner, z where the deposit has one).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import socket
import subprocess
import sys
import time
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 20261208
EBI = "https://ftp.ebi.ac.uk/empiar/world_availability"
PDBJ = "https://ftp.empiar.pdbj.org/archive"
CROP = 2048                      # L, C: square crop (px at 1.5 A)
L_MIN, C_MIN = 15, 10            # truth detections needed in the evaluation area
L_TRUTH_Z = 7.75                 # Elferich et al. 2022: SNR threshold, one false positive per image
MIN_DIST_FRAC = 0.4              # Celeris's peak spacing (x template diameter)
RES_A = 3.5                      # TemplateMatch's default search resolution
SET_INDEX = dict(L=1, C=2, S=3)


# ---------------------------------------------------------------------------------------------- downloads
def mrc_complete(path):
    """An MRC file at least as long as its header says (a silently cut-short download is not)."""
    import struct
    with open(path, "rb") as f:
        h = f.read(1024)
    if len(h) < 1024:
        return False
    nx, ny, nz, mode = struct.unpack("<4i", h[:16])
    nsymbt = struct.unpack("<i", h[92:96])[0]
    nbytes = {0: 1, 1: 2, 2: 4, 3: 4, 4: 8, 6: 2, 12: 2}.get(mode, 4)
    need = 1024 + max(nsymbt, 0) + nx * ny * nz * nbytes
    if mode == 101:
        need = 1024 + max(nsymbt, 0) + (nx * ny * nz + 1) // 2
    return os.path.getsize(path) >= need


def fetch(rel, dest, entry=None, tries=8):
    """EBI (then PDBj) file -> dest, retried, its length checked against Content-Length (and an MRC header);
    returns dest."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0 and (not dest.endswith(".mrc") or mrc_complete(dest)):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    urls = [rel] if rel.startswith("http") else [f"{EBI}/{entry}/{rel}", f"{PDBJ}/{entry}/{rel}"]
    err = None
    for k in range(tries):
        for u in urls:
            try:
                tmp = dest + ".part"
                with urllib.request.urlopen(u, timeout=120) as r, open(tmp, "wb") as f:
                    want = r.headers.get("Content-Length")
                    while True:
                        b = r.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
                got = os.path.getsize(tmp)
                if want is not None and got != int(want):
                    raise OSError(f"cut short: {got} of {want} bytes")
                if dest.endswith(".mrc") and not mrc_complete(tmp):
                    raise OSError("cut short: shorter than its MRC header says")
                os.replace(tmp, dest)
                return dest
            except Exception as e:  # noqa: BLE001
                err = e
        time.sleep(3 + 5 * k)
    raise RuntimeError(f"download failed: {urls[0]}: {err}")


def listing(url, tries=8):
    for k in range(tries):
        try:
            html = urllib.request.urlopen(url, timeout=120).read().decode("utf8", "replace")
            return re.findall(r'<a href="([^"?/][^"]*)">', html)
        except Exception:  # noqa: BLE001
            time.sleep(3 + 5 * k)
    raise RuntimeError(f"listing failed: {url}")


def read_mrc(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        d = np.asarray(m.data)
        ap = float(m.voxel_size.x)
    return (d[0] if d.ndim == 3 and d.shape[0] == 1 else d), ap


def write_mrc(path, img, apix):
    import mrcfile
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with mrcfile.new(path + ".tmp", overwrite=True) as m:
        m.set_data(np.asarray(img, np.float32))
        m.voxel_size = apix
    os.replace(path + ".tmp", path)


def phase_randomised(img, seed):
    """Same Fourier amplitudes, phases of white noise (the mean kept)."""
    rng = np.random.default_rng(seed)
    F = np.fft.rfft2(img.astype(np.float64))
    N = np.fft.rfft2(rng.standard_normal(img.shape))
    P = np.exp(1j * np.angle(N))
    P[0, 0] = 1.0
    P[0, 0] = np.exp(1j * np.angle(F[0, 0]))
    return np.fft.irfft2(np.abs(F) * P, s=img.shape).astype(np.float32)


def nms(zmap, th, radius_px):
    """Maxima >= th, best first, none within radius_px of a better one: (rows, cols, z)."""
    ys, xs = np.nonzero(zmap >= th)
    z = zmap[ys, xs]
    o = np.argsort(-z, kind="stable")
    ys, xs, z = ys[o], xs[o], z[o]
    keep, taken = [], np.zeros(len(z), bool)
    r2 = radius_px ** 2
    for i in range(len(z)):
        if taken[i]:
            continue
        keep.append(i)
        taken |= (ys - ys[i]) ** 2 + (xs - xs[i]) ** 2 <= r2
    k = np.array(keep, int)
    return ys[k], xs[k], z[k]


def template_geometry(vol, vapix):
    """TemplateMatch's diameter and template box (A) for this map at the defaults (tm2d.Search)."""
    from celeris import tm2d
    from celeris.engine import Optics
    from celeris.tm2d_search import nice_up
    s = tm2d.TemplateMatchSettings()
    d = float(round(tm2d.measure_diameter(vol, vapix, s.res_a), 1))
    lam = Optics(300.0, 2.7, 0.1).wavelength
    wa = s.res_a / 2
    box_a = d + 0.25 * lam * (12000.0 + s.defocus_range_a) / s.res_a
    return d, nice_up(box_a / wa) * wa


def sel_path(W, S):
    return os.path.join(W, "data", S, "selection.json")


def save_sel(W, S, sel):
    p = sel_path(W, S)
    json.dump(sel, open(p + ".tmp", "w"), indent=1)
    os.replace(p + ".tmp", p)


# ---------------------------------------------------------------------------------------------- select
def select_L(W, n_max):
    D = os.path.join(W, "data", "L")
    tpl = fetch("data/EUC_Lamella1/Assets/Volumes/6swa_simulate_bfsca1_5.mrc", os.path.join(D, "template_deposited.mrc"),
                "11063")
    vol, vap = read_mrc(tpl)
    diam, box_a = template_geometry(vol, vap)
    lams = sorted(x.rstrip("/") for x in listing(f"{EBI}/11063/data/") if "Lamella" in x)
    rng = np.random.default_rng(SEED)
    sel = dict(set="L", entry="EMPIAR-11063", seed=SEED, diameter_a=diam, template_box_a=box_a, truth_z=L_TRUTH_Z,
               crop_px=CROP, lamellae=lams, images=[], tried=[])
    for lam in lams:
        if len(sel["images"]) >= n_max:
            break
        names = listing(f"{EBI}/11063/data/{lam}/Assets/Images/")
        cands = sorted(x for x in names if x.endswith("_0.mrc") and "_mask" not in x)
        tms = set(listing(f"{EBI}/11063/data/{lam}/Assets/TemplateMatching/"))
        order = rng.permutation(len(cands))
        for k in order:                              # (every image of the lamella, in the drawn order)
            name = cands[k]
            stem = name[:-4]
            suf = "_".join(stem.split("_")[-2:])
            rec = dict(lamella=lam, name=name)
            mipz = f"{stem}_scaled_mip_{suf}.mrc.zst"
            if mipz not in tms:
                rec["why"] = "no deposited scaled MIP"
                sel["tried"].append(rec)
                continue
            mpath = fetch(f"data/{lam}/Assets/Images/{stem}_mask.mrc", os.path.join(D, "dl", stem + "_mask.mrc"), "11063")
            mraw = read_mrc(mpath)[0]
            mask = mraw.view(np.uint8) >= 128 if mraw.dtype == np.int8 else mraw >= 0.5   # int8 bytes = 0..255
            ys, xs = np.nonzero(mask)
            cy, cx = int(round(ys.mean())), int(round(xs.mean()))
            y0, x0 = cy - CROP // 2, cx - CROP // 2
            H, Wd = mask.shape
            if y0 < 0 or x0 < 0 or y0 + CROP > H or x0 + CROP > Wd or not mask[y0:y0 + CROP, x0:x0 + CROP].all():
                rec["why"] = "square not inside the mask"
                sel["tried"].append(rec)
                continue
            zp = fetch(f"data/{lam}/Assets/TemplateMatching/{mipz}", os.path.join(D, "dl", mipz), "11063")
            mp = zp[:-4]
            if not os.path.exists(mp):
                subprocess.run(["zstd", "-d", "-q", "-f", zp, "-o", mp], check=True)
            mip, mapix = read_mrc(mp)
            if mip.shape != mask.shape:
                rec["why"] = f"MIP shape {mip.shape} != image {mask.shape}"
                sel["tried"].append(rec)
                continue
            ipath = fetch(f"data/{lam}/Assets/Images/{name}", os.path.join(D, "dl", name), "11063")
            img, iapix = read_mrc(ipath)
            if img.shape != mask.shape:
                rec["why"] = "image and mask shapes differ"
                sel["tried"].append(rec)
                continue
            if not mapix > 0:                 # the deposited MIPs carry no pixel size: the image's (same grid)
                mapix = iapix
            ry, rx, rz = nms(mip.astype(np.float32), L_TRUTH_Z, MIN_DIST_FRAC * diam / mapix)
            inside = (ry >= y0) & (ry < y0 + CROP) & (rx >= x0) & (rx < x0 + CROP)
            tx, ty = (rx[inside] - x0) * mapix, (ry[inside] - y0) * mapix
            m = box_a / 2
            ev = (tx >= m) & (ty >= m) & (tx <= CROP * mapix - m) & (ty <= CROP * mapix - m)
            rec.update(crop_y0=y0, crop_x0=x0, truth_in_crop=int(inside.sum()), truth_in_eval=int(ev.sum()))
            if ev.sum() < L_MIN:
                rec["why"] = f"truth in evaluation area {int(ev.sum())} < {L_MIN}"
                sel["tried"].append(rec)
                continue
            i = len(sel["images"])
            out = f"L{i:02d}"
            crop = img[y0:y0 + CROP, x0:x0 + CROP]
            write_mrc(os.path.join(D, "real", out + ".mrc"), crop, iapix)
            write_mrc(os.path.join(D, "null", out + "_null.mrc"), phase_randomised(crop, 1000 * SET_INDEX["L"] + i),
                      iapix)
            os.makedirs(os.path.join(D, "truth"), exist_ok=True)
            np.savez(os.path.join(D, "truth", out + ".npz"), x=tx, y=ty, z=rz[inside], apix=mapix)
            rec.update(stem=out, apix=iapix, mip_apix=mapix)
            sel["images"].append(rec)
            print(json.dumps(rec), flush=True)
            save_sel(W, "L", sel)
            break
    save_sel(W, "L", sel)
    print(f"L: {len(sel['images'])} images; diameter {diam} A, template box {box_a} A")


def read_cistem_star(path):
    rows = []
    for line in open(path):
        t = line.strip()
        if not t or t[0] in "#_" or t.startswith(("data_", "loop_")):
            continue
        q = re.findall(r"'[^']*'|\S+", t)
        if len(q) < 32:
            continue
        rows.append(dict(pos=int(q[0]), psi=float(q[1]), theta=float(q[2]), phi=float(q[3]), df1=float(q[6]),
                         df2=float(q[7]), image=os.path.basename(q[27].strip("'"))))
    return rows


def locate(img, boxes, pad):
    """Each box's position in img by normalised cross-correlation (img padded by its mean): centre (x, y) px, peak,
    second peak (outside +-5 px)."""
    from scipy.signal import fftconvolve
    H, Wd = img.shape
    I = np.pad(img.astype(np.float64), pad, mode="constant", constant_values=float(img.mean()))
    out = []
    b = boxes.shape[-1]
    ones = np.ones((b, b))
    s1 = fftconvolve(I, ones, mode="valid")
    s2 = fftconvolve(I * I, ones, mode="valid")
    n = b * b
    sd = np.sqrt(np.maximum(s2 - s1 * s1 / n, 1e-12))
    for T in boxes:
        t = T.astype(np.float64) - T.mean()
        t /= np.sqrt((t * t).sum()) + 1e-12
        c = fftconvolve(I, t[::-1, ::-1], mode="valid") / sd
        k = int(np.argmax(c))
        py, px = divmod(k, c.shape[1])
        peak = float(c[py, px])
        c2 = c.copy()
        c2[max(0, py - 5):py + 6, max(0, px - 5):px + 6] = -1
        out.append((px - pad + b // 2, py - pad + b // 2, peak, float(c2.max())))
    return np.array(out)


def select_C(W, n_max):
    import mrcfile
    D = os.path.join(W, "data", "C")
    star = fetch("data/Mpneumoniae/Mpneumoniae_stack.star", os.path.join(D, "dl", "Mpneumoniae_stack.star"), "10727")
    stack = fetch("data/Mpneumoniae/Mpneumoniae_stack.mrc", os.path.join(D, "dl", "Mpneumoniae_stack.mrc"), "10727")
    rows = read_cistem_star(star)
    by = {}
    for r in rows:
        by.setdefault(r["image"], []).append(r)
    names = sorted(by)
    tfile = os.path.join(D, "template_geometry.json")
    if not os.path.exists(tfile):
        raise SystemExit("run `template W C` first (the template's diameter and box set the evaluation area)")
    tg = json.load(open(tfile))
    box_a = tg["template_box_a"]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(names))
    sel = dict(set="C", entry="EMPIAR-10727", seed=SEED, deposited_particles=len(rows), deposited_images=len(names),
               crop_px=CROP, diameter_a=tg["diameter_a"], template_box_a=box_a, images=[], tried=[])
    st = mrcfile.mmap(stack, permissive=True)
    for k in order:
        if len(sel["images"]) >= n_max:
            break
        name = names[k]
        rec = dict(name=name, deposited=len(by[name]))
        try:
            ipath = fetch(f"data/Images/{name}", os.path.join(D, "dl", name), "10727")
        except RuntimeError as e:
            rec["why"] = f"download failed: {e}"
            sel["tried"].append(rec)
            continue
        img, iapix = read_mrc(ipath)
        boxes = np.stack([np.asarray(st.data[r["pos"] - 1]) for r in by[name]])
        loc = locate(img, boxes, boxes.shape[-1] // 2)
        ok = (loc[:, 2] >= 0.99) & (loc[:, 3] < 0.5)
        rec.update(located=int(ok.sum()), peak_min=round(float(loc[:, 2].min()), 4),
                   second_max=round(float(loc[:, 3].max()), 4))
        if not ok.all():
            rec["why"] = "a deposited particle not located"
            sel["tried"].append(rec)
            print(json.dumps(rec), flush=True)
            continue
        H, Wd = img.shape
        m = box_a / 2 / iapix
        best = None
        for y0 in range(0, H - CROP + 1, 64):
            for x0 in range(0, Wd - CROP + 1, 64):
                cx, cy = loc[:, 0] - x0, loc[:, 1] - y0
                c = int(((cx >= m) & (cy >= m) & (cx <= CROP - m) & (cy <= CROP - m)).sum())
                if best is None or c > best[0]:
                    best = (c, y0, x0)
        c, y0, x0 = best
        rec.update(crop_y0=y0, crop_x0=x0, truth_in_eval=c)
        if c < C_MIN:
            rec["why"] = f"truth in evaluation area {c} < {C_MIN}"
            sel["tried"].append(rec)
            continue
        i = len(sel["images"])
        out = f"C{i:02d}"
        crop = img[y0:y0 + CROP, x0:x0 + CROP]
        write_mrc(os.path.join(D, "real", out + ".mrc"), crop, iapix)
        write_mrc(os.path.join(D, "null", out + "_null.mrc"), phase_randomised(crop, 1000 * SET_INDEX["C"] + i), iapix)
        inside = (loc[:, 0] >= x0) & (loc[:, 0] < x0 + CROP) & (loc[:, 1] >= y0) & (loc[:, 1] < y0 + CROP)
        os.makedirs(os.path.join(D, "truth"), exist_ok=True)
        np.savez(os.path.join(D, "truth", out + ".npz"), x=(loc[inside, 0] - x0) * iapix,
                 y=(loc[inside, 1] - y0) * iapix, z=np.full(int(inside.sum()), np.nan), apix=iapix)
        rec.update(stem=out, apix=iapix)
        sel["images"].append(rec)
        print(json.dumps(rec), flush=True)
        save_sel(W, "C", sel)
    save_sel(W, "C", sel)
    print(f"C: {len(sel['images'])} images")


def read_relion_particles(path):
    from celeris.star import read_star
    b = read_star(path)
    t = next(v for v in b.values() if "rlnMicrographName" in v)
    return t


def select_S(W, n_max):
    D = os.path.join(W, "data", "S")
    star = fetch("data/03_Final_Particle_Stack/BIU_HuApo_Final.star", os.path.join(D, "dl", "BIU_HuApo_Final.star"),
                 "10421")
    t = read_relion_particles(star)
    mic = t["rlnMicrographName"].astype(str).map(os.path.basename)
    names = sorted(set(mic))
    have = set(listing(f"{EBI}/10421/data/02_Aligned_Micrographs/"))
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(names))
    tfile = os.path.join(D, "template_geometry.json")
    tg = json.load(open(tfile)) if os.path.exists(tfile) else {}
    sel = dict(set="S", entry="EMPIAR-10421", seed=SEED, deposited_particles=int(len(t)), deposited_images=len(names),
               diameter_a=tg.get("diameter_a"), template_box_a=tg.get("template_box_a"), images=[], tried=[])
    cx = t["rlnCoordinateX"].astype(float) - t.get("rlnOriginX", 0).astype(float) if "rlnOriginX" in t else \
        t["rlnCoordinateX"].astype(float)
    cy = t["rlnCoordinateY"].astype(float) - t.get("rlnOriginY", 0).astype(float) if "rlnOriginY" in t else \
        t["rlnCoordinateY"].astype(float)
    for k in order:
        if len(sel["images"]) >= n_max:
            break
        name = names[k]
        rec = dict(name=name)
        if name not in have:
            rec["why"] = "micrograph not in the deposit"
            sel["tried"].append(rec)
            continue
        try:
            ipath = fetch(f"data/02_Aligned_Micrographs/{name}", os.path.join(D, "dl", name), "10421")
        except RuntimeError as e:
            rec["why"] = f"download failed: {e}"
            sel["tried"].append(rec)
            continue
        img, iapix = read_mrc(ipath)
        i = len(sel["images"])
        out = f"S{i:02d}"
        write_mrc(os.path.join(D, "real", out + ".mrc"), img, iapix)
        write_mrc(os.path.join(D, "null", out + "_null.mrc"), phase_randomised(img, 1000 * SET_INDEX["S"] + i), iapix)
        k_ = (mic == name).to_numpy()
        os.makedirs(os.path.join(D, "truth"), exist_ok=True)
        ap = float(t["rlnDetectorPixelSize"].astype(float).iloc[0]) * 1e4 / float(t["rlnMagnification"].astype(float).iloc[0]) \
            if "rlnDetectorPixelSize" in t else iapix
        np.savez(os.path.join(D, "truth", out + ".npz"), x=cx[k_].to_numpy() * ap, y=cy[k_].to_numpy() * ap,
                 z=np.full(int(k_.sum()), np.nan), apix=ap, rot=t["rlnAngleRot"].astype(float)[k_].to_numpy(),
                 tilt=t["rlnAngleTilt"].astype(float)[k_].to_numpy(), psi=t["rlnAnglePsi"].astype(float)[k_].to_numpy())
        rec.update(stem=out, apix=iapix, star_apix=ap, truth=int(k_.sum()), shape=list(img.shape))
        sel["images"].append(rec)
        print(json.dumps(rec), flush=True)
        save_sel(W, "S", sel)
    save_sel(W, "S", sel)
    print(f"S: {len(sel['images'])} images")


def cmd_select(a):
    {"L": select_L, "C": select_C, "S": select_S}[a.set](os.path.abspath(a.root), a.n)


# ---------------------------------------------------------------------------------------------- templates
def centred_o_assembly(cif_in, pdb_out):
    """2FFX assembly 1 centred on its centroid; checks that its four-fold axes lie on x, y, z (rotations by 90 deg about
    each axis map the C-alphas onto themselves within 1 A rms)."""
    import gemmi
    st = gemmi.read_structure(cif_in)
    st.setup_entities()
    st.remove_ligands_and_waters()
    st.remove_hydrogens()
    xyz = np.array([a.pos.tolist() for m in st for ch in m for r in ch for a in r])
    c = xyz.mean(0)
    for m in st:
        for ch in m:
            for r in ch:
                for at in r:
                    at.pos = gemmi.Position(at.pos.x - c[0], at.pos.y - c[1], at.pos.z - c[2])
        break
    ca = np.array([a.pos.tolist() for ch in st[0] for r in ch for a in r if a.name == "CA"])
    from scipy.spatial import cKDTree
    tree = cKDTree(ca)
    rms = {}
    for ax in range(3):
        R = np.eye(3)
        i, j = [k for k in range(3) if k != ax]
        R[i, i], R[i, j], R[j, i], R[j, j] = 0, -1, 1, 0
        d, _ = tree.query(ca @ R.T)
        rms[("x", "y", "z")[ax]] = round(float(np.sqrt((d ** 2).mean())), 3)
    st.make_mmcif_document().write_file(pdb_out)
    return dict(centre=c.round(3).tolist(), chains=len(st[0]), four_fold_rms_a=rms, ca=len(ca))


def cmd_template(a):
    W = os.path.abspath(a.root)
    S = a.set
    D = os.path.join(W, "data", S)
    os.makedirs(D, exist_ok=True)
    rec = dict(set=S)
    if S == "L":
        p = fetch("data/EUC_Lamella1/Assets/Volumes/6swa_simulate_bfsca1_5.mrc", os.path.join(D, "template_deposited.mrc"),
                  "11063")
        vol, vap = read_mrc(p)
        rec.update(template=p, source="EMPIAR-11063 deposited cisTEM simulation of PDB 6SWA", apix=vap,
                   shape=list(vol.shape))
    else:
        import celeris as cel
        prj = cel.open(os.path.join(W, "prep", f"template_{S}"), create=True)
        if S == "C":
            cif = fetch("https://files.rcsb.org/download/7OOD.cif", os.path.join(D, "dl", "7OOD.cif"))
            model, sym = cif, "C1"
            rec["source"] = "PDB 7OOD (M. pneumoniae 50S), ModelMap"
        else:
            cif = fetch("https://files.rcsb.org/download/2FFX-assembly1.cif", os.path.join(D, "dl", "2FFX-assembly1.cif"))
            model = os.path.join(D, "2ffx_assembly1_centred.cif")
            rec["assembly"] = centred_o_assembly(cif, model)
            sym = "O"
            rec["source"] = "PDB 2FFX assembly 1 (24-mer), centred, ModelMap"
        mm = prj.model_map(model=model, resolution_a=3.0, apix=1.0, sym=sym, inline=True)
        maps = sorted(glob.glob(os.path.join(prj.store.root, "jobs", mm.name, "**", "*.mrc"), recursive=True))
        p = next((m for m in maps if os.path.basename(m).endswith("map.mrc")), maps[0])
        vol, vap = read_mrc(p)
        rec.update(template=p, apix=vap, shape=list(vol.shape), modelmap_job=mm.name, maps=maps)
        if S == "S":                                 # O frame: the map against its O-symmetrised copy
            import torch
            from celeris.voltools import symmetrize_map
            try:
                sv, ccs = symmetrize_map(torch.as_tensor(np.ascontiguousarray(vol)), "O")
                sv = np.asarray(sv.cpu() if hasattr(sv, "cpu") else sv)
                rec["o_symmetrised_cc"] = round(float(np.corrcoef(vol.ravel(), sv.ravel())[0, 1]), 5)
                rec["o_operator_cc_min"] = round(float(min(np.asarray(c, float).min() for c in ccs)), 4) if ccs else None
            except Exception as e:  # noqa: BLE001
                rec["o_symmetrised_cc_error"] = repr(e)
    d, box_a = template_geometry(vol, vap)
    rec.update(diameter_a=d, template_box_a=box_a)
    json.dump(rec, open(os.path.join(D, "template_geometry.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1))


# ---------------------------------------------------------------------------------------------- CTF
def cmd_ctf(a):
    import celeris as cel
    from celeris.export import _relion_micrographs
    W = os.path.abspath(a.root)
    D = os.path.join(W, "data", a.set)
    sel = json.load(open(sel_path(W, a.set)))
    prj = cel.open(os.path.join(W, "prep", f"ctf_{a.set}"), create=True)
    imp = prj.import_micrographs(micrographs=os.path.join(D, "real"), ctf="fit", kv=300.0, cs_mm=2.7, amp_contrast=0.1,
                                 inline=True)
    ij = prj.store.job(imp.id)
    mc = prj.store.job(ij.params.get("micrographs_job") or prj.store.summary_of(ij)["micrographs_job"])
    star = _relion_micrographs(prj.store, mc)
    mi = prj.store.micrographs(mc)
    rows = []
    for _, r in mi.iterrows():
        meta = json.loads(r["meta"])
        rows.append(dict(stem=os.path.splitext(os.path.basename(r["path"]))[0], defocus_u=float(r["defocus_u"]),
                         defocus_v=float(r["defocus_v"]), angle=float(r["defocus_angle"]),
                         fit_res_a=float(r["ctf_fit_res"]), ctf_failed=bool(meta.get("ctf_failed", False)),
                         apix=float(r["apix"])))
    # the RELION star for the real images, and the same CTF for their phase-randomised copies
    from celeris.star import read_star, write_star
    b = read_star(star)
    mt = b["micrographs"].copy()
    mt["rlnMicrographName"] = [os.path.join(D, "real", os.path.basename(x)) for x in mt["rlnMicrographName"]]
    write_star(os.path.join(D, "ctf_real.star"), {"optics": b["optics"], "micrographs": mt})
    mn = mt.copy()
    mn["rlnMicrographName"] = [os.path.join(D, "null", os.path.basename(x)[:-4] + "_null.mrc")
                               for x in mt["rlnMicrographName"]]
    write_star(os.path.join(D, "ctf_null.star"), {"optics": b["optics"], "micrographs": mn})
    json.dump(dict(set=a.set, motionctf_job=mc.name, rows=rows), open(os.path.join(D, "ctf.json"), "w"), indent=1)
    for r in rows:
        print(json.dumps(r))


# ---------------------------------------------------------------------------------------------- runs
def node_info():
    info = dict(host=socket.gethostname(), loadavg=list(os.getloadavg()), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,uuid,memory.used,utilization.gpu",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
        info["gpus"] = q.splitlines()
        info["cuda_visible"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    except Exception:  # noqa: BLE001
        pass
    return info


def stems_of(W, S, which, spec):
    sel = json.load(open(sel_path(W, S)))
    st = [r["stem"] for r in sel["images"]]
    i, j = (int(x) for x in spec.split(":"))
    st = st[i:j]
    return [s + ("_null" if which == "null" else "") for s in st]


def cmd_celeris(a):
    """One fresh project: ImportMicrographs (the CTF from ctf_<which>.star) of the chosen images, TemplateMatch."""
    import torch
    import celeris as cel
    W = os.path.abspath(a.root)
    D = os.path.join(W, "data", a.set)
    tg = json.load(open(os.path.join(D, "template_geometry.json")))
    stems = stems_of(W, a.set, a.which, a.images)
    R = os.path.join(W, "runs", a.set, a.tag)
    os.makedirs(R, exist_ok=True)
    src = os.path.join(R, "mics")
    os.makedirs(src, exist_ok=True)
    for s in stems:
        dst = os.path.join(src, s + ".mrc")
        if not os.path.exists(dst):
            os.symlink(os.path.join(D, a.which, s + ".mrc"), dst)
    rec = dict(set=a.set, tag=a.tag, mode=a.mode, which=a.which, stems=stems, node_start=node_info(),
               torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
               celeris_commit=open(os.path.join(os.path.dirname(cel.__file__), "..", "COMMIT")).read().strip()
               if os.path.exists(os.path.join(os.path.dirname(cel.__file__), "..", "COMMIT")) else None)
    t0 = time.time()
    prj = cel.open(os.path.join(R, "project"), create=True)
    imp = prj.import_micrographs(micrographs=src, ctf="relion", ctf_file=os.path.join(D, f"ctf_{a.which}.star"),
                                 kv=300.0, cs_mm=2.7, amp_contrast=0.1, inline=True)
    ij = prj.store.job(imp.id)
    mcid = prj.store.job(ij.params.get("micrographs_job") or prj.store.summary_of(ij)["micrographs_job"]).id
    t1 = time.time()
    sym = "O" if a.set == "S" else "C1"
    tm = prj.template_match(micrographs=mcid, template_file=tg["template"], sym=sym, mode=a.mode, inline=True)
    t2 = time.time()
    job = prj.store.job(tm.id)
    summ = prj.store.summary_of(job)
    from celeris.tm2d import mic_records
    mrec = mic_records(job)
    mics = prj.store.micrographs(mcid)
    out = []
    for _, r in mics.iterrows():
        stem = os.path.splitext(os.path.basename(r["path"]))[0]
        p = prj.store.picks(job, int(r["movie_id"]))
        z = np.asarray(p.get("score", np.zeros(0)), float)
        np.savez(os.path.join(R, stem + ".npz"), xy=np.asarray(p["xy_a"], float), z=z, keep=np.asarray(p["keep"], bool),
                 threshold=float(p["threshold"]), dz=np.asarray(p.get("defocus_offset", np.zeros(len(z))), float))
        mr = mrec.get(stem, {}) if isinstance(mrec, dict) else {}
        out.append(dict(stem=stem, movie_id=int(r["movie_id"]), threshold=float(p["threshold"]),
                        picks=int(np.asarray(p["keep"], bool).sum()), seconds=mr.get("seconds"),
                        defocus_u=float(r["defocus_u"]), defocus_v=float(r["defocus_v"])))
    tmpl = sorted(glob.glob(os.path.join(prj.store.root, "jobs", job.name, "maps", "*template.mrc")))
    rec.update(import_s=round(t1 - t0, 1), templatematch_wall_s=round(t2 - t1, 1), summary=summ, images=out,
               template_mrc=tmpl[0] if tmpl else None, motionctf_job=mcid, templatematch_job=job.name,
               node_end=node_info())
    json.dump(rec, open(os.path.join(R, "run.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("summary",)}, default=str))


def cmd_lprep(a):
    """Leopard-EM inputs: each image Fourier-cropped to TemplateMatch's working grid (as tm2d.whiten / tm2d_showcase
    leopard-prep), the template.mrc of a Celeris run (--from-run), one YAML per image."""
    import mrcfile
    import torch
    import yaml
    from celeris.preprocess import crop_half
    W = os.path.abspath(a.root)
    D = os.path.join(W, "data", a.set)
    src = json.load(open(os.path.join(W, "runs", a.set, a.from_run, "run.json")))
    tmpl = src["template_mrc"]
    s = src["summary"]
    ctf = {r["stem"]: r for r in json.load(open(os.path.join(D, "ctf.json")))["rows"]}
    with mrcfile.open(tmpl) as m:
        wa_t, bt = float(m.voxel_size.x), m.data.shape[0]
    R = os.path.join(W, "runs", a.set, a.tag)
    os.makedirs(R, exist_ok=True)
    info = []
    sym = "O" if a.set == "S" else "C1"
    for stem in stems_of(W, a.set, a.which, a.images):
        img, apix = read_mrc(os.path.join(D, a.which, stem + ".mrc"))
        ny, nx = img.shape
        wa = max(apix, RES_A / 2)
        my, mx = int(round(ny * apix / wa / 2)) * 2, int(round(nx * apix / wa / 2)) * 2
        wa = apix * ny / my
        F = torch.fft.rfft2(torch.as_tensor(img - img.mean()), norm="forward")
        b = torch.fft.irfft2(crop_half(F, my, mx), s=(my, mx), norm="forward").numpy().astype(np.float32)
        o = os.path.join(R, stem)
        write_mrc(o + "_wa.mrc", b, wa)
        c = ctf[stem.replace("_null", "")]
        res = {k: f"{o}_{k}.mrc" for k in ("mip", "scaled_mip", "psi", "theta", "phi", "defocus", "avg", "var")}
        cfg = dict(
            template_volume_path=tmpl, micrograph_path=o + "_wa.mrc",
            match_template_result=dict(
                allow_file_overwrite=True, mip_path=res["mip"], scaled_mip_path=res["scaled_mip"],
                orientation_psi_path=res["psi"], orientation_theta_path=res["theta"], orientation_phi_path=res["phi"],
                relative_defocus_path=res["defocus"], correlation_average_path=res["avg"],
                correlation_variance_path=res["var"]),
            optics_group=dict(label=stem, voltage=300.0, pixel_size=round(wa, 6), defocus_u=c["defocus_u"],
                              defocus_v=c["defocus_v"], astigmatism_angle=c["angle"], spherical_aberration=2.7,
                              amplitude_contrast_ratio=0.1, phase_shift=0.0, ctf_B_factor=0.0),
            defocus_search_config=dict(defocus_max=1200.0, defocus_min=-1200.0, defocus_step=200.0, enabled=True),
            orientation_search_config=dict(base_grid_method="uniform", psi_step=1.5, theta_step=2.5, symmetry=sym),
            preprocessing_filters=dict(
                whitening_filter=dict(enabled=True, do_power_spectrum=True, max_freq=0.5, num_freq_bins=None),
                bandpass_filter=dict(enabled=False, falloff=None, high_freq_cutoff=None, low_freq_cutoff=None)),
            fast_fft_padding=dict(enabled=True, allowed_factors=[2, 3]),
            computational_config=dict(gpu_ids=[0], num_cpus=1))
        with open(o + ".yaml", "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        info.append(dict(stem=stem, apix=apix, wa=wa, shape=[my, mx], template_apix=wa_t, template_box=bt,
                         template=tmpl, threshold_celeris_run=a.from_run, diameter_a=s.get("diameter_a")))
    json.dump(info, open(os.path.join(R, "inputs.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


def leopard_run(config, out, batch, probe=None):
    """tm2d_showcase.leopard_run without CUDA calls in this process: Leopard-EM runs each GPU's search in a child
    process, and on an exclusive-process GPU (the cluster's queue) a context in the parent makes the child fail.
    The children have ended when run_match_template returns, so no synchronize is needed for the time."""
    from importlib.metadata import version
    import torch
    from leopard_em.pydantic_models.managers import MatchTemplateManager
    t0 = time.perf_counter()
    mt = MatchTemplateManager.from_yaml(config)
    if probe:
        mt.orientation_search_config.theta_step = float(probe[0])
        mt.orientation_search_config.psi_step = float(probe[1])
    t_load = time.perf_counter() - t0
    t1 = time.perf_counter()
    mt.run_match_template(orientation_batch_size=batch, do_result_export=not probe)
    t_search = time.perf_counter() - t1
    gpu = (node_info().get("gpus") or [""])[0].split(",")[0]
    rec = dict(leopard_em=version("leopard_em"), torch=torch.__version__, gpu=gpu, orientation_batch_size=batch,
               probe=list(probe) if probe else None, load_s=round(t_load, 2), search_s=round(t_search, 2),
               total_projections=int(mt.match_template_result.total_projections))
    if not probe:
        t2 = time.perf_counter()
        df = mt.results_to_dataframe()
        df.to_csv(out + "_peaks.csv", index=True)
        rec.update(peaks_s=round(time.perf_counter() - t2, 2), peaks=int(len(df)))
    rec["wall_s"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(rec), flush=True)
    with open(out + ("_probe.jsonl" if probe else "_timing.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_leopard(a):
    """(Leopard-EM env) match_template on every YAML of a run folder, one after the other, timed (leopard_run);
    --probe: batch-size probe at 5 deg steps on the first YAML."""
    W = os.path.abspath(a.root)
    R = os.path.join(W, "runs", a.set, a.tag)
    info = json.load(open(os.path.join(R, "inputs.json")))
    node = node_info()
    json.dump(node, open(os.path.join(R, "node_start.json"), "w"))
    t0 = time.time()
    if a.probe:                                      # throughput only: the fastest batch size -> R/batch
        y = os.path.join(R, info[0]["stem"] + ".yaml")
        o = os.path.join(R, info[0]["stem"])
        step = 5.0 if a.set == "S" else 10.0         # C1: 10 deg keeps the probe to minutes
        for b in (8, 20, 32, 64):
            if os.path.exists(o + "_probe.jsonl") and any(json.loads(x)["orientation_batch_size"] == b
                                                          for x in open(o + "_probe.jsonl")):
                continue
            try:                                     # (a batch that does not fit the GPU: out of the probe)
                leopard_run(y, o, b, (step, step))
            except Exception as e:  # noqa: BLE001
                with open(o + "_probe_failed.jsonl", "a") as f:
                    f.write(json.dumps(dict(orientation_batch_size=b, error=repr(e)[:300])) + "\n")
        rows = [json.loads(x) for x in open(o + "_probe.jsonl")]
        best = max(rows, key=lambda r: r["total_projections"] / r["search_s"])
        open(os.path.join(R, "batch"), "w").write(str(best["orientation_batch_size"]))
        return
    for d in info:
        o = os.path.join(R, d["stem"])
        if os.path.exists(o + "_timing.jsonl") and os.path.exists(o + "_scaled_mip.mrc"):
            continue
        leopard_run(o + ".yaml", o, a.batch)
    json.dump(dict(node_end=node_info(), wall_s=round(time.time() - t0, 1)), open(os.path.join(R, "run.json"), "w"))


CISTEM_THREADS = int(os.environ.get("CISTEM_THREADS", "4"))


def cmd_cistem(a):
    """cisTEM match_template_gpu on the images of a Leopard-EM input folder (--from-tag: same 1.75 A images, template and
    CTF), one after the other, scripted answers; timing per image -> <stem>_timing.jsonl."""
    W = os.path.abspath(a.root)
    S = a.set
    src = os.path.join(W, "runs", S, a.from_tag)
    info = json.load(open(os.path.join(src, "inputs.json")))
    ctf = {r["stem"]: r for r in json.load(open(os.path.join(W, "data", S, "ctf.json")))["rows"]}
    R = os.path.join(W, "runs", S, a.tag)
    os.makedirs(R, exist_ok=True)
    i, j = (int(x) for x in a.images.split(":"))
    info = info[i:j]
    json.dump(info, open(os.path.join(R, "inputs.json"), "w"), indent=1)
    sym = "O" if S == "S" else "C1"
    t00 = time.time()
    for d in info:
        stem = d["stem"]
        o = os.path.join(R, stem)
        if os.path.exists(o + "_timing.jsonl") and os.path.exists(o + "_scaled_mip.mrc"):
            continue
        c = ctf[stem.replace("_null", "")]
        ans = [os.path.join(src, stem + "_wa.mrc"), d["template"]]
        ans += [f"{o}_{k}.mrc" for k in ("mip", "scaled_mip", "psi", "theta", "phi", "defocus", "pixel_size", "avg",
                                         "var")]
        ans += [o + "_histogram.txt", f"{d['wa']:.6f}", "300", "2.7", "0.1", f"{c['defocus_u']:.2f}",
                f"{c['defocus_v']:.2f}", f"{c['angle']:.2f}", "0", f"{RES_A}", "2.5", "1.5", "1200", "200", "0", "0",
                "1", "0", sym, "yes", str(CISTEM_THREADS)]
        node0 = node_info()
        t0 = time.time()
        p = subprocess.run([a.exe], input="\n".join(ans) + "\n", capture_output=True, text=True)
        dt = time.time() - t0
        open(o + "_cistem.log", "w").write(p.stdout + "\n--- stderr\n" + p.stderr)
        m = re.search(r"Searching (\d+) positions.*?\n.*?Searching (\d+) rotations", p.stdout, re.S)
        rec = dict(stem=stem, returncode=p.returncode, search_s=round(dt, 1), wall_s=round(dt, 1), threads=CISTEM_THREADS,
                   positions=int(m.group(1)) if m else None, rotations=int(m.group(2)) if m else None,
                   gpu=(node0.get("gpus") or [""])[0].split(",")[0], node_start=node0, node_end=node_info(),
                   exe=a.exe)
        if p.returncode != 0 or not os.path.exists(o + "_scaled_mip.mrc"):
            rec["failed"] = True
            print(json.dumps(rec), flush=True)
            continue
        with open(o + "_timing.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)
    json.dump(dict(wall_s=round(time.time() - t00, 1)), open(os.path.join(R, "run.json"), "w"))


# ---------------------------------------------------------------------------------------------- evaluation
def match_opt(a, b, r):
    sys.path.insert(0, HERE)
    from tm2d_exhfull import match_opt as m
    return m(a, b, r)


def threshold_for(n_pixels, trials):
    from scipy.special import erfcinv
    return float(np.sqrt(2.0) * erfcinv(2.0 / (float(n_pixels) * float(trials))))


def arm_picks(W, S, run, stem, th, tg, wa_shape=None):
    """xy (A, image corner origin), z of one arm's detections >= th on one image."""
    R = os.path.join(W, "runs", S, run)
    if os.path.exists(os.path.join(R, stem + ".npz")):                # Celeris
        d = np.load(os.path.join(R, stem + ".npz"))
        k = d["z"] >= th
        return d["xy"][k], d["z"][k]
    f = os.path.join(R, stem + "_scaled_mip.mrc")                     # Leopard-EM / cisTEM
    if not os.path.exists(f):
        return None, None
    info = {d["stem"]: d for d in json.load(open(os.path.join(R, "inputs.json")))}[stem]
    zmap, _ = read_mrc(f)
    zmap = zmap.astype(np.float32)
    ly, lx, lz = nms(zmap, th, MIN_DIST_FRAC * tg["diameter_a"] / info["wa"])
    off = info.get("result_offset_px", info["template_box"] // 2 if zmap.shape[0] < info["shape"][0] else 0)
    return np.stack([lx + off, ly + off], 1).astype(float) * info["wa"], lz


def arm_times(W, S, runs):
    """Per arm: search seconds per image (as the program reports it) and process wall seconds / images."""
    out = {}
    for arm, d in runs.items():
        per, walls = {}, []
        for tag in d.get("real", []) + d.get("null", []):
            R = os.path.join(W, "runs", S, tag)
            rj = json.load(open(os.path.join(R, "run.json"))) if os.path.exists(os.path.join(R, "run.json")) else {}
            if "images" in rj:                                   # Celeris
                for im in rj["images"]:
                    per[im["stem"]] = im.get("seconds")
                n = max(1, len(rj["images"]))
                walls.append(((rj.get("import_s") or 0) + (rj.get("templatematch_wall_s") or 0)) / n)
                gpu = rj.get("gpu")
            else:                                                # Leopard-EM / cisTEM: <stem>_timing.jsonl
                for f in glob.glob(os.path.join(R, "*_timing.jsonl")):
                    t = [json.loads(x) for x in open(f)][-1]
                    per[os.path.basename(f)[:-len("_timing.jsonl")]] = t.get("search_s")
                    walls.append(t.get("wall_s"))
                    gpu = t.get("gpu")
        v = [x for x in per.values() if x is not None]
        out[arm] = dict(per_image_s=per, median_s=round(float(np.median(v)), 2) if v else None,
                        median_wall_per_image_s=round(float(np.median([w for w in walls if w])), 2)
                        if any(walls) else None, gpu=locals().get("gpu"))
    return out


def pooled(res):
    """Pooled over the images where every arm ran: truth, matched, picks per arm."""
    arms = sorted({k for r in res["images"] for k in r["arms"]})
    full = [r for r in res["images"] if all(k in r["arms"] for k in arms)]
    out = dict(images=len(full), truth=sum(r["truth"] for r in full), arms={})
    for k in arms:
        m = sum(r["arms"][k]["matched"] for r in full)
        p = sum(r["arms"][k]["picks"] for r in full)
        out["arms"][k] = dict(matched=m, picks=p, recall=round(m / max(1, out["truth"]), 4),
                              precision=round(m / max(1, p), 4) if p else None)
        cons = [r for r in full if "consensus" in r]
        if cons:
            nc = sum(r["consensus"] for r in cons)
            out["arms"][k]["recall_of_consensus"] = round(sum(r["arms"][k].get("recall_of_consensus", 0) *
                                                              r["consensus"] for r in cons) / max(1, nc), 4)
    nul = {}
    for r in res["nulls"]:
        nul.setdefault(r["arm"], []).append(r["false_picks"])
    out["false_picks_per_null_image"] = {k: dict(images=len(v), picks=int(sum(v))) for k, v in nul.items()}
    return out


def cmd_figure(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = json.load(open(a.json))
    names = dict(A1="Celeris cascade", A2="Celeris exhaustive", A3="Leopard-EM", A4="cisTEM")
    marks = dict(L="o", C="s", S="^")
    sets = dict(L="lamellae", C="cells", S="single particles")
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    cols = dict(A1="#1f77b4", A2="#ff7f0e", A3="#2ca02c", A4="#d62728")
    for S, r in d["sets"].items():
        for arm, p in r["pooled"]["arms"].items():
            t = r["times"].get(arm, {}).get("median_s")
            if t is None:
                continue
            ax.scatter(t, p["recall"], marker=marks[S], color=cols.get(arm, "k"), s=36,
                       label=f"{names.get(arm, arm)}, {sets[S]}")
    ax.set_xscale("log")
    ax.set_xlabel("search time per image (s), RTX 4500 Ada")
    ax.set_ylabel("recall of the deposited detections")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(a.png)
    print("wrote", a.png)


def cmd_eval(a):
    W = os.path.abspath(a.root)
    out = dict(radius_a=a.radius, sets={})
    for S in ("L", "C", "S"):
        sp = sel_path(W, S)
        if not os.path.exists(sp):
            continue
        sel = json.load(open(sp))
        tg = json.load(open(os.path.join(W, "data", S, "template_geometry.json")))
        runs = json.load(open(os.path.join(W, "runs", S, "arms.json"))) if os.path.exists(
            os.path.join(W, "runs", S, "arms.json")) else {}
        # arms.json: {"A1": {"real": [run tags], "null": [...]}, ...}
        A1 = runs.get("A1", {})
        # thresholds and evaluation area from the Celeris cascade runs (P x T of the 1.75 A image)
        ths, wa_shape = {}, {}
        for tag in A1.get("real", []) + A1.get("null", []):
            rj = json.load(open(os.path.join(W, "runs", S, tag, "run.json")))
            for im in rj["images"]:
                ths[im["stem"]] = im["threshold"]
            wa_shape["apix"] = rj["summary"].get("apix_search")
            wa_shape["box"] = rj["summary"].get("box")
        half_box_a = (wa_shape.get("box") or 0) * (wa_shape.get("apix") or 0) / 2 or tg["template_box_a"] / 2
        # C: the truth's centres are the authors' template's (not deposited), ~50 A from 7OOD's in 3D (projected
        # 27-50 A); --c-radius-frac matches C against the truth within that fraction of the diameter (deviation 7)
        radius = a.c_radius_frac * tg["diameter_a"] if (S == "C" and a.c_radius_frac > 0) else a.radius
        res = dict(diameter_a=tg["diameter_a"], half_box_a=half_box_a, truth_radius_a=round(radius, 2),
                   images=[], nulls=[])
        for im in sel["images"]:
            stem = im["stem"]
            if stem not in ths:
                continue
            th = ths[stem]
            t = np.load(os.path.join(W, "data", S, "truth", stem + ".npz"))
            txy = np.stack([t["x"], t["y"]], 1)
            img_a = CROP * im["apix"] if S in ("L", "C") else im["shape"][0] * im["apix"]
            img_ax = CROP * im["apix"] if S in ("L", "C") else im["shape"][1] * im["apix"]

            def inside(xy):
                return (xy[:, 0] >= half_box_a) & (xy[:, 1] >= half_box_a) & (xy[:, 0] <= img_ax - half_box_a) & \
                    (xy[:, 1] <= img_a - half_box_a)
            tk = inside(txy)
            row = dict(stem=stem, threshold=round(th, 3), truth=int(tk.sum()), arms={})
            picks = {}
            for arm, d in runs.items():
                for tag in d.get("real", []):
                    xy, z = arm_picks(W, S, tag, stem, th, tg)
                    if xy is not None:
                        k = inside(xy) if len(xy) else np.zeros(0, bool)
                        picks[arm] = (xy[k], z[k])
                        break
            for arm, (xy, z) in picks.items():
                ia, ib = match_opt(txy[tk], xy, radius)
                tz = t["z"][tk]
                missed = np.setdiff1d(np.arange(int(tk.sum())), ia)
                row["arms"][arm] = dict(picks=int(len(xy)), matched=int(len(ia)),
                                        recall=round(len(ia) / max(1, int(tk.sum())), 4),
                                        precision=round(len(ib) / max(1, len(xy)), 4) if len(xy) else None,
                                        missed_truth_z=[round(float(v), 2) for v in tz[missed] if np.isfinite(v)])
            common = {}
            arms = sorted(picks)
            for i, x in enumerate(arms):
                for y in arms[i + 1:]:
                    ia, ib = match_opt(picks[x][0], picks[y][0], a.radius)
                    common[f"{x}-{y}"] = dict(common=int(len(ia)), **{x: int(len(picks[x][0])), y: int(len(picks[y][0]))})
            row["common"] = common
            if "A2" in picks and "A3" in picks:                # exhaustive consensus
                ia, ib = match_opt(picks["A2"][0], picks["A3"][0], a.radius)
                cons = picks["A2"][0][ia]
                row["consensus"] = int(len(cons))
                for arm in arms:
                    ja, _ = match_opt(cons, picks[arm][0], a.radius)
                    row["arms"][arm]["recall_of_consensus"] = round(len(ja) / max(1, len(cons)), 4)
            res["images"].append(row)
        for arm, d in runs.items():                          # nulls: picks >= the real image's threshold
            for tag in d.get("null", []):
                rj_stems = [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(W, "runs", S, tag, "*_null.npz"))]
                rj_stems += [os.path.basename(f)[:-len("_scaled_mip.mrc")] for f in
                             glob.glob(os.path.join(W, "runs", S, tag, "*_null_scaled_mip.mrc"))]
                for st in sorted(set(rj_stems)):
                    base = st[:-5]
                    if base not in ths:
                        continue
                    xy, z = arm_picks(W, S, tag, st, ths[base], tg)
                    if xy is None:
                        continue
                    res["nulls"].append(dict(arm=arm, stem=st, threshold=round(ths[base], 3), false_picks=int(len(z)),
                                             z_max=round(float(z.max()), 2) if len(z) else None))
        res["times"] = arm_times(W, S, runs)
        res["pooled"] = pooled(res)
        out["sets"][S] = res
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("select")
    c.add_argument("root")
    c.add_argument("set", choices=["L", "C", "S"])
    c.add_argument("--n", type=int, default=8)
    c = sub.add_parser("template")
    c.add_argument("root")
    c.add_argument("set", choices=["L", "C", "S"])
    c = sub.add_parser("ctf")
    c.add_argument("root")
    c.add_argument("set", choices=["L", "C", "S"])
    c = sub.add_parser("celeris")
    c.add_argument("root")
    c.add_argument("set", choices=["L", "C", "S"])
    c.add_argument("mode", choices=["fast", "exhaustive"])
    c.add_argument("which", choices=["real", "null"])
    c.add_argument("--images", default="0:100")
    c.add_argument("--tag", required=True)
    c = sub.add_parser("lprep")
    c.add_argument("root")
    c.add_argument("set", choices=["L", "C", "S"])
    c.add_argument("which", choices=["real", "null"])
    c.add_argument("--images", default="0:100")
    c.add_argument("--tag", required=True)
    c.add_argument("--from-run", required=True)
    c = sub.add_parser("leopard")
    c.add_argument("root")
    c.add_argument("set", choices=["L", "C", "S"])
    c.add_argument("tag")
    c.add_argument("--batch", type=int, default=64)
    c.add_argument("--probe", action="store_true")
    c = sub.add_parser("cistem")
    c.add_argument("root")
    c.add_argument("set", choices=["L", "C", "S"])
    c.add_argument("tag")
    c.add_argument("--from-tag", required=True)
    c.add_argument("--images", default="0:100")
    c.add_argument("--exe", required=True)
    c = sub.add_parser("eval")
    c.add_argument("root")
    c.add_argument("--radius", type=float, default=20.0)
    c.add_argument("--c-radius-frac", type=float, default=0.0)
    c.add_argument("--out", default="")
    c = sub.add_parser("figure")
    c.add_argument("json")
    c.add_argument("png")
    a = p.parse_args(argv)
    dict(select=cmd_select, template=cmd_template, ctf=cmd_ctf, celeris=cmd_celeris, lprep=cmd_lprep,
         leopard=cmd_leopard, cistem=cmd_cistem, eval=cmd_eval, figure=cmd_figure)[a.cmd](a)


if __name__ == "__main__":
    main()

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Audit of 2D template matching (tm2d): false-positive rates on null images, recall against an independent
reference, an exhaustive search of a whole image, and reconstructions from picks on noise (template bias).
records/benchmarks/tm2d-audit.md reports what it measured.

Images come from a meta.json (no project needed):
    {"mics": [{"stem", "path", "apix", "du", "dv", "angle"}, ...], "optics": {"voltage_kv", "cs_mm", "q0"},
     "template": <map.mrc>, "template_apix": A, "settings_audit": {TemplateMatchSettings fields}}
or, with --project ROOT --mics JOB, from a project's MotionCtf job (its CTF fits).

    python scripts/tm2d_audit.py run   META OUT [--images all|i:j|stem,..] [--null none|phase|gauss] [--seed 0]
                                       [--template same|mirror|phase15|<file.mrc>] [--template-apix A]
                                       [--crop y0:y1,x0:x1] [--set key=value ...]
    python scripts/tm2d_audit.py recon META OUT RUN [--null ...] [--seed ...] [--box 240] [--apix 1.75] [--top N]
                                       [--min-z Z] [--sym C1] [--omit X Y Z R]
    python scripts/tm2d_audit.py eval  META RUN [--truth TRUTH_DIR] [--mip MIP_PEAKS.npz] [--radius 20]
    python scripts/tm2d_audit.py nulls RUN [RUN ...]
    python scripts/tm2d_audit.py pairs META RUN [--mip MIP_PEAKS.npz] [--dist 68.3]
    python scripts/tm2d_audit.py calib META RUN --null NULL_RUN [...] --mip MIP_PEAKS.npz [--margin 100]
    python scripts/tm2d_audit.py merge META DEST RUN [RUN ...] [--image STEM] [--mip-dir DIR]
    python scripts/tm2d_audit.py zmapstats META FILE.npz [--tile 400] [--excl 200]
    python scripts/tm2d_audit.py nulltail FILE.npz
    python scripts/tm2d_audit.py exhcmp EXH.npz RUN.npz --mip MIP_PEAKS.npz --stem STEM [--ymax A]

run: one search per image (mode from --set mode=..., default fast); OUT/<stem>.npz holds every stored candidate (z >=
min_z) with its pose / defocus, the threshold and the stage times; one JSON line per image. --null phase: the image's
Fourier amplitudes with random phases; gauss: complex Gaussian coefficients with the image's power per frequency (a
stationary Gaussian field with its spectrum). --template mirror: the template's mirror image (voltools.flip_hand);
phase15: its phases randomised beyond 15 A (same envelope, no high-resolution structure); a file: another map.
recon: the RUN's picks (z >= the threshold, or the top N per image / z >= --min-z) cut from the same images (with the
same null), CTF at the pick's defocus, inserted at the picks' poses into two half maps (alternating), FSC between the
halves (unmasked and in the template's mask) and of each half with the template; --omit: the omitted region's
recovery as tm2d.baited_check measures it.
eval: recall of a run against the MIP peaks (by peak z) and against a truth folder (truth_<stem>.npz
of the earlier diagnostics or exh_<stem>.npz of an exhaustive run), the picks no reference has, their z and their
nearest neighbour.
nulls: picks per image at the threshold and above z levels for null runs.
exhcmp: a run's picks against an exhaustive run of the same image (merge's exh_<stem>.npz) and the MIP peaks, on
the rows above --ymax A (an exhaustive run of the top rows only).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from dataclasses import replace

import numpy as np
import torch


# ---------------------------------------------------------------------------------------------- inputs
def load_meta(path):
    with open(path) as f:
        return json.load(f)


def select(meta, spec):
    mics = meta["mics"]
    if spec in ("all", ""):
        return mics
    if ":" in spec and "," not in spec and not spec.split(":")[0].isalpha():
        a, b = (int(x) for x in spec.split(":"))
        return mics[a:b]
    want = spec.split(",")
    return [m for m in mics if m["stem"] in want or any(m["stem"].startswith(w + "_") for w in want)]


def image(m, crop=None):
    import mrcfile
    with mrcfile.open(m["path"], permissive=True) as f:
        img = torch.as_tensor(np.asarray(f.data, dtype=np.float32)).squeeze()
    if crop:
        (y0, y1), (x0, x1) = crop
        img = img[y0:y1, x0:x1].contiguous()
    return img


def null_image(img, kind, seed):
    """phase: |F| with random phases; gauss: complex Gaussian coefficients with the image's power per frequency."""
    if kind in ("none", "", None):
        return img
    g = torch.Generator().manual_seed(int(seed))
    F_ = torch.fft.rfft2(img.double())
    if kind == "phase":
        ph = torch.rand(F_.shape, generator=g, dtype=torch.float64) * 2 * math.pi
        G = F_.abs() * torch.exp(1j * ph)
    elif kind == "gauss":
        re = torch.randn(F_.shape, generator=g, dtype=torch.float64)
        im = torch.randn(F_.shape, generator=g, dtype=torch.float64)
        G = F_.abs() * (re + 1j * im) / math.sqrt(2.0)
    else:
        raise ValueError(kind)
    G[0, 0] = F_[0, 0]
    return torch.fft.irfft2(G, s=img.shape).float()


def read_map(path):
    from celeris.maputil import read_mrc
    v, ap = read_mrc(path)
    return np.asarray(v, np.float32), float(ap)


def template_variant(vol, kind, seed=0, apix=1.0):
    if kind in ("same", "", None) or os.path.exists(str(kind)):
        return vol
    if kind == "mirror":
        from celeris.voltools import flip_hand
        return flip_hand(vol, 0)
    if kind.startswith("phase"):                     # phases randomised beyond res A (default 15)
        res = float(kind[5:] or 15)
        n = vol.shape[0]
        g = torch.Generator().manual_seed(int(seed) + 101)
        F_ = torch.fft.rfftn(torch.as_tensor(vol).double())
        W = torch.fft.rfftn(torch.randn(vol.shape, generator=g, dtype=torch.float64))
        f = torch.fft.fftfreq(n, d=apix).double()
        fz = torch.fft.rfftfreq(n, d=apix).double()
        k = torch.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + fz[None, None, :] ** 2)
        ph = torch.where(k > 1.0 / res, W / W.abs().clamp_min(1e-30), torch.ones_like(W))
        return torch.fft.irfftn(F_ * ph, s=vol.shape).float().numpy()
    raise ValueError(kind)


def parse_crop(s):
    if not s:
        return None
    a, b = s.split(",")
    return tuple(tuple(int(v) for v in p.split(":")) for p in (a, b))


def settings_from(meta, sets, template_path):
    from celeris import tm2d
    base = dict(meta.get("settings_audit") or {})
    s = tm2d.TemplateMatchSettings(**base)
    s = replace(s, template_file=template_path, template=0)
    kw = {}
    for a in sets or []:
        k, v = a.split("=", 1)
        t = type(getattr(s, k))
        if t is bool:
            kw[k] = v.lower() in ("1", "true", "yes", "on")
        elif t is tuple:
            kw[k] = tuple(float(x) for x in v.split(",")) if v else ()
        else:
            kw[k] = t(v)
    return replace(s, **kw)


# ---------------------------------------------------------------------------------------------- run
def cmd_run(a):
    from celeris import tm2d
    from celeris.engine import Optics
    meta = load_meta(a.meta)
    if os.path.exists(a.out.rstrip("/") + ".skip"):        # a queued run no longer wanted
        return 0
    os.makedirs(a.out, exist_ok=True)
    opt = Optics(**meta["optics"])
    tpath = meta["template"] if a.template in ("same", "mirror") or a.template.startswith("phase") else a.template
    vol, vapix = read_map(tpath)
    if a.template_apix:
        vapix = a.template_apix
    vol = template_variant(vol, a.template, a.seed, vapix)
    s = settings_from(meta, a.set, tpath)
    if not s.diameter_a:
        s = replace(s, diameter_a=tm2d.measure_diameter(vol, vapix, s.res_a))
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    crop = parse_crop(a.crop)
    S = None
    info = dict(null=a.null, seed=a.seed, template=a.template, crop=a.crop, mode=s.mode, diameter_a=s.diameter_a,
                sets=a.set, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    print(json.dumps(dict(info=info)), flush=True)
    with open(os.path.join(a.out, "info.json"), "w") as f:
        json.dump(info, f)
    for i, m in enumerate(select(meta, a.images)):
        stem = m["stem"]
        fo = os.path.join(a.out, stem + ".npz")
        if os.path.exists(fo) and not a.force:
            continue
        img = null_image(image(m, crop), a.null, a.seed * 1000 + i)
        if S is None:
            t0 = time.time()
            S = tm2d.Search(vol, vapix, s, tuple(img.shape), m["apix"], opt, s.diameter_a, dev)
            print(json.dumps(dict(setup_s=round(time.time() - t0, 1), trials=S.n_trials, box=S.b,
                                  sieve_step=round(getattr(S, "sieve_step", 0), 3),
                                  sieve_orientations=len(S.A1) if hasattr(S, "A1") else None)), flush=True)
        torch.cuda.synchronize() if dev.type == "cuda" else None
        for attempt in range(6):                    # a GPU shared with other jobs: wait and retry on out of memory
            try:
                t0 = time.time()
                r = S.run(img, m["apix"], m["du"], m["dv"], m["angle"],
                          log=(lambda x: print(x, flush=True)) if s.mode == "exhaustive" else None)
                torch.cuda.synchronize() if dev.type == "cuda" else None
                break
            except torch.OutOfMemoryError:
                print(json.dumps(dict(stem=stem, retry=attempt + 1, error="out of memory")), flush=True)
                torch.cuda.empty_cache()
                time.sleep(120)
        else:
            continue
        dt = time.time() - t0
        k = r["z"] >= r["threshold"]
        row = dict(stem=stem, picks=int(k.sum()), candidates=int(len(r["z"])), thr=round(float(r["threshold"]), 3),
                   seconds=round(dt, 2), stages={x: round(y, 2) for x, y in r["seconds"].items()},
                   sites=str(r.get("n_sites")), z_top=np.sort(r["z"])[::-1][:5].round(2).tolist(),
                   n_pixels=int(r["n_pixels"]), n_trials=int(r["n_trials"]),
                   **{k: r[k] for k in ("sieve_basis", "sieve_share", "template_b", "envelope") if k in r})
        print(json.dumps(row), flush=True)
        extra = {}
        if "zmap" in r:
            extra = dict(zmap=r["zmap"], zmap_apix=r["zmap_apix"])
        ls = getattr(S, "last_stages", None) or {}
        extra.update({"stage_" + k_: np.asarray(v) for k_, v in ls.items()})
        np.savez(fo, xy=r["xy_a"], z=r["z"], dz=r["dz"], rot=r["rot"], tilt=r["tilt"], psi=r["psi"], cc=r["cc"],
                 mean=r["mean"], std=r["std"], thr=r["threshold"], seconds=dt, n_pixels=r["n_pixels"],
                 n_trials=r["n_trials"], apix=r["apix"], stages=json.dumps(row["stages"]), sites=row["sites"],
                 crop=np.array(crop if crop else ((0, 0), (0, 0))), **extra)


# ---------------------------------------------------------------------------------------------- reconstruction
def cmd_recon(a):
    """Two half maps from a run's picks on the same (null) images, at their poses and defocus."""
    from celeris import tm2d
    from celeris.abinitio import Volume, euler_to_matrix, fsc_maps, symmetry_ops
    from celeris.engine import Optics, ctf_2d, freqs
    from celeris.picking import binned_apix, extract
    meta = load_meta(a.meta)
    opt = Optics(**meta["optics"])
    dev = torch.device("cuda")
    info = json.load(open(os.path.join(a.run, "info.json")))
    null, seed = info["null"], info["seed"]
    b = a.box
    halves = [Volume(b, dev, pad=2), Volume(b, dev, pad=2)]
    ops = symmetry_ops(a.sym).to(dev)
    n_used, ap = 0, a.apix
    fy, fx = freqs(b, dev)
    crop = parse_crop(info.get("crop"))
    zs = []
    for i, m in enumerate(select(meta, a.images)):
        f = os.path.join(a.run, m["stem"] + ".npz")
        if not os.path.exists(f):
            continue
        r = np.load(f)
        z = r["z"]
        if a.top:
            k = np.argsort(-z)[:a.top]
            k = k[z[k] >= a.min_z]
        else:
            k = np.flatnonzero(z >= (a.min_z if a.min_z else float(r["thr"])))
        if not len(k):
            continue
        zs.append(z[k])
        img = null_image(image(m, crop), null, seed * 1000 + i).to(dev)
        ap = binned_apix(b, m["apix"], a.apix)
        x = torch.as_tensor(extract(img, m["apix"], r["xy"][k], b, out_apix=a.apix, dark=True,
                                    diameter_a=a.diameter), device=dev)
        X = torch.fft.rfft2(x, norm="forward")
        du = m["du"] + r["dz"][k]
        dv = m["dv"] + r["dz"][k]
        p = torch.stack([torch.as_tensor(du), torch.as_tensor(dv), torch.full((len(k),), float(m["angle"])),
                         torch.zeros(len(k)), torch.zeros(len(k)), torch.ones(len(k))], 1).float().to(dev)
        C = ctf_2d(p, opt, fy, fx, b * ap, bfactor=False)
        A = euler_to_matrix(torch.as_tensor(r["rot"][k]).float(), torch.as_tensor(r["tilt"][k]).float(),
                            torch.as_tensor(r["psi"][k]).float())
        idx = np.arange(len(k)) + n_used
        for h in (0, 1):
            sel = np.flatnonzero(idx % 2 == h)
            if len(sel):
                st = torch.as_tensor(sel, device=dev)
                halves[h].insert(X[st] * C[st], C[st] ** 2, A[sel].to(dev), kmax=b // 2, ops=ops)
        n_used += len(k)
        del img, x, X, C
    maps = []
    for v in halves:
        v.solve(float(v.den.mean()) * 1e-2 + 1e-9)
        maps.append(v.real())
    vol, vapix = read_map(meta["template"] if info["template"] in ("same", "mirror") or
                          str(info["template"]).startswith("phase") else info["template"])
    vol = template_variant(vol, info["template"], seed, vapix)
    full, msk, _ = tm2d.prepare_map(vol, vapix, b, ap, 2.0 * ap, a.diameter or 0.0, dev=dev)
    shells = b // 2
    res = [round(b * ap / max(s_, 1e-9), 2) for s_ in range(shells)]
    out = dict(run=a.run, particles=n_used, apix=round(ap, 4), box=b, z_median=float(np.median(np.concatenate(zs))),
               resolution_a=res,
               fsc_halves=[round(float(v), 3) for v in fsc_maps(maps[0], maps[1])[:shells]],
               fsc_halves_masked=[round(float(v), 3) for v in fsc_maps(maps[0] * msk, maps[1] * msk)[:shells]],
               fsc_half1_template=[round(float(v), 3) for v in fsc_maps(maps[0] * msk, full * msk)[:shells]])
    if a.omit:
        w_out = tm2d.omit_weight_sym(b, ap, tuple(a.omit), a.sym, dev)
        x_, y_, z_, r_ = a.omit
        w_in = (1 - tm2d.omit_weight_sym(b, ap, (x_, y_, z_, max(r_ - 2.5, 1.0)), a.sym, dev)) * msk
        w_rest = w_out * msk
        rec = tm2d.lowpass3d(0.5 * (maps[0] + maps[1]), ap, a.omit_res)
        fl = tm2d.lowpass3d(full, ap, a.omit_res)
        templ = tm2d.lowpass3d(tm2d.prepare_map(vol, vapix, b, ap, 2.0 * ap, a.diameter or 0.0, omit=tuple(a.omit),
                                                 dev=dev, sym=a.sym)[0], ap, a.omit_res)

        def scale(m_, wt):
            return float((m_ * fl * wt).sum() / (fl * fl * wt).sum().clamp_min(1e-20))
        out["omit_recovery"] = round(scale(rec, w_in) / max(scale(rec, w_rest), 1e-20), 3)
        out["omit_template_recovery"] = round(scale(templ, w_in) / max(scale(templ, w_rest), 1e-20), 3)
    if a.save:
        from celeris.maputil import write_mrc
        write_mrc(a.save + "_half1.mrc", maps[0], ap)
        write_mrc(a.save + "_half2.mrc", maps[1], ap)
    print(json.dumps(out))


# ---------------------------------------------------------------------------------------------- evaluation
def match(a, b, r):
    """One-to-one matches of points a to b within r (greedy by distance): (ia, ib)."""
    from scipy.spatial import cKDTree
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    d, j = cKDTree(b).query(a, distance_upper_bound=r)
    o = np.argsort(d)
    used, ia, ib = set(), [], []
    for i in o:
        if not np.isfinite(d[i]) or j[i] in used:
            continue
        used.add(j[i])
        ia.append(i)
        ib.append(j[i])
    return np.array(ia, int), np.array(ib, int)


def kept(r, thr=None):
    t = float(r["thr"]) if thr is None else thr
    k = r["z"] >= t
    return dict(xy=r["xy"][k], z=r["z"][k], dz=r["dz"][k])


def cmd_eval(a):
    from scipy.spatial import cKDTree
    meta = load_meta(a.meta)
    mp = np.load(a.mip) if a.mip else None
    zb = [7.85, 8.35, 8.85, 9.85, 11.0, 13.0, 99]
    rows, M, T = [], [], []
    extra_z, extra_nn, extra_ddz, extra_nn_mip = [], [], [], []
    for m in select(meta, a.images):
        f = os.path.join(a.run, m["stem"] + ".npz")
        if not os.path.exists(f):
            continue
        r = np.load(f)
        q = kept(r, a.thr)
        row = dict(stem=m["stem"][:3], picks=int(len(q["z"])), thr=round(float(r["thr"]), 3),
                   seconds=round(float(r["seconds"]), 1))
        inref = np.zeros(len(q["z"]), bool)
        if mp is not None and m["stem"] in mp.files:
            P = mp[m["stem"]]
            if "crop" in r.files and r["crop"].any():
                (y0, y1), (x0, x1) = r["crop"]
                ok = (P[:, 0] >= x0 * m["apix"] + 40) & (P[:, 0] < x1 * m["apix"] - 40) & \
                     (P[:, 1] >= y0 * m["apix"] + 40) & (P[:, 1] < y1 * m["apix"] - 40)
                P = P[ok].copy()
                P[:, 0] -= x0 * m["apix"]
                P[:, 1] -= y0 * m["apix"]
            ia, ib = match(P[:, :2], q["xy"], a.radius)
            h = np.zeros(len(P), bool)
            h[ia] = True
            inref[ib] = True
            M.append((P[:, 2], h))
            row.update(mip=int(len(P)), mip_found=int(h.sum()))
        if a.truth:
            tf = [os.path.join(a.truth, f"exh_{m['stem']}.npz"), os.path.join(a.truth, f"truth_{m['stem']}.npz")]
            tf = [x for x in tf if os.path.exists(x)]
            if tf:
                tr = np.load(tf[0])
                if "yx" in tr.files:                 # truth_<stem>.npz: our statistic at the MIP peaks
                    kt = tr["z"] >= tr["thr"]
                    TP = ((tr["yx"][kt] + tr["sub"][kt]) * tr["wa"])[:, ::-1]
                    tz = tr["z"][kt]
                else:                                # exh_<stem>.npz: a whole-image exhaustive run's kept picks
                    kt = tr["z"] >= tr["thr"]
                    TP, tz = tr["xy"][kt], tr["z"][kt]
                ia, ib = match(TP, q["xy"], a.radius)
                h = np.zeros(len(TP), bool)
                h[ia] = True
                inref[ib] |= True
                T.append((tz, h, float(tr["thr"])))
                row.update(truth=int(len(TP)), truth_found=int(h.sum()))
        # picks no reference holds: their z and nearest other pick (distance in the image, depth difference)
        if len(q["xy"]) > 1:
            d, j = cKDTree(q["xy"]).query(q["xy"], k=2)
            nn, jn = d[:, 1], j[:, 1]
            ex = ~inref
            extra_z += q["z"][ex].tolist()
            extra_nn += nn[ex].tolist()
            extra_ddz += np.abs(q["dz"][ex] - q["dz"][jn[ex]]).tolist()
            if mp is not None and m["stem"] in mp.files:
                dm, _ = cKDTree(mp[m["stem"]][:, :2]).query(q["xy"][ex])
                extra_nn_mip += dm.tolist()
        rows.append(row)
    out = dict(run=a.run, images=len(rows), picks=sum(r_["picks"] for r_ in rows),
               seconds_median=float(np.median([r_["seconds"] for r_ in rows])) if rows else None)
    if M:
        mz, mh = (np.concatenate([x[i] for x in M]) for i in (0, 1))
        out.update(mip=int(len(mz)), mip_found=int(mh.sum()), recall_mip=round(float(mh.mean()), 4))
        out["recall_mip_by_mip_z"] = {f"{zb[i]}-{zb[i + 1]}": [int(((mz >= zb[i]) & (mz < zb[i + 1])).sum()),
                                                                round(float(mh[(mz >= zb[i]) & (mz < zb[i + 1])].mean()), 3)]
                                      for i in range(len(zb) - 1) if ((mz >= zb[i]) & (mz < zb[i + 1])).any()}
    if T:
        tz, th = (np.concatenate([x[i] for x in T]) for i in (0, 1))
        thr = np.array([x[2] for x in T]).mean()
        out.update(truth=int(len(tz)), truth_found=int(th.sum()), recall_truth=round(float(th.mean()), 4))
        bins = [0, 0.5, 1, 2, 3, 5, 99]
        out["recall_truth_by_z_above_thr"] = {
            f"{bins[i]}-{bins[i + 1]}": [int(((tz - thr >= bins[i]) & (tz - thr < bins[i + 1])).sum()),
                                         round(float(th[(tz - thr >= bins[i]) & (tz - thr < bins[i + 1])].mean()), 3)]
            for i in range(len(bins) - 1) if ((tz - thr >= bins[i]) & (tz - thr < bins[i + 1])).any()}
    if extra_z:
        ez, en, ed = np.array(extra_z), np.array(extra_nn), np.array(extra_ddz)
        out["unreferenced"] = dict(n=int(len(ez)), z_median=round(float(np.median(ez)), 2),
                                   z_within_1_of_thr=int((ez < float(np.mean([r_["thr"] for r_ in rows])) + 1).sum()),
                                   nn_under_68a=int((en < 68.3).sum()), nn_under_150a=int((en < 150).sum()),
                                   nn_under_68a_ddz_median=round(float(np.median(ed[en < 68.3])), 1) if (en < 68.3).any() else None,
                                   nn_under_150a_ddz_lt_250=int(((en < 150) & (ed < 250)).sum()))
        if extra_nn_mip:
            em = np.array(extra_nn_mip)
            out["unreferenced"]["nearest_mip_peak_under_68a"] = int((em < 68.3).sum())
            out["unreferenced"]["nearest_mip_peak_under_150a"] = int((em < 150).sum())
    out["per_image"] = rows
    print(json.dumps(out))


def cmd_pairs(a):
    """Kept picks closer than --dist A in the image to another kept pick (overlapping in projection): their depth
    difference, the rotation angle between their poses (independent particles: the uniform distribution on SO(3),
    median 126 deg; a pick that is another view of the same density: small or structured angles), whether a MIP peak
    is near, and each pick's depth about the plane fitted to the image's picks against the unpaired picks' range."""
    from scipy.spatial import cKDTree
    from celeris.abinitio import euler_to_matrix
    from celeris.tm2d import depth_stats
    meta = load_meta(a.meta)
    mp = np.load(a.mip) if a.mip else None
    ang, ddz, outside, zlo, zhi, mipnear, n_pairs, n_all = [], [], 0, [], [], [], 0, 0
    rand = []
    for m in select(meta, a.images):
        f = os.path.join(a.run, m["stem"] + ".npz")
        if not os.path.exists(f):
            continue
        r = np.load(f)
        k = r["z"] >= (a.thr or float(r["thr"]))
        xy, z, dz = r["xy"][k], r["z"][k], r["dz"][k]
        if len(z) < 12:
            continue
        n_all += len(z)
        A = euler_to_matrix(torch.as_tensor(r["rot"][k]).double(), torch.as_tensor(r["tilt"][k]).double(),
                            torch.as_tensor(r["psi"][k]).double()).numpy()
        ds = depth_stats(xy, dz)
        p = ds.get("plane")
        rel = dz - (p[0] * xy[:, 0] + p[1] * xy[:, 1] + p[2]) if p else dz - np.median(dz)
        tree = cKDTree(xy)
        pr = np.array(sorted(tree.query_pairs(a.dist)), int).reshape(-1, 2)
        paired = np.zeros(len(z), bool)
        paired[pr.ravel()] = True
        lo, hi = np.percentile(rel[~paired], [1, 99]) if (~paired).sum() > 10 else (-np.inf, np.inf)
        for i, j in pr:
            R = A[i] @ A[j].T
            ang.append(math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            ddz.append(abs(dz[i] - dz[j]))
            weak = i if z[i] < z[j] else j
            zlo.append(min(z[i], z[j]))
            zhi.append(max(z[i], z[j]))
            outside += int(rel[weak] < lo or rel[weak] > hi)
            if mp is not None and m["stem"] in mp.files:
                P = mp[m["stem"]][:, :2]
                mipnear.append(int((np.linalg.norm(P - xy[i], axis=1) < 20).any()) +
                               int((np.linalg.norm(P - xy[j], axis=1) < 20).any()))
        n_pairs += len(pr)
        # control: angles between random pairs of this image's picks
        g = np.random.default_rng(0)
        for _ in range(min(200, len(z))):
            i, j = g.choice(len(z), 2, replace=False)
            R = A[i] @ A[j].T
            rand.append(math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    ang, ddz = np.array(ang), np.array(ddz)
    out = dict(run=a.run, dist_a=a.dist, picks=n_all, pairs=n_pairs,
               angle_median=round(float(np.median(ang)), 1) if len(ang) else None,
               angle_under_30=int((ang < 30).sum()), angle_random_median=round(float(np.median(rand)), 1),
               angle_random_under_30_share=round(float(np.mean(np.array(rand) < 30)), 4),
               ddz_median=round(float(np.median(ddz)), 1) if len(ddz) else None,
               ddz_hist=np.histogram(ddz, [0, 100, 200, 300, 400, 600, 800, 1200, 3000])[0].tolist(),
               weaker_outside_unpaired_depth_1_99=int(outside),
               weaker_z_median=round(float(np.median(zlo)), 2) if zlo else None,
               mip_peaks_at_pair=np.bincount(mipnear, minlength=3).tolist() if mipnear else None)
    print(json.dumps(out))


def cmd_merge(a):
    """Exhaustive runs of crops of one image (OUT folders of `run --crop`) -> one exh_<stem>.npz in DEST: the picks in
    whole-image coordinates (a pick within 20 A of a better one from another crop dropped), the whole image's
    threshold (from its pixel count: tm2d.threshold_for), and the z-maps pasted into one map (overlaps: the max); then
    the z-map's pixel correlation with the MIP (area-averaged onto our grid) and per-pixel exceedance counts."""
    from celeris import tm2d
    meta = load_meta(a.meta)
    m = select(meta, a.image)[0]
    xs, zs, dzs, rots, tilts, psis = [], [], [], [], [], []
    zmap, zap, n_trials, secs = None, None, 0, 0.0
    shape = None
    for run in a.runs:
        r = np.load(os.path.join(run, m["stem"] + ".npz"))
        (y0, y1), (x0, x1) = r["crop"]
        off = np.array([x0, y0]) * m["apix"]
        xs.append(r["xy"] + off)
        zs.append(r["z"])
        dzs.append(r["dz"])
        rots.append(r["rot"])
        tilts.append(r["tilt"])
        psis.append(r["psi"])
        n_trials, secs = int(r["n_trials"]), secs + float(r["seconds"])
        if "zmap" in r.files:
            zap = float(r["zmap_apix"])
            if zmap is None:
                import mrcfile
                with mrcfile.open(m["path"], permissive=True, header_only=True) as f:
                    ny, nx = int(f.header.ny), int(f.header.nx)
                shape = (int(round(ny * m["apix"] / zap)), int(round(nx * m["apix"] / zap)))
                zmap = np.full(shape, -np.inf, np.float32)
            zm = r["zmap"].astype(np.float32)
            oy, ox = int(round(y0 * m["apix"] / zap)), int(round(x0 * m["apix"] / zap))
            h, w = min(zm.shape[0], shape[0] - oy), min(zm.shape[1], shape[1] - ox)
            zmap[oy:oy + h, ox:ox + w] = np.maximum(zmap[oy:oy + h, ox:ox + w], zm[:h, :w])
    xy, z = np.concatenate(xs), np.concatenate(zs)
    o = np.argsort(-z)
    from scipy.spatial import cKDTree
    keep = np.ones(len(z), bool)
    t = cKDTree(xy[o])
    src = np.concatenate([np.full(len(v), i) for i, v in enumerate(zs)])[o]
    for i, js in enumerate(t.query_ball_point(xy[o], 20.0)):
        if keep[i]:
            for j in js:
                if j > i and src[j] != src[i]:
                    keep[j] = False
    k = o[keep]
    n_pix = (shape[0] * shape[1]) if shape else int(round(4092 * 5760 * (m["apix"] / 1.75) ** 2))
    thr = tm2d.threshold_for(n_pix, n_trials, 1.0)
    os.makedirs(a.dest, exist_ok=True)
    out = dict(xy=xy[k], z=z[k], dz=np.concatenate(dzs)[k], rot=np.concatenate(rots)[k],
               tilt=np.concatenate(tilts)[k], psi=np.concatenate(psis)[k], thr=thr, seconds=secs, n_pixels=n_pix)
    rep = dict(stem=m["stem"], picks=int((z[k] >= thr).sum()), thr=round(thr, 3), gpu_seconds=round(secs, 0),
               n_pixels=n_pix)
    if zmap is not None:
        zmap[~np.isfinite(zmap)] = np.nan
        out["zmap"], out["zmap_apix"] = zmap.astype(np.float16), zap
        if a.mip_dir:
            import glob as _g
            import mrcfile
            import torch.nn.functional as F_
            f = sorted(_g.glob(os.path.join(a.mip_dir, m["stem"] + "*.mrc")))[0]
            with mrcfile.open(f, permissive=True) as h_:
                mip = np.array(h_.data, np.float32).squeeze()
            tq = F_.interpolate(torch.as_tensor(mip)[None, None], size=shape, mode="area")[0, 0].numpy()
            ok = np.isfinite(zmap)
            rep["zmap_mip_pixel_r"] = round(float(np.corrcoef(zmap[ok], tq[ok])[0, 1]), 3)
            rep["zmap_mean_sd"] = [round(float(np.nanmean(zmap)), 3), round(float(np.nanstd(zmap)), 3)]
            rep["mip_mean_sd"] = [round(float(tq[ok].mean()), 3), round(float(tq[ok].std()), 3)]
    np.savez(os.path.join(a.dest, f"exh_{m['stem']}.npz"), **out)
    print(json.dumps(rep))


def cmd_zmapstats(a):
    """Is the z-map's background uniform over the image? An exhaustive run's z-map (exh_<stem>.npz or a run's npz with
    zmap) in tiles of --tile A, pixels within --excl A of a kept pick (z >= the threshold) left out: per tile the
    median and the 99.9th percentile; their spread over the tiles."""
    meta = load_meta(a.meta)
    m = select(meta, a.image)[0]
    r = np.load(a.file)
    zm = r["zmap"].astype(np.float32)
    ap = float(r["zmap_apix"])
    ny, nx = zm.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ok = np.isfinite(zm)
    k = r["z"] >= float(r["thr"])
    xy = r["xy"][k]
    if "crop" in r.files and r["crop"].any():
        (y0, y1), (x0, x1) = r["crop"]
    from scipy.ndimage import distance_transform_edt
    mark = np.ones((ny, nx), bool)
    ij = np.round(xy[:, ::-1] / ap).astype(int)
    ij = ij[(ij[:, 0] >= 0) & (ij[:, 0] < ny) & (ij[:, 1] >= 0) & (ij[:, 1] < nx)]
    mark[ij[:, 0], ij[:, 1]] = False
    far = distance_transform_edt(mark) * ap > a.excl
    t = int(round(a.tile / ap))
    med, p999, cnt = [], [], []
    for i in range(0, ny - t + 1, t):
        for j in range(0, nx - t + 1, t):
            s = zm[i:i + t, j:j + t][ok[i:i + t, j:j + t] & far[i:i + t, j:j + t]]
            if len(s) > 0.3 * t * t:
                med.append(float(np.median(s)))
                p999.append(float(np.percentile(s, 99.9)))
    med, p999 = np.array(med), np.array(p999)
    out = dict(file=a.file, tiles=len(med), tile_a=a.tile, background_pixels=int((ok & far).sum()),
               median_of_tile_medians=round(float(np.median(med)), 3), sd_of_tile_medians=round(float(med.std()), 3),
               range_tile_medians=[round(float(np.percentile(med, 2)), 3), round(float(np.percentile(med, 98)), 3)],
               p999_median=round(float(np.median(p999)), 3), p999_sd=round(float(p999.std()), 3),
               background_quantiles={q: round(float(np.percentile(zm[ok & far], q)), 3) for q in (50, 99, 99.9, 99.99)},
               background_max=round(float(zm[ok & far].max()), 3))
    print(json.dumps(out))


def cmd_nulltail(a):
    """The null's tail in an exhaustive z-map (a run's npz with zmap, e.g. a phase-randomised crop): pixels and local
    maxima (in --win x --win px) at or above z, against what independent N(0, 1) trials predict: pixels x trials x
    Q(z) (the expectation behind tm2d.threshold_for)."""
    from scipy.ndimage import maximum_filter
    from scipy.stats import norm
    r = np.load(a.file)
    zm = r["zmap"].astype(np.float32)
    zm = zm[a.border:-a.border, a.border:-a.border]
    n_pix = zm.size
    n_tr = float(r["n_trials"])
    mx = (zm == maximum_filter(zm, size=a.win)) & np.isfinite(zm)
    rows = []
    for t in np.arange(5.0, 8.01, 0.25):
        pred = n_pix * n_tr * norm.sf(t)
        rows.append(dict(z=round(float(t), 2), pixels=int((zm >= t).sum()), maxima=int((mx & (zm >= t)).sum()),
                         predicted_independent=round(float(pred), 2),
                         ratio_maxima=round(float((mx & (zm >= t)).sum() / max(pred, 1e-9)), 3)))
    print(json.dumps(dict(file=a.file, pixels=n_pix, trials=n_tr, z_max=round(float(np.nanmax(zm)), 3),
                          z_mean=round(float(np.nanmean(zm)), 3), z_sd=round(float(np.nanstd(zm)), 3), tail=rows)))


def cmd_exhcmp(a):
    """The cascade against a whole-region exhaustive search and the deposited peaks, on the rows above a.ymax."""
    from scipy.spatial import cKDTree
    exh, casc, mipf, stem, ymax = a.exh, a.run_npz, a.mip, a.stem, a.ymax
    E = np.load(exh)
    C = np.load(casc)
    M = np.load(mipf)[stem]
    thr = float(E["thr"])
    ke = (E["z"] >= thr) & (E["xy"][:, 1] < ymax)
    kc = (C["z"] >= float(C["thr"])) & (C["xy"][:, 1] < ymax)
    km = M[:, 1] < ymax
    Ex, Ez, Cx, Cz, Mx, Mz = E["xy"][ke], E["z"][ke], C["xy"][kc], C["z"][kc], M[km, :2], M[km, 2]
    out = dict(stem=stem, rows_a=ymax, thr=round(thr, 3), exhaustive=int(ke.sum()), cascade=int(kc.sum()), mip=int(km.sum()))
    ia, ib = match(Ex, Cx, 20.0)
    out["cascade_recall_of_exhaustive"] = round(len(ia) / max(len(Ex), 1), 4)
    out["cascade_picks_not_in_exhaustive"] = int(len(Cx) - len(ib))
    hit = np.zeros(len(Ex), bool)
    hit[ia] = True
    bins = [0, 0.5, 1, 2, 3, 99]
    rb = {}
    for i in range(len(bins) - 1):
        s = (Ez - thr >= bins[i]) & (Ez - thr < bins[i + 1])
        if s.any():
            rb[f"{bins[i]}-{bins[i + 1]}"] = [int(s.sum()), round(float(hit[s].mean()), 3)]
    out["recall_by_exh_z_above_thr"] = rb
    ja, jb = match(Mx, Ex, 20.0)
    out["exhaustive_recall_of_mip"] = round(len(ja) / max(len(Mx), 1), 4)
    out["exhaustive_not_at_mip"] = int(len(Ex) - len(jb))
    ex_only = np.ones(len(Ex), bool)
    ex_only[jb] = False
    if ex_only.any():
        out["exhaustive_not_at_mip_z_median"] = round(float(np.median(Ez[ex_only])), 2)
        d, _ = cKDTree(Mx).query(Ex[ex_only])
        out["exhaustive_not_at_mip_within_68a_of_one"] = int((d < 68.3).sum())
    mm = np.ones(len(Mx), bool)
    mm[ja] = False
    out["mip_not_in_exhaustive_mip_z"] = np.round(Mz[mm], 2).tolist()
    ka, kb = match(Mx, Cx, 20.0)
    out["cascade_recall_of_mip"] = round(len(ka) / max(len(Mx), 1), 4)
    cm = np.ones(len(Cx), bool)
    cm[ib] = False
    out["cascade_not_in_exhaustive_z"] = np.round(Cz[cm], 2).tolist()[:40]
    out["missed_by_cascade_exh_z"] = np.round(Ez[~hit], 2).tolist()
    if len(ia):
        out["z_matched_cascade_minus_exhaustive_median"] = round(float(np.median(Cz[ib] - Ez[ia])), 3)
    out["exh_seconds"] = float(E["seconds"])
    print(json.dumps(out))


def cmd_calib(a):
    """Recall of RUN (against the MIP peaks) and picks per image of NULL runs (same images) as functions of the
    threshold, plain and with a depth prior (candidates whose depth lies outside the slab of the image's confident
    picks - z >= its threshold + 1, plane fitted by tm2d.depth_stats, slab = their 1-99 % range +- --margin A - are
    dropped; the same plane and slab are applied to the null run's candidates of that image)."""
    from celeris.tm2d import depth_stats
    meta = load_meta(a.meta)
    mp = np.load(a.mip)
    ts = np.round(np.arange(a.t0, a.t1 + 1e-9, 0.1), 2)
    rec = {p: np.zeros(len(ts)) for p in ("plain", "depth")}
    fps = {nr: {p: np.zeros(len(ts)) for p in ("plain", "depth")} for nr in a.null}
    n_mip, n_img = 0, {nr: 0 for nr in a.null}
    for m in select(meta, a.images):
        f = os.path.join(a.run, m["stem"] + ".npz")
        if not os.path.exists(f) or m["stem"] not in mp.files:
            continue
        r = np.load(f)
        thr = float(r["thr"])
        conf = r["z"] >= thr + 1
        ds = depth_stats(r["xy"][conf], r["dz"][conf])
        p = ds.get("plane") or [0.0, 0.0, float(np.median(r["dz"][conf])) if conf.any() else 0.0]

        def rel(xy, dz):
            return dz - (p[0] * xy[:, 0] + p[1] * xy[:, 1] + p[2])
        rc = rel(r["xy"][conf], r["dz"][conf])
        lo, hi = (np.percentile(rc, [1, 99]) if len(rc) >= 20 else (-np.inf, np.inf))
        lo, hi = lo - a.margin, hi + a.margin

        def inslab(xy, dz):
            q = rel(xy, dz)
            return (q >= lo) & (q <= hi)
        P = mp[m["stem"]]
        n_mip += len(P)
        ok = inslab(r["xy"], r["dz"])
        for i, t in enumerate(ts):
            for name, sel in (("plain", r["z"] >= t), ("depth", (r["z"] >= t) & ok)):
                ia, _ = match(P[:, :2], r["xy"][sel], a.radius)
                rec[name][i] += len(ia)
        for nr in a.null:
            fn = os.path.join(nr, m["stem"] + ".npz")
            if not os.path.exists(fn):
                continue
            q = np.load(fn)
            n_img[nr] += 1
            okq = inslab(q["xy"], q["dz"])
            for i, t in enumerate(ts):
                fps[nr]["plain"][i] += int((q["z"] >= t).sum())
                fps[nr]["depth"][i] += int(((q["z"] >= t) & okq).sum())
    out = dict(run=a.run, mip=n_mip, thresholds=ts.tolist(),
               recall={k: (v / max(n_mip, 1)).round(4).tolist() for k, v in rec.items()},
               fp_per_image={nr: {k: (v / max(n_img[nr], 1)).round(3).tolist() for k, v in d.items()}
                             for nr, d in fps.items()}, null_images=n_img)
    print(json.dumps(out))


def cmd_nulls(a):
    lv = [6.0, 6.5, 7.0, 7.25, 7.5]
    for run in a.runs:
        fs = sorted(f for f in glob.glob(os.path.join(run, "*.npz")))
        n_img, picks, at, zmax, secs, thr = 0, [], {v: 0 for v in lv}, [], [], []
        for f in fs:
            r = np.load(f)
            n_img += 1
            picks.append(int((r["z"] >= r["thr"]).sum()))
            for v in lv:
                at[v] += int((r["z"] >= v).sum())
            zmax.append(float(r["z"].max()) if len(r["z"]) else float("nan"))
            secs.append(float(r["seconds"]))
            thr.append(float(r["thr"]))
        info = json.load(open(os.path.join(run, "info.json"))) if os.path.exists(os.path.join(run, "info.json")) else {}
        print(json.dumps(dict(run=run, info=info, images=n_img, picks_at_threshold=int(sum(picks)),
                              per_image=picks, threshold_mean=round(float(np.mean(thr)), 3) if thr else None,
                              candidates_at=at, z_max=[round(v, 2) for v in zmax],
                              seconds_median=round(float(np.median(secs)), 1) if secs else None)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("meta")
    r.add_argument("out")
    r.add_argument("--images", default="all")
    r.add_argument("--null", default="none")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--template", default="same")
    r.add_argument("--template-apix", type=float, default=0.0)
    r.add_argument("--crop", default="")
    r.add_argument("--set", nargs="*", default=[])
    r.add_argument("--force", action="store_true")
    c = sp.add_parser("recon")
    c.add_argument("meta")
    c.add_argument("run")
    c.add_argument("--images", default="all")
    c.add_argument("--box", type=int, default=240)
    c.add_argument("--apix", type=float, default=1.75)
    c.add_argument("--top", type=int, default=0)
    c.add_argument("--min-z", type=float, default=0.0)
    c.add_argument("--sym", default="C1")
    c.add_argument("--diameter", type=float, default=0.0)
    c.add_argument("--omit", type=float, nargs=4, default=None)
    c.add_argument("--omit-res", type=float, default=4.0)
    c.add_argument("--save", default="")
    e = sp.add_parser("eval")
    e.add_argument("meta")
    e.add_argument("run")
    e.add_argument("--images", default="all")
    e.add_argument("--truth", default="")
    e.add_argument("--mip", default="")
    e.add_argument("--radius", type=float, default=20.0)
    e.add_argument("--thr", type=float, default=None)
    q = sp.add_parser("pairs")
    q.add_argument("meta")
    q.add_argument("run")
    q.add_argument("--images", default="all")
    q.add_argument("--mip", default="")
    q.add_argument("--dist", type=float, default=68.3)
    q.add_argument("--thr", type=float, default=None)
    g = sp.add_parser("merge")
    g.add_argument("meta")
    g.add_argument("dest")
    g.add_argument("runs", nargs="+")
    g.add_argument("--image", default="105")
    g.add_argument("--mip-dir", default="")
    w = sp.add_parser("zmapstats")
    w.add_argument("meta")
    w.add_argument("file")
    w.add_argument("--image", default="105")
    w.add_argument("--tile", type=float, default=400.0)
    w.add_argument("--excl", type=float, default=200.0)
    u = sp.add_parser("nulltail")
    u.add_argument("file")
    u.add_argument("--win", type=int, default=5)
    u.add_argument("--border", type=int, default=8)
    x = sp.add_parser("exhcmp")
    x.add_argument("exh")
    x.add_argument("run_npz")
    x.add_argument("--mip", required=True)
    x.add_argument("--stem", required=True)
    x.add_argument("--ymax", type=float, default=1e9)
    k = sp.add_parser("calib")
    k.add_argument("meta")
    k.add_argument("run")
    k.add_argument("--null", nargs="+", default=[])
    k.add_argument("--mip", required=True)
    k.add_argument("--images", default="all")
    k.add_argument("--radius", type=float, default=20.0)
    k.add_argument("--margin", type=float, default=100.0)
    k.add_argument("--t0", type=float, default=6.5)
    k.add_argument("--t1", type=float, default=8.0)
    n = sp.add_parser("nulls")
    n.add_argument("runs", nargs="+")
    a = ap.parse_args(argv)
    cmds = {"run": cmd_run, "recon": cmd_recon, "eval": cmd_eval, "pairs": cmd_pairs, "merge": cmd_merge,
            "zmapstats": cmd_zmapstats, "nulltail": cmd_nulltail, "exhcmp": cmd_exhcmp, "calib": cmd_calib,
            "nulls": cmd_nulls}
    return cmds[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Null controls for helical refinement: are the half maps independent over every shell, the joined start included?

    python scripts/helical_null_control.py synthetic --seeds 0 1 2 --out DIR [--signals band noise]
           [--starts map cylinder cylinder_nolock] [--cut 8] [--box 128] [--apix 1.2] [--filaments 200] [--per 30]
           [--noise 6] [--gpus 0]
    python scripts/helical_null_control.py randomise SRC_DIR DST_DIR --beyond 4 --seed 0 [--mode phase|remove]
    python scripts/helical_null_control.py tail JOB_DIR --cut 8 --case H1b --condition removed --start cyl_lock --out F
    python scripts/helical_null_control.py tailtable PART.json ... --out F
    python scripts/helical_null_control.py refine ROOT --particles 89 --poses 88 --reference 88 --like 90 --gpus 0
    python scripts/helical_null_control.py refine ROOT --particles 4 --set helical_rise_a=1.399 \
           helical_twist_deg=-22.0356 helical_start=cylinder --gpus 0
    python scripts/helical_null_control.py job JOB_DIR --cut 4 --case tmv_hr --condition randomised --seed 0 --out F
    python scripts/helical_null_control.py edge JOB_DIR --cut 4 --case tmv_hr --condition randomised --out F
    python scripts/helical_null_control.py nullband --pairs 30 --out F
    python scripts/helical_null_control.py collect PART.json ... --out RECORD.json

synthetic: the helix of scripts/helical_fsc_truth.py (rise 4.8 A, twist -101.2 deg, box 128 at 1.2 A/px, 200
filaments x 30 side-view segments, white noise 6 x the projections' sd) in two data sets per seed: "band" = the truth
low-passed with a hard edge at --cut A before projection (no signal past it), "noise" = the noise alone on the same
geometry (psi priors, filaments). Each refined as helical Refine3D does it (jobs._helical_start, rc.scale_start,
rc.engine_args of the default Refine3DSettings, refine_particles with the job's arguments; halves by filament): start
"map" (the truth low-passed to 15 A, poses perturbed 2 deg / 1 A; no joined iterations, the job's rule for a map start),
"cylinder" (featureless cylinder from the priors, helical_lock_iters 8 at lock_res_a 12 A, 3 starts: the defaults) and
"cylinder_nolock" (helical_lock_iters 0). Reported per run: the FSC set in the helical FSC mask (fscset.fsc_set,
helical=True: corrected, tight, unmasked with tapered z faces) and, beyond --cut and beyond 12 A, the corrected curve's
mean, maximum and shells above 0.143. A reference row per seed and data set ("independent"): the map-start halves'
mean low-passed (hard) to --cut plus two independent noises with the spectrum of the halves' difference (random
phases) - what two halves that share nothing past --cut read through the same mask.

randomise: every .mrcs in SRC_DIR -> DST_DIR (same names, dtype, header pixel size) with the phases of each image's
spectrum past --beyond A replaced by those of white noise (Chen et al. 2013 noise substitution; amplitudes kept);
--mode remove: amplitude and phase past --beyond replaced by white noise with the image's own mean shell power (nothing
of the data left there; --beyond 10000: pure noise).

tail: a finished Refine3D's corrected curve per shell past --cut and the halves' past-cut content alone (high-passed
before the mask), band-edge crossing, shared band; tailtable: those parts averaged over seeds
(records/benchmarks/helical-rerun.md).

refine: a Refine3D in a project copy through the API (inline): --like JOB's settings or the defaults, then --set.

job: a finished Refine3D job's own FSC record (data/jNNN_fsc.json, every curve) -> the same statistics beyond --cut.

nullband: the per-shell spread of the corrected FSC of independent noise pairs through the reported screw
symmetrisation and the synthetic runs' FSC mask (the null for a helical half-map pair).

collect: part files -> one record (public_record.public_arguments per part; no paths)."""
import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from public_record import public_arguments  # noqa: E402

LOCK_RES_A = 12.0           # the default lock_res_a: shells past it are reported too
START_MAP_A = 15.0          # the map start's low-pass
SKIP = 2                    # "beyond_cut2": shells past the cut + this many (the edge's shell holds data: the half maps'
#                             average vs the truth reads ~0.4 there - interpolation, shell binning, the mask's spread)


def band_stats(f, box_a: float, cut_a: float, thr: float = 0.143, skip: int = 0) -> dict:
    """The curve's shells finer than cut_a (k > box_a / cut_a + skip, finite): count, mean, max (and where), shells
    above thr."""
    f = np.asarray(f, float)
    k = np.arange(len(f))
    sel = (k > box_a / cut_a + skip) & np.isfinite(f) & (k >= 1)
    if not sel.any():
        return dict(shells=0)
    v = f[sel]
    i = int(np.argmax(v))
    return dict(shells=int(sel.sum()), mean=round(float(v.mean()), 4), max=round(float(v.max()), 4),
                max_at_a=round(float(box_a / k[sel][i]), 2), above_0143=int((v > thr).sum()),
                sd=round(float(v.std()), 4))


def curves_out(cur: dict, box_a: float, cut_a: float) -> dict:
    keep = ("corrected", "tight", "unmasked", "randomised")
    out = dict(curves={k: [None if not np.isfinite(x) else round(float(x), 4) for x in cur[k]] for k in keep if k in cur})
    for k in ("corrected", "tight", "unmasked"):
        if k in cur:
            out[f"beyond_cut_{k}"] = band_stats(cur[k], box_a, cut_a)
    out["beyond_cut2_corrected"] = band_stats(cur["corrected"], box_a, cut_a, skip=SKIP)   # past the edge's own shells
    out["beyond_12A_corrected"] = band_stats(cur["corrected"], box_a, LOCK_RES_A)
    return out


# ---------------------------------------------------------------------------------------------------- synthetic
def synthetic(a):
    import mrcfile
    import pandas as pd
    import torch
    from celeris import abinitio as ab
    from celeris import fscset
    from celeris import gpu
    from celeris import helical as hx
    from celeris import jobs as J
    from celeris import refinecore as rc
    from celeris.filament import half_sets
    from celeris.maputil import resolution_from_fsc
    from celeris.session import Session
    import helical_fsc_truth as T

    b, apix, cut = a.box, a.apix, a.cut
    box_a = b * apix
    outer = 45.0
    os.makedirs(a.out, exist_ok=True)
    dev = gpu.default()             # (the ledger slot: main(), shared with up to jobs_per_gpu such processes)
    truth = T.truth_map(b, apix, dev)
    k = torch.fft.fftfreq(b, d=apix, device=dev)
    kz = torch.fft.rfftfreq(b, d=apix, device=dev)
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    band = torch.fft.irfftn(torch.fft.rfftn(truth) * (kk <= 1.0 / cut), s=truth.shape)
    V = ab.Volume(b, dev)
    V.set_real(band)
    init = ab.Volume(b, dev)
    init.set_real(truth)
    ab.lowpass(init, START_MAP_A, box_a)
    start_map = init.real().clone()
    del init
    _, fm = hx.helical_masks(b, apix, outer, 0.0, 0.3, dev)
    runs = []
    for seed in a.seeds:
        g = torch.Generator().manual_seed(1000 + seed)
        n = a.filaments * a.per
        fil = torch.arange(a.filaments).repeat_interleave(a.per)
        prior = (torch.rand(a.filaments, generator=g) * 360)[fil]
        polar = torch.where(torch.rand(a.filaments, generator=g) < 0.5, 0.0, 180.0)[fil]
        psi = prior + polar + torch.randn(n, generator=g) * 2.0
        rot = torch.rand(n, generator=g) * 360
        tilt = 90 + torch.randn(n, generator=g) * 3.0
        A = ab.euler_to_matrix(rot, tilt, psi)
        t = torch.randn(n, 2, generator=g) * 2.0
        E = hx._rz(torch.randn(n, generator=g) * 2.0) @ ab.euler_to_matrix(torch.zeros(n), torch.randn(n, generator=g),
                                                                             torch.zeros(n))
        A0, t0 = A @ E, t + torch.randn(n, 2, generator=g) * 1.0
        half = torch.as_tensor(half_sets(fil.numpy(), seed=1 + seed))
        parts = pd.DataFrame(dict(rlnAnglePsiPrior=prior.numpy().astype(np.float64), rlnHelicalTubeID=fil.numpy() + 1,
                                  celMovie=np.zeros(n, np.int64)))
        src = type("Src", (), dict(parts=parts))()
        img_idx = np.arange(n)
        for signal in a.signals:
            gn = torch.Generator().manual_seed(2000 + seed)
            if signal == "band":
                img = T.project(V, A, t, b, apix)
                img = img / img.std() + a.noise * torch.randn(img.shape, generator=gn)
            else:
                img = a.noise * torch.randn((n, b, b), generator=gn)
            path = os.path.join(a.out, f"seed{seed}_{signal}.mrcs")
            with mrcfile.new(path, overwrite=True) as f:
                f.set_data(img.numpy().astype(np.float32))
                f.voxel_size = apix
            del img
            ses = Session(os.path.join(a.out, f"work_seed{seed}_{signal}"), log=lambda *x: None)
            ses.load(path, diameter=0.8 * box_a, max_res=2.0 * apix, gpus=a.gpus, image_mask_a=-1.0,
                     nyquist_margin=1.0, store_bits=J.STORE_BITS_3D)
            clf = ses.clf
            clf.align_window = True
            clf._wait_loaded(clf.N)
            idx = torch.arange(clf.N)
            halves_map = None
            for start in a.starts:
                cyl = start != "map"
                lock = 0 if start == "cylinder_nolock" else 8
                s = J.Refine3DSettings(helical_rise_a=T.RISE, helical_twist_deg=T.TWIST, helical_outer_a=2 * outer,
                                       helical_start="map" if not cyl else "cylinder", helical_lock_iters=lock,
                                       helical_lock_res_a=LOCK_RES_A, helical_start_seed=seed, gpus=a.gpus)
                logged = []
                logf = logged.append
                hel, info, A_, t_, vol_, h0, g_at = J._helical_start(
                    None, None, src, img_idx, clf, s, A0.clone(), t0.clone(), None if cyl else start_map.clone(), None,
                    not cyl, cyl, logf)
                seed_starts = info.pop("seed_starts", None)
                res0 = (s.res_start_a or 20.0) if cyl else float(s.res_start_a or max(8.0, START_MAP_A))
                vol_, _, sc = rc.scale_start(clf, idx, A_, t_, vol_, b, res0, "the reference", logf, [], None,
                                             sign=not cyl)
                core = rc.engine_args(s, src=src, img=img_idx, log=logf, limit_tilt=0.0)
                mem_auto, _ = J.membrane_args(s, core, helical=True)
                t1 = time.time()
                maps, Af, tf, z, fscs, res, vols = ab.refine_particles(
                    clf, idx, A_, t_, [vol_.to(dev)], **core, settle_from=1, res_start=res0, step_cap=None,
                    global_at=tuple(sorted(set(g_at))), global_res=s.global_res_a, box=b,
                    global_method=s.global_method, global_low_weight=float(s.global_low_weight),
                    anneal_basins=J.anneal_arg(s), half=half, solvent_mask=None, rescue_frac=s.rescue_frac,
                    rescue_at=tuple(s.rescue_iters), rescue_shift=s.rescue_shift_a, rescue_res=s.rescue_res_a,
                    rescue_topk=s.rescue_topk, view_gamma=float(s.rebalance), anti_trap=float(s.anti_trap),
                    late_rescue=tuple(s.late_rescue_iters), late_rescue_frac=s.late_rescue_frac, helical=hel,
                    ewald=0.0, seed_starts=seed_starts, membrane_auto=mem_auto, log=logf)
                dt = time.time() - t1
                h1, h2 = vols[0][0].real(), vols[0][1].real()
                fmask = hx.helical_masks(b, apix, hel.outer_a, hel.inner_a, hel.z_percentage, dev)[1]
                cur = fscset.fsc_set(h1, h2, fmask, apix, diameter_a=2 * hel.outer_a, device=dev, helical=True)
                eng = fscs[0].detach().cpu().numpy()
                hs = J._helical_summary(hel)
                row = dict(seed=seed, signal=signal, start=start, lock_iters=lock if cyl else 0,
                           lock_record=dict(hel.lock_record), seconds=round(dt, 1),
                           reported_a=round(float(ab.refine_particles.last_res_reported[0]), 2),
                           corrected_0143_a=round(float(resolution_from_fsc(torch.as_tensor(cur["corrected"]).nan_to_num(0), box_a)), 2),
                           rise_a=round(float(hs["rise_a"]), 4), twist_deg=round(float(hs["twist_deg"]), 3),
                           start_scale=round(float(sc), 4),
                           engine_beyond_cut=band_stats(eng, box_a, cut),
                           **curves_out(cur, box_a, cut))
                if a.fixed_check:       # the halves again at the final poses, C1 (no screw), and then screw-averaged
                    from celeris.reconstruct import backproject, solve_halves
                    Ac, tc = Af, tf
                    while Ac.ndim > 3:
                        Ac = Ac[:, 0]
                    while tc.ndim > 2:
                        tc = tc[:, 0]
                    hv = backproject(clf, idx, Ac, tc, half, "C1", b=b, pad=2)
                    solve_halves(hv)
                    c1, c2 = hv[0].real(), hv[1].real()
                    lim = shared_limit_a(row, box_a, b)
                    fc = {}
                    for nm, (x1, x2) in (("C1", (c1, c2)), ("screw", tuple(hx.symmetrize_reported(
                            x, apix, *hel.halves_sym[i], hel.sym, hel.z_percentage, final=True) for i, x in enumerate((c1, c2))))):
                        cf = fscset.fsc_set(x1, x2, fmask, apix, diameter_a=2 * hel.outer_a, device=dev, helical=True)
                        fc[nm] = dict(tail_past_shared=tail(cf["corrected"], box_a, lim, 4) if lim else None,
                                      tail_past_cut=tail(cf["corrected"], box_a, cut, 5),
                                      reported_a=round(float(resolution_from_fsc(
                                          torch.as_tensor(cf["corrected"]).nan_to_num(0), box_a)), 2))
                    row["fixed_poses"] = dict(shared_limit_a=lim, **fc)
                    print(f"   fixed poses (shared limit {lim} A): " + "; ".join(
                        f"{k} {v['reported_a']} A, past limit {v['tail_past_shared']}" for k, v in fc.items()), flush=True)
                    del hv, c1, c2
                if signal == "band":
                    row["truth_fsc_avg_beyond_cut"] = band_stats(
                        ab.fsc_maps(0.5 * (h1 + h2) * fmask, truth * fmask).cpu().numpy(), box_a, cut)
                print(f"seed {seed} {signal:5s} {start:15s} reported {row['reported_a']:6.2f} A | beyond {cut:g} A "
                      f"corrected mean {row['beyond_cut_corrected'].get('mean')} max "
                      f"{row['beyond_cut_corrected'].get('max')} n>0.143 {row['beyond_cut_corrected'].get('above_0143')}"
                      f" | beyond 12 A mean {row['beyond_12A_corrected'].get('mean')} max "
                      f"{row['beyond_12A_corrected'].get('max')} | lock {row['lock_record']} | {dt:.0f} s", flush=True)
                runs.append(row)
                if start == "map":
                    halves_map = (h1.clone(), h2.clone())
                del maps, vols, h1, h2
                _dump(a, runs)
            if halves_map is not None:          # the reference: halves that share nothing past the cut
                h1, h2 = halves_map
                kf = torch.fft.fftfreq(b, d=apix, device=dev)
                kr = torch.sqrt(kf[:, None, None] ** 2 + kf[None, :, None] ** 2 + kf[None, None, :] ** 2)
                L = torch.fft.ifftn(torch.fft.fftn(0.5 * (h1 + h2)) * (kr <= 1.0 / cut)).real
                D = torch.fft.fftn((h1 - h2) / 2 ** 0.5)
                gr = torch.Generator(device="cpu").manual_seed(3000 + seed)

                def noise():
                    ph = torch.fft.fftn(torch.randn((b, b, b), generator=gr).to(dev))
                    return torch.fft.ifftn(D.abs() * ph / ph.abs().clamp_min(1e-30)).real * 2 ** 0.5
                cur = fscset.fsc_set(L + noise(), L + noise(), fm, apix, diameter_a=2 * outer, device=dev, helical=True)
                runs.append(dict(seed=seed, signal=signal, start="independent", **curves_out(cur, box_a, cut)))
                print(f"seed {seed} {signal:5s} independent      | beyond {cut:g} A corrected mean "
                      f"{runs[-1]['beyond_cut_corrected'].get('mean')} max {runs[-1]['beyond_cut_corrected'].get('max')}",
                      flush=True)
                _dump(a, runs)
            del ses, clf
            gpu.empty_cache() if hasattr(gpu, "empty_cache") else None
            os.remove(path)


def _dump(a, runs):
    rec = dict(script="scripts/helical_null_control.py synthetic", arguments=public_arguments(a),
               data=dict(kind="synthetic helix (scripts/helical_fsc_truth.py)", box=a.box, apix_a=a.apix,
                         segments=a.filaments * a.per, filaments=a.filaments, noise_x_sd=a.noise,
                         band_cut_a=a.cut, start_map_a=START_MAP_A), runs=runs)
    with open(os.path.join(a.out, f"part_synthetic_{'_'.join(map(str, a.seeds))}.json"), "w") as f:
        json.dump(rec, f)


# ---------------------------------------------------------------------------------------------------- randomise
def randomise(a):
    import mrcfile
    os.makedirs(a.dst, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src, "*.mrcs")))
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    tot = 0
    for fn in files:
        with mrcfile.mmap(fn, permissive=True, mode="r") as m:
            data = np.array(m.data)
            vs = m.voxel_size
            apix = float(vs.x)
        x = data.astype(np.float32).reshape((-1,) + data.shape[-2:])
        n, ny, nx = x.shape
        ky = np.fft.fftfreq(ny, d=apix)
        kx = np.fft.rfftfreq(nx, d=apix)
        kr2 = ky[:, None] ** 2 + kx[None, :] ** 2
        sel = kr2 > (1.0 / a.beyond) ** 2
        shell = np.rint(np.sqrt(kr2) * nx * apix).astype(np.int64)       # integer pixel shells of the image
        ns = int(shell.max()) + 1
        y = np.empty_like(x)
        for i in range(n):
            F = np.fft.rfft2(x[i])
            P = np.fft.rfft2(rng.standard_normal((ny, nx)))     # white noise: Hermitian-consistent random phases
            if a.mode == "phase":       # amplitudes kept, phases of white noise
                F = np.where(sel, np.abs(F) * P / np.maximum(np.abs(P), 1e-20), F)
            else:                       # "remove": amplitude and phase replaced by white noise scaled to the image's
                pw = np.bincount(shell.ravel(), (np.abs(F) ** 2).ravel(), ns) / np.maximum(   # own mean shell power
                    np.bincount(shell.ravel(), (np.abs(P) ** 2).ravel(), ns), 1e-30)
                F = np.where(sel, P * np.sqrt(pw)[shell], F)
            y[i] = np.fft.irfft2(F, s=(ny, nx))
        y = y.astype(data.dtype).reshape(data.shape)
        out = os.path.join(a.dst, os.path.basename(fn))
        with mrcfile.new(out + ".tmp", overwrite=True) as m:
            m.set_data(y)
            m.voxel_size = vs
        os.replace(out + ".tmp", out)
        tot += n
    print(f"{tot} images in {len(files)} stacks: past {a.beyond:g} A {a.mode} (seed {a.seed}), "
          f"{time.time() - t0:.0f} s")


# ---------------------------------------------------------------------------------------------------- refine
def refine(a):
    """A helical Refine3D in a project (a copy) through the API, run in this process: the settings of --like (a job
    there) or the defaults, then --set name=value pairs."""
    import celeris as cel
    from celeris import jobs as J
    from helical_rerun_chain import parse_value
    if a.hold:                                      # a slot in the machine's GPU ledger (inline jobs take none)
        from helical_rerun_chain import hold_gpu
        hold_gpu(a.gpus, a.hold, "helical null control")
    prj = cel.open(a.root)
    fields = {f.name for f in __import__("dataclasses").fields(J.Refine3DSettings)}
    st = {}
    if a.like:
        p = prj.job(a.like).params
        st = {k: v for k, v in p.items() if k in fields and k not in ("gpus", "particles", "poses", "reference", "helix")}
    for kv in a.set or []:
        k, v = kv.split("=", 1)
        st[k] = parse_value(v)
    ins = dict(particles=a.particles)
    if a.poses:
        ins.update(poses=a.poses)
    if a.reference:
        ins.update(reference=a.reference)
    if a.type == "Refine3D":
        r = prj.refine3d(**ins, **st, gpus=a.gpus, label=a.label, inline=True, log=False)
    else:                                           # e.g. Reconstruct at fixed poses (--set sym=C1 pad=1)
        r = prj.run(a.type, ins, st, gpus=a.gpus, label=a.label, inline=True, log=False)
    print(f"job {r.id} {r.name}: {(r.summary or {}).get('resolution_a')} A", flush=True)


# ---------------------------------------------------------------------------------------------------- job
def _find(d, key):
    if isinstance(d, dict):
        for k, v in d.items():
            if k == key and v:
                return v
            got = _find(v, key)
            if got:
                return got
    elif isinstance(d, list):
        for v in d:
            got = _find(v, key)
            if got:
                return got
    return None


def job(a):
    fn = sorted(f for f in glob.glob(os.path.join(a.job_dir, "data", "j*_fsc.json"))
                if f.endswith("_fsc.json") and "sharpen" not in f)[0]
    d = json.load(open(fn))
    box_a = float(d["box_a"])
    cur = {k: np.array([np.nan if x is None else x for x in v], float) for k, v in d["curves"].items()}
    summ = json.load(open(os.path.join(a.job_dir, "summary.json")))
    params = json.load(open(os.path.join(a.job_dir, "job.json")))["params"]
    hel = summ.get("helical") or {}
    row = dict(case=a.case, condition=a.condition, seed=a.seed, cut_a=a.cut, randomised_beyond_a=a.cut if a.condition != "control"
               else None, reported_a=d.get("resolution_a"), seconds=summ.get("seconds"),
               particles=summ.get("particles_used"), rise_a=hel.get("rise_a"), twist_deg=hel.get("twist_deg"),
               start=hel.get("start"), seeds=hel.get("seeds"), lock=_find(summ, "helical_lock"),
               settings={k: params[k] for k in sorted(params) if k.startswith("helical_") or k in (
                   "n_iter", "pad", "sym", "mask", "local_reg", "subpixel", "insertion", "res_start_a", "global_iters")},
               box_a=box_a, **curves_out(cur, box_a, a.cut))
    rec = dict(script="scripts/helical_null_control.py job", arguments=public_arguments(a), runs=[row])
    with open(a.out, "w") as f:
        json.dump(rec, f)
    c = row["beyond_cut_corrected"]
    print(f"{a.case} {a.condition} seed {a.seed}: reported {row['reported_a']} A; beyond {a.cut:g} A corrected mean "
          f"{c.get('mean')} max {c.get('max')} at {c.get('max_at_a')} A, n>0.143 {c.get('above_0143')} of "
          f"{c.get('shells')}")


def tail(f, box_a: float, cut_a: float, n: int = 5) -> list:
    """The curve's shells +2 .. +n+1 past the cut (the edge's own shell, +1, left out)."""
    k0 = int(math.floor(box_a / cut_a)) + 1                   # first shell past the cut: the edge shell
    return [None if not np.isfinite(f[k]) else round(float(f[k]), 3) for k in range(k0 + 1, k0 + 1 + n)]


def fixed(a):
    """Half maps made at fixed poses (a Reconstruct job, C1) -> the FSC set in the helical FSC mask of the refinement
    named by --like (its outer diameter, z_percentage, rise / twist), for the halves as they are (C1) and each put
    through the screw symmetrisation: the reported one (symmetrize_reported final: SLAB_UP_FINAL, SLAB_EDGE_PX), the
    iterations' one (SLAB_UP) and, as a reference, the refinement's own half maps. Per variant the corrected curve's
    shells past --cut + 2 .. + 6 and its mean past --cut + 2."""
    import torch
    from celeris import fscset
    from celeris import gpu
    from celeris import helical as hx
    from celeris.maputil import read_mrc
    dev = gpu.default()

    def halves(job_dir):
        mp = os.path.join(job_dir, "maps")
        h1n = next(f for f in sorted(os.listdir(mp)) if f.endswith("half1_unfil.mrc"))
        out = []
        for nm in (h1n, h1n.replace("half1", "half2")):
            v, apix = read_mrc(os.path.join(mp, nm))
            out.append(torch.as_tensor(np.asarray(v, np.float32), device=dev))
        return out, float(apix)
    summ = json.load(open(os.path.join(a.like, "summary.json")))
    hel = summ["helical"]
    (h1, h2), apix = halves(a.job_dir)
    b = h1.shape[0]
    box_a = b * apix
    outer = 0.5 * float(hel["outer_diameter_a"])
    zp = float(hel.get("z_percentage") or 0.3)
    rise, twist = float(hel["rise_a"]), float(hel["twist_deg"])
    _, fm = hx.helical_masks(b, apix, outer, 0.0, zp, dev)
    rows = {}

    from celeris.abinitio import _fsc_shells as _fs, _fsc_spectra as _fsp
    k_edge = int(math.floor(box_a / a.cut)) + 1
    sh_, m_s, full_ = _fs(b, dev)

    def alone(x1, x2):          # the halves' content past the edge + 1 alone (high-passed before the mask), plain FSC
        F1, F2 = torch.fft.rfftn(x1), torch.fft.rfftn(x2)
        keep = full_ >= k_edge + 1
        y1 = torch.fft.irfftn(torch.where(keep, F1, torch.zeros_like(F1)), s=x1.shape) * fm
        y2 = torch.fft.irfftn(torch.where(keep, F2, torch.zeros_like(F2)), s=x2.shape) * fm
        f = _fsp(torch.fft.rfftn(y1), torch.fft.rfftn(y2), sh_, m_s).cpu().numpy().astype(float)
        return [round(float(f[k]), 3) for k in range(k_edge + 1, min(b // 2, k_edge + 9))]

    def put(name, x1, x2):
        cur = fscset.fsc_set(x1, x2, fm, apix, diameter_a=2 * outer, device=dev, helical=True)
        rows[name] = dict(tail_corrected=tail(cur["corrected"], box_a, a.cut), tail_unmasked=tail(cur["unmasked"], box_a, a.cut),
                          alone_past_cut=alone(x1, x2),
                          past_cut2=band_stats(cur["corrected"], box_a, a.cut, skip=SKIP),
                          curves={k: [None if not np.isfinite(x) else round(float(x), 4) for x in cur[k]]
                                  for k in ("corrected", "unmasked", "tight")})
        print(f"{name:28s} corrected +2..+6 {rows[name]['tail_corrected']}  alone +2..+9 {rows[name]['alone_past_cut']}  "
              f"past +2 mean {rows[name]['past_cut2'].get('mean')} max {rows[name]['past_cut2'].get('max')}", flush=True)
    put("C1 (no screw)", h1, h2)
    s1, s2 = (hx.symmetrize_reported(x, apix, rise, twist, "C1", zp, final=True) for x in (h1, h2))
    put("screw, reported (final)", s1, s2)
    del s1, s2
    s1, s2 = (hx.symmetrize_reported(x, apix, rise, twist, "C1", zp, final=False) for x in (h1, h2))
    put("screw, iterations", s1, s2)

    del s1, s2
    s1, s2 = (hx.symmetrize_reported(x, apix, rise, twist, "C1", 2 * zp, final=True) for x in (h1, h2))
    put(f"screw, slab z {2 * zp:g}", s1, s2)
    del s1, s2
    # the proposed correction: the phases randomised (past k_r, as corrected_masked_fsc chooses it from the reported
    # halves' unmasked FSC) BEFORE the screw averaging, the randomised halves then averaged and masked like the real ones
    from celeris import abinitio as ab
    L = lambda x: hx.symmetrize_reported(x, apix, rise, twist, "C1", zp, final=True)      # noqa: E731
    s1, s2 = L(h1), L(h2)
    f_c, f_m, f_r_after, f_un, k_r = ab.corrected_masked_fsc(s1, s2, fm, parts=True)
    sh, m_, full = ab._fsc_shells(b, dev)
    rand = full >= k_r
    noise = ab.phase_noise(tuple(h1.shape), 0, 2 * a.n_rand)
    f_rb = torch.zeros_like(f_m)
    for i in range(a.n_rand):
        out = []
        for j, h in enumerate((h1, h2)):
            ft = torch.fft.rfftn(h)
            ph = torch.fft.rfftn(noise[2 * i + j].to(dev))
            ph = ph / ph.abs().clamp_min(1e-30)
            out.append(L(torch.fft.irfftn(torch.where(rand, ft.abs() * ph, ft), s=h.shape)) * fm)
        f_rb += ab._fsc_spectra(torch.fft.rfftn(out[0]), torch.fft.rfftn(out[1]), sh, m_)
    f_rb /= a.n_rand
    f_new = f_m.clone()
    hi = torch.arange(len(f_new), device=f_new.device) > k_r
    f_new[hi] = (f_m[hi] - f_rb[hi]) / (1 - f_rb[hi]).clamp_min(1e-6)
    f_new = f_new.cpu().numpy().astype(float)
    from celeris.maputil import resolution_from_fsc
    rows["proposed: randomised before the screw"] = dict(
        k_r=int(k_r), tail_corrected=tail(f_new, box_a, a.cut), past_cut2=band_stats(f_new, box_a, a.cut, skip=SKIP),
        reported_a=round(float(resolution_from_fsc(torch.as_tensor(f_new), box_a)), 3),
        reported_now_a=round(float(resolution_from_fsc(f_c.cpu(), box_a)), 3),
        randomised_after=tail(f_r_after.cpu().numpy(), box_a, a.cut), randomised_before=tail(f_rb.cpu().numpy(), box_a, a.cut),
        curves=dict(corrected=[round(float(x), 4) for x in f_new], tight=[round(float(x), 4) for x in f_m.cpu()]))
    r_ = rows["proposed: randomised before the screw"]
    print(f"{'proposed (rand. before screw)':28s} corrected +2..+6 {r_['tail_corrected']}  past +2 mean "
          f"{r_['past_cut2'].get('mean')} max {r_['past_cut2'].get('max')}; reported {r_['reported_a']} A (now "
          f"{r_['reported_now_a']} A); k_r {k_r}; randomised after / before the screw {r_['randomised_after']} / "
          f"{r_['randomised_before']}", flush=True)
    del s1, s2, out, noise
    if a.refined:
        (r1, r2), _ = halves(a.refined)
        put("refinement's own halves", r1, r2)
    rec = dict(script="scripts/helical_null_control.py fixed", arguments=public_arguments(a), case=a.case,
               condition=a.condition, cut_a=a.cut, box=b, apix_a=round(apix, 4), rise_a=rise, twist_deg=twist,
               variants=rows)
    with open(a.out, "w") as f:
        json.dump(rec, f)


def edge(a):
    """A finished helical job's half maps -> the reported crossing (its fsc.json) beside fscset.band_edge_curve's (the
    helical FSC mask of the job: outer diameter, z_percentage)."""
    import torch
    from celeris import fscset
    from celeris import gpu
    from celeris import helical as hx
    from celeris.maputil import read_mrc
    dev = gpu.default()
    hel = json.load(open(os.path.join(a.job_dir, "summary.json")))["helical"]
    mp = os.path.join(a.job_dir, "maps")
    n1 = next(f for f in sorted(os.listdir(mp)) if f.endswith("half1_unfil.mrc"))
    v1, apix = read_mrc(os.path.join(mp, n1))
    v2, _ = read_mrc(os.path.join(mp, n1.replace("half1", "half2")))
    h1, h2 = (torch.as_tensor(np.asarray(v, np.float32), device=dev) for v in (v1, v2))
    b = h1.shape[0]
    box_a = b * float(apix)
    _, fm = hx.helical_masks(b, float(apix), 0.5 * float(hel["outer_diameter_a"]), 0.0,
                             float(hel.get("z_percentage") or 0.3), dev)
    fj = sorted(f for f in glob.glob(os.path.join(a.job_dir, "data", "j*_fsc.json")) if "sharpen" not in f)[0]
    rep = float(json.load(open(fj))["resolution_a"])
    kc = int(round(box_a / rep))
    be = fscset.band_edge_curve(h1, h2, fm, float(apix), kc)
    row = dict(case=a.case, condition=a.condition, seed=a.seed, reported_a=rep, reported_shell=kc,
               band_edge_a=be["crossing_a"], band_edge_shell=be["crossing_shell"], band_edge=be,
               cut_a=a.cut or None, cut_shell=None if not a.cut else round(box_a / a.cut, 1))
    print(f"{a.case} {a.condition} seed {a.seed}: reported {rep:.3f} A (shell {kc}), band-edge {be['crossing_a']} A "
          f"(shell {be['crossing_shell']})" + (f"; data cut {a.cut:g} A = shell {box_a / a.cut:.1f}" if a.cut else ""))
    with open(a.out, "w") as f:
        json.dump(dict(script="scripts/helical_null_control.py edge", arguments=public_arguments(a), runs=[row]), f)


def tailjob(a):
    """A finished Refine3D (helical or not) -> per shell past --cut: the job's corrected and unmasked curves, and the
    plain masked FSC of the halves' content past the cut alone (shells below edge + 2 removed before the mask: what the
    halves share there, without the correction's spread from inside the band); the band-edge crossing; the band the
    half-set record declares shared; the reported crossing in shells past the cut. Mask: the helical FSC mask of the
    job (helical) or the job's own mask file (single particle)."""
    import torch
    from celeris import fscset
    from celeris import gpu
    from celeris import helical as hx
    from celeris.abinitio import _fsc_shells, _fsc_spectra
    from celeris.maputil import read_mrc, resolution_interpolated
    dev = gpu.default()
    summ = json.load(open(os.path.join(a.job_dir, "summary.json")))
    hel = summ.get("helical") or {}
    mp = os.path.join(a.job_dir, "maps")
    n1 = next(f for f in sorted(os.listdir(mp)) if f.endswith("half1_unfil.mrc"))
    v1, apix = read_mrc(os.path.join(mp, n1))
    v2, _ = read_mrc(os.path.join(mp, n1.replace("half1", "half2")))
    h1, h2 = (torch.as_tensor(np.asarray(v, np.float32), device=dev) for v in (v1, v2))
    b = int(h1.shape[0])
    apix = float(apix)
    box_a = b * apix
    if hel:
        _, fm = hx.helical_masks(b, apix, 0.5 * float(hel["outer_diameter_a"]), 0.0,
                                 float(hel.get("z_percentage") or 0.3), dev)
    else:
        mk, _ = read_mrc(os.path.join(mp, n1.replace("half1_unfil", "mask")))
        fm = torch.as_tensor(np.asarray(mk, np.float32), device=dev)
    fj = sorted(f for f in glob.glob(os.path.join(a.job_dir, "data", "j*_fsc.json")) if "sharpen" not in f)[0]
    d = json.load(open(fj))
    cur = {k: np.array([np.nan if x is None else x for x in v], float) for k, v in d["curves"].items()}
    rep = float(d["resolution_a"])
    k_edge = int(math.floor(box_a / a.cut)) + 1             # first shell past the cut (holds the edge's own content)
    sh, m_, full = _fsc_shells(b, dev)
    F1, F2 = torch.fft.rfftn(h1), torch.fft.rfftn(h2)
    keep = full >= k_edge + 1
    x1 = torch.fft.irfftn(torch.where(keep, F1, torch.zeros_like(F1)), s=h1.shape) * fm
    x2 = torch.fft.irfftn(torch.where(keep, F2, torch.zeros_like(F2)), s=h2.shape) * fm
    hp = _fsc_spectra(torch.fft.rfftn(x1), torch.fft.rfftn(x2), sh, m_).cpu().numpy().astype(float)
    ks = list(range(k_edge, min(b // 2, k_edge + a.n)))
    kc = int(round(box_a / rep))
    be = fscset.band_edge_curve(h1, h2, fm, apix, kc) if hel else None
    val = summ.get("validation") or {}
    rnd = lambda v: None if not np.isfinite(v) else round(float(v), 4)          # noqa: E731
    row = dict(case=a.case, condition=a.condition, start=a.start, seed=a.seed, cut_a=a.cut, box=b, apix_a=round(apix, 4),
               edge_shell=k_edge, shells=ks, shells_a=[round(box_a / k, 2) for k in ks],
               corrected=[rnd(cur["corrected"][k]) for k in ks],
               unmasked=[rnd(cur["unmasked"][k]) for k in ks] if "unmasked" in cur else None,
               past_cut_alone=[None if k < k_edge + 1 else rnd(hp[k]) for k in ks],
               reported_a=rep, reported_interp_a=round(float(resolution_interpolated(
                   torch.as_tensor(np.nan_to_num(cur["corrected"])), box_a)), 3),
               crossing_shells_past_cut=round(box_a / rep - box_a / a.cut, 1),
               band_edge_a=be["crossing_a"] if be else None, band_edge_shell=be["crossing_shell"] if be else None,
               shared_a=_find(summ, "finest_align_a"), validation=val.get("status"),
               validation_summary=val.get("summary"), seconds=summ.get("seconds"),
               particles=summ.get("particles_used"), rise_a=hel.get("rise_a"), twist_deg=hel.get("twist_deg"))
    with open(a.out, "w") as f:
        json.dump(dict(script="scripts/helical_null_control.py tail", arguments=public_arguments(a), runs=[row]), f)
    print(f"{a.case} {a.condition} {a.start} s{a.seed}: reported {rep} A ({row['crossing_shells_past_cut']:+} shells), "
          f"band-edge {row['band_edge_a']} | corrected +1.. {row['corrected'][:8]} | alone {row['past_cut_alone'][1:8]}")


def tailtable(a):
    """tail parts -> mean (sd) per shell over the seeds of each case / condition / start."""
    rows = [r for p in a.parts for r in json.load(open(p))["runs"]]
    groups = {}
    for r in rows:
        groups.setdefault((r["case"], r["condition"], r["start"]), []).append(r)
    out = {}
    for key, rs in sorted(groups.items()):
        def ms(name):
            v = np.array([[np.nan if x is None else x for x in r[name]] for r in rs], float)
            return [None if not np.isfinite(x) else round(float(x), 3) for x in np.nanmean(v, 0)], \
                [None if not np.isfinite(x) else round(float(x), 3) for x in np.nanstd(v, 0)]
        c, cs = ms("corrected")
        h, hs = ms("past_cut_alone")
        out[" | ".join(key)] = dict(n=len(rs), shells_a=rs[0]["shells_a"], corrected_mean=c, corrected_sd=cs,
                                    alone_mean=h, alone_sd=hs, reported_a=[r["reported_a"] for r in rs],
                                    crossing_shells_past_cut=[r["crossing_shells_past_cut"] for r in rs],
                                    band_edge_a=[r["band_edge_a"] for r in rs], shared_a=[r["shared_a"] for r in rs],
                                    validation=[r["validation"] for r in rs], seconds=[r["seconds"] for r in rs])
        print(key, len(rs), "rep", out[" | ".join(key)]["reported_a"], "| corr", c[:7], "| alone", h[1:7])
    with open(a.out, "w") as f:
        json.dump(dict(script="scripts/helical_null_control.py tailtable", groups=out, parts=[
            json.load(open(p)) for p in a.parts]), f, indent=1)


def nullband(a):
    """The corrected FSC of independent noise pairs, each map put through the reported screw symmetrisation
    (symmetrize_reported) and the helical FSC mask of the synthetic runs: its per-shell mean, sd and 99th percentile
    (what two helical half maps that share nothing read, shell by shell)."""
    import torch
    from celeris import fscset
    from celeris import gpu
    from celeris import helical as hx
    import helical_fsc_truth as T
    b, apix = a.box, a.apix
    dev = gpu.default()
    _, fm = hx.helical_masks(b, apix, 45.0, 0.0, 0.3, dev)
    g = torch.Generator().manual_seed(a.seed)
    cs = []
    for i in range(a.pairs):
        n1, n2 = (hx.symmetrize_reported(torch.randn((b, b, b), generator=g).to(dev), apix, T.RISE, T.TWIST, "C1", 0.3)
                  for _ in range(2))
        cs.append(fscset.fsc_set(n1, n2, fm, apix, diameter_a=90.0, device=dev, helical=True)["corrected"])
    c = np.array(cs)
    rec = dict(script="scripts/helical_null_control.py nullband", arguments=public_arguments(a), box=b, apix_a=apix,
               pairs=a.pairs, mean=np.round(np.nanmean(c, 0), 4).tolist(), sd=np.round(np.nanstd(c, 0), 4).tolist(),
               p99=np.round(np.nanpercentile(c, 99, 0), 4).tolist())
    with open(a.out, "w") as f:
        json.dump(rec, f)
    print("shell A mean sd p99: " + "; ".join(f"{b * apix / k:.2f} {rec['mean'][k]:.3f} {rec['sd'][k]:.3f} "
                                              f"{rec['p99'][k]:.3f}" for k in range(10, b // 2, 2)))


def _band_of(row, box_a, cut_a, skip=0):
    f = [np.nan if x is None else x for x in row["curves"]["corrected"]]
    return band_stats(f, box_a, cut_a, skip=skip)


def shared_limit_a(row, box_a: float, b: int | None) -> float | None:
    """The band the job's half-set record declares shared by the halves (validation.py: the start map's alignment
    limit, rc.half_start_record, and the joined iterations' finest_align_a; the finer one), for a synthetic run."""
    from celeris import validation as vl
    if row.get("start") not in ("map", "cylinder", "cylinder_nolock"):
        return None
    res0 = START_MAP_A if row["start"] == "map" else 20.0
    lim = [vl.align_limit_a(box_a, res0, b)]
    fin = (row.get("lock_record") or {}).get("finest_align_a")
    if fin:
        lim.append(float(fin))
    return round(min(lim), 2)


def collect(a):
    """Parts -> one record with a table per condition over the seeds: the reported resolution; the corrected curve past
    the data's band edge (--cut / the randomisation) and past it + SKIP shells; for the synthetic runs also past the
    band the half-set record declares shared (shared_limit_a) and how many shells past that limit the FSC crossing
    lies: mean of the seeds' means, largest shell, shells above 0.143 (summed over the seeds)."""
    parts = [json.load(open(p)) for p in a.parts]
    table = {}
    for p in parts:
        d = p.get("data") or {}
        for r in p.get("runs", []):
            if "curves" not in r:                   # (edge rows: their own numbers, kept as they are)
                continue
            box_a = r.get("box_a") or d["box"] * d["apix_a"]
            cut = d.get("band_cut_a") or r.get("cut_a") or a.cut
            key = " | ".join(str(x) for x in (r.get("case", "synthetic"), r.get("signal", r.get("condition")),
                                              r.get("start", "")))
            t = table.setdefault(key, dict(cut_a=cut, reported_a=[], edge=[], edge2=[], limit=[], past=[],
                                           crossing_shells_past_limit=[]))
            t["reported_a"].append(r.get("reported_a"))
            t["edge"].append(_band_of(r, box_a, cut))
            t["edge2"].append(_band_of(r, box_a, cut, SKIP))
            lim = shared_limit_a(r, box_a, d.get("box")) if d else None
            if lim:
                t["limit"].append(lim)
                t["past"].append(_band_of(r, box_a, lim))
                if r.get("reported_a"):
                    t["crossing_shells_past_limit"].append(round(box_a / r["reported_a"] - box_a / lim, 1))

    def agg(lst):
        lst = [x for x in lst if x.get("shells")]
        if not lst:
            return None
        return dict(shells=lst[0]["shells"], mean=round(float(np.mean([x["mean"] for x in lst])), 4),
                    max=round(max(x["max"] for x in lst), 4), above_0143=int(sum(x["above_0143"] for x in lst)),
                    runs=len(lst))
    summary = {k: dict(cut_a=v["cut_a"], reported_a=v["reported_a"], beyond_cut=agg(v["edge"]),
                       beyond_cut_plus2=agg(v["edge2"]),
                       **(dict(shared_limit_a=v["limit"], beyond_shared_limit=agg(v["past"]),
                               crossing_shells_past_limit=v["crossing_shells_past_limit"]) if v["limit"] else {}))
               for k, v in table.items()}
    rec = dict(experiment="C2 helical half-map independence (null controls)", date="2026-11-17",
               script="scripts/helical_null_control.py", summary=summary, parts=parts)
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=1)
    for k, v in summary.items():
        print(k, json.dumps({x: y for x, y in v.items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("synthetic")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--signals", nargs="+", default=["band", "noise"], choices=["band", "noise"])
    p.add_argument("--starts", nargs="+", default=["map", "cylinder", "cylinder_nolock"],
                   choices=["map", "cylinder", "cylinder_nolock"])
    p.add_argument("--cut", type=float, default=8.0)
    p.add_argument("--box", type=int, default=128)
    p.add_argument("--apix", type=float, default=1.2)
    p.add_argument("--filaments", type=int, default=200)
    p.add_argument("--per", type=int, default=30)
    p.add_argument("--noise", type=float, default=6.0)
    p.add_argument("--gpus", default="0")
    p.add_argument("--jobs-per-gpu", type=int, default=1)
    p.add_argument("--fixed-check", action="store_true", help="also the halves at the final poses, C1 and screw-averaged")
    p.add_argument("--out", required=True)
    p = sub.add_parser("randomise")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--beyond", type=float, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--mode", default="phase", choices=["phase", "remove"],
                   help="phase: amplitudes kept, phases randomised; remove: the content past --beyond replaced by "
                        "independent white noise with each image's own mean shell power (no signal amplitude or phase)")
    p = sub.add_parser("refine")
    p.add_argument("root")
    p.add_argument("--particles", type=int, required=True)
    p.add_argument("--poses", type=int, default=0)
    p.add_argument("--reference", type=int, default=0)
    p.add_argument("--like", type=int, default=0)
    p.add_argument("--set", nargs="*")
    p.add_argument("--label", default="null")
    p.add_argument("--type", default="Refine3D")
    p.add_argument("--hold", type=int, default=0, help="take a GPU ledger slot, on the GPU --gpus names, at most this many such processes per GPU")
    p.add_argument("--gpus", default="auto")
    p = sub.add_parser("job")
    p.add_argument("job_dir")
    p.add_argument("--cut", type=float, required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--condition", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("fixed")
    p.add_argument("job_dir")
    p.add_argument("--like", required=True)
    p.add_argument("--refined", default="")
    p.add_argument("--n-rand", type=int, default=2)
    p.add_argument("--cut", type=float, required=True)
    p.add_argument("--case", default="")
    p.add_argument("--condition", default="")
    p.add_argument("--out", required=True)
    p = sub.add_parser("edge")
    p.add_argument("job_dir")
    p.add_argument("--cut", type=float, default=0.0)
    p.add_argument("--case", default="")
    p.add_argument("--condition", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("tail")
    p.add_argument("job_dir")
    p.add_argument("--cut", type=float, required=True)
    p.add_argument("--n", type=int, default=12, help="shells past the cut reported")
    p.add_argument("--case", default="")
    p.add_argument("--condition", default="")
    p.add_argument("--start", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("tailtable")
    p.add_argument("parts", nargs="+")
    p.add_argument("--out", required=True)
    p = sub.add_parser("nullband")
    p.add_argument("--box", type=int, default=128)
    p.add_argument("--apix", type=float, default=1.2)
    p.add_argument("--pairs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("collect")
    p.add_argument("parts", nargs="+")
    p.add_argument("--cut", type=float, default=8.0)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    fn = dict(synthetic=synthetic, randomise=randomise, refine=refine, job=job, fixed=fixed, edge=edge, tail=tailjob, tailtable=tailtable,
              nullband=nullband, collect=collect)[a.cmd]
    if a.cmd in GPU_COMMANDS:       # every command that works on the GPU itself holds a ledger slot for it (refine: the
        from eval_gpu import held_gpu                           # inline job takes its own)
        syn = a.cmd == "synthetic"     # (synthetic: the GPUs --gpus names are held, and Session.load gets the same)
        with held_gpu(f"helical null control {a.cmd}", limit=getattr(a, "jobs_per_gpu", 1) if syn else None,
                      gpus=a.gpus if syn else None) as dev:
            if syn and gpu_named(a.gpus) is None:      # auto / all: the GPU granted
                import torch
                a.gpus = str(torch.device(dev).index or 0)
            fn(a)
    else:
        fn(a)


GPU_COMMANDS = ("synthetic", "fixed", "edge", "nullband")


def gpu_named(spec):
    from celeris import gpu
    return gpu.named(spec)


if __name__ == "__main__":
    main()

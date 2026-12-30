# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Measure the fixed-pattern check and the gain estimated from the movies (celeris/gainest.py) on real movies.

    gain_eval.py check  "MOVIES_GLOB" [--gain G] [--bin B] [-n N] [--flip] [--estimate OUT.npy]
        the check's statistic (raw / with the gain) at every doubling of the movies read (an even sample over the
        session); --estimate: also the gain estimated from the same movies, compared with --gain (correlation of the
        two gains' deviations from their smooth background, defect agreement, rms difference at the micrographs' pixel)
    gain_eval.py arms   ROOT "MOVIES_GLOB" --gain G --apix A --dose D [--bin B] [--kv 300 --cs 2.7] [--flip]
                        --diameter D --particle P --ref MAP --sym S
        one project, three MotionCtf jobs on the same movies (the gain file / gain estimate / no gain), one Pick on the
        first, its picks extracted from each (same particle uids), a Refine3D of the first from --ref; then a
        Reconstruct of each extraction at those poses in the same mask, and a Refine3D of each from --ref: resolutions,
        motion (rms difference of the frame shifts from the gain-file arm, total drift) and CTF (defocus difference,
        fit resolution) per arm
    gain_eval.py bench2 CASE.json --root ROOT --out OUT.json [--redo "deposited gain"]
        part 2 (see cmd_bench2); --redo: that arm's MotionCtf / Pick / Extract / Refine3D made again (labels + "_v2"),
        every other arm's jobs reused, the scores and the held-out pattern computed again
    gain_eval.py vsrelion CASE.json --root ROOT [--out OUT.json] [--wait-hours 48] [--prep-only]
        Celeris's gain estimate vs relion_estimate_gain (records/benchmarks/gain-vs-relion.md): part 2's selection,
        movie STAR files for RELION (ROOT/relion/set.star, all.star; lists.json when written), the RELION gains awaited
        (ROOT/relion/<list>.done.json from a CPU job), arms deposited / none / celeris / relion / celeris_all /
        relion_all (see cmd_vsrelion); writes ROOT/vsrelion.json (+ OUT) and ROOT/vsrelion.npz
    gain_eval.py record-vsrelion OUT.json RESULT.json ... [--npz OUT.npz] [--code C]
        the repository record of vsrelion results (paths dropped, verdicts recomputed)
    gain_eval.py bench  CASE.json --root ROOT --out OUT.json
        the three-arm benchmark (records/benchmarks/gain-estimate.md): BestMicrographs (ranking only) on a
        finished refinement of the case's source project picks the n_best micrographs; their movies go into a new
        project (ROOT) and through MotionCtf with the deposited gain / no gain / the gain estimate (every other
        MotionCtf setting copied from the source's MotionCtf job); the refinement's good particles on them, at their
        aligned centres, become the same picks in every arm; Extract (micrograph limits off: the same particles),
        Refine3D from the case's reference map, Reconstruct of every arm at the poses of the first arm's Refine3D,
        map-model scores (e2e_bench.score); the estimated vs the deposited gain; the fixed pattern of held-out movies of
        the same session (not in the set, so independent of the estimate) as read / x deposited gain / x estimate:
        rms (gainest.pattern_stats) and the cross-power spectrum of the two halves' deviations. CASE.json (private):
        case, entry, source_root, source_refine (job id or "auto": the last finished Refine3D), source_mc (MotionCtf
        job whose settings and gain are used, or "auto": the one behind the refinement), n_best, held_out,
        reference_map ("source": the source refinement's map, which has the arms' hand), sym, model, bands, diameter_a,
        extract {raw_box, box_px, ...} (default: the box of the extraction behind the source refinement), refine {...}: other
        Refine3D settings (the same in every arm). Writes ROOT/gain_bench.json (+ OUT) and ROOT/gain_bench.npz (spectra, crops).
    gain_eval.py record OUT.json CASE_RESULT.json ... [--npz OUT.npz]
        the repository record of finished bench results (paths dropped: scripts/public_record)
    gain_eval.py orient CASE.json --root ROOT [-n 6] --out OUT.json [--windows 0.5,0.25] [--other-gain G --other-case C]
        part 3 (the gain's orientation): n movies of a bench2 set (ROOT/movies, evenly spaced, the first included - the
        one MotionCtf oriented the gain on), each read as MotionCtf reads it (EER grouping, frame window, flip_y), the
        session's gain oriented on each movie alone by the earlier flatness test of MotionCtf
        (flatness_pick) and by preprocess.orientation_scores + orient_gain's rule; with the orientation MotionCtf
        recorded (the deposited arm) and the gain check's (32 movies, gain_usable); --windows: the rule again on the first
        share of each movie's frames (a dose sweep); --other-gain: the rule with another session's gain (a structured,
        unrelated control that must come out "unmatched")
    gain_eval.py orient-se CASE.json --root ROOT [-n 6] --out OUT.json [--groups 8] [--windows 0.5,0.25]
                         [--other-gain G --other-case C]
        part 3 (the rule's standard error): on the movies orient reads, the drop's and the lead's standard error per
        pixel (the rule's), from tile means (16 - 512 px) and by a jackknife over the judged frames (orient_se)
    gain_eval.py injob CASE.json --root ROOT --work DIR [-n 40]
        part 3: a MotionCtf with the session's gain (every other setting from the source's MotionCtf job, no CTF, no
        figures, ctf none) on n movies of a bench2 set (evenly spaced) in a project of its own (DIR): the orientation it records and
        its fixed-pattern check (summary fixed_pattern: match, left / own pattern), written to DIR/injob.json
    gain_eval.py record3 OUT.json ORIENT.json ... [--code C] [--update]
        the repository record of orient / orient-se results (paths dropped); --update: these cases' results replace
        the record's, everything else is kept
    gain_eval.py replicate CASE.json --root ROOT [-k 4] [--frac 0.9] --out OUT.json
        part 3 (an arm's resolution vs refinement noise): in a finished bench2 project, k random subsets of the set's
        micrographs (frac of them, seed = subset number; the same micrographs in every arm) - each arm's particles on
        them (a Select of its extraction) refined again with the arm's own Refine3D settings; plus the first arm's
        Refine3D repeated on all its particles (is a refinement repeatable?); FSC 0.143 (shell rule, interpolated)
        and the bench2 primary band mean per run
    gain_eval.py regain "MOVIES_GLOB" --gain G [--bin B] [--flip] [--mix 1.0] [--at 0.5]
        a simulated re-gain: the movies' frame sums times the gain (corrected) and divided by gain A (the gain itself)
        before the movie at --at x n and by gain B after it (B = A turned by 180 degrees, mixed with A by --mix) - a
        detector whose fixed pattern changes mid-session; reports the change points found and the boundary
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch

from celeris import gainest as ge
from celeris import gpu
from celeris import preprocess as pp


def movies(pattern: str) -> list[str]:
    return sorted(p for p in glob.glob(pattern) if not re.search(r"gain|countref|defect", os.path.basename(p), re.I))


def read(path, flip):
    fr = pp.read_movie(path)
    return np.ascontiguousarray(fr[:, ::-1]) if flip else fr


def gain_on(path, fr, dev):
    """(the gain oriented on these frames as a tensor, its orientation); (None, its name) when MotionCtf's rule does not
    apply the gain's correction (preprocess.gain_unmatched: "unmatched", or a defects-only name - MotionCtf then
    replaces the gain's defect pixels, and its fixed-pattern check counts that as no gain): read without it here."""
    g, name = pp.orient_gain(pp.read_gain(path), fr, log=lambda *a: None, return_name=True)
    if g is None or pp.gain_unmatched(name):
        return None, name
    return torch.as_tensor(np.nan_to_num(g, nan=0.0), device=dev), name


def estimate_on(path, fr, dev):
    """An estimated gain (gainest writes it in the frames' orientation, MotionCtf reads it "estimated" = as is)."""
    g = pp.oriented_gain(pp.read_gain(path), "as is", fr.shape[-2:])
    return torch.as_tensor(np.nan_to_num(g, nan=0.0), device=dev), "as is (estimated)"


def cmd_check(a):
    paths = movies(a.movies)
    order = ge.acquisition_order(paths, list(range(len(paths))))
    pick = ge.sample_even(order, a.n)
    dev = gpu.default()
    g = name = chk = grp = None
    t0 = time.time()
    print(f"{len(paths)} movies, {len(pick)} read", flush=True)
    for k, i in enumerate(pick):
        fr = read(paths[i], a.flip)
        if a.gain and name is None:
            g, name = gain_on(a.gain, fr, dev)
            print(f"gain orientation: {name}" + (" (no gain applied)" if g is None else ""), flush=True)
        hot, _, tot = pp.frame_defects(fr, None if g is None else g.cpu().numpy(), dev, want_sum=True)
        if chk is None:
            chk = ge.PatternCheck(tot.shape, ge.check_bin(a.bin), dev, g is not None)
            grp = ge.GroupSums(tot.shape, len(pick)) if a.estimate else None
        chk.add(tot, hot, g, i)
        if grp is not None:
            hot0, _ = pp.frame_defects(fr, None, dev)
            grp.add(tot, hot0, i, k)
        n = chk.movies
        if n >= 4 and (n & (n - 1) == 0 or n == len(pick)):
            r = ge.evaluate(chk, None, a.gain)
            raw, cor = r["raw"], r["corrected"] or {}
            print(f"n {n:4d}  as read {raw['rms_pct']:.2f} % (r {raw['r']:.3f}, z {raw['z']:.0f})"
                  + (f"  with the gain {cor['rms_pct']:.2f} % (r {cor['r']:.3f}, z {cor['z']:.0f})" if cor else "")
                  + f"  -> {r['verdict']}  ({time.time() - t0:.0f} s)", flush=True)
    if grp is None:
        return
    t1 = time.time()
    est, info = ge.segment_gain([c for c, n in zip(grp.chunks, grp.n) if n], ge.recurring(grp.flags, len(grp.ids)),
                                dev=dev)
    print(f"estimate ({time.time() - t1:.1f} s): {json.dumps(info)}", flush=True)
    np.save(a.estimate, est)
    if g is not None:
        real = g.cpu().numpy()
        for win in (ge.SMOOTH_PX, ge.GAIN_SMOOTH_PX):
            ra, rb = torch.as_tensor(real, dtype=torch.float64), torch.as_tensor(est, dtype=torch.float64)
            good = (ra > 0) & (rb > 0)
            da = ge.rel_dev(torch.where(good, 1 / torch.where(good, ra, 1.0), 0.0), good, win)
            db = ge.rel_dev(torch.where(good, 1 / torch.where(good, rb, 1.0), 0.0), good, win)
            st = ge.pair_stats(da, db, good & ge.interior(good.shape))
            print(f"estimate vs the gain file (background box {win} px): r {st['r']:.4f}, rms "
                  f"{100 * math.sqrt(st['var_a']):.2f} % (file) / {100 * math.sqrt(st['var_b']):.2f} % (estimate)")
        dr = pp.gain_defects(torch.as_tensor(real)).numpy()
        de = est <= 0
        print(f"defect pixels: gain file {int(dr.sum()):,}, estimate {int(de.sum()):,}, both {int((dr & de).sum()):,}")
        print(f"rms difference of the two gains at bin {ge.check_bin(a.bin)}: "
              f"{ge.gain_diff_pct(est, real, ge.check_bin(a.bin)):.2f} %")


def cmd_regain(a):
    paths = movies(a.movies)
    order = ge.acquisition_order(paths, list(range(len(paths))))
    dev = gpu.default()
    n = len(order)
    at = int(round(a.at * n))
    G = None
    gA = gB = None
    for k, i in enumerate(order):
        fr = read(paths[i], a.flip)
        if gA is None:
            g, name = gain_on(a.gain, fr, dev)
            if g is None:
                raise SystemExit(f"MotionCtf does not apply this gain's pixel correction to these movies ({name}): "
                                 f"a re-gain needs a gain that matches them - give their own gain file")
            gA = g
            rot = torch.flip(g, (0, 1))
            gB = a.mix * rot + (1 - a.mix) * g
        hot, _, tot = pp.frame_defects(fr, None, dev, want_sum=True)
        corr = tot * gA                                  # gain-corrected sums, then a detector of pattern A or B
        other = gA if k < at else gB
        tot = torch.where(other > 0, corr / torch.where(other > 0, other, 1.0), 0.0)
        if G is None:
            G = ge.GroupSums(tot.shape, n)
        G.add(tot, hot | (other <= 0), i, k)
    used = [k for k in range(G.K) if G.n[k]]
    mb = G.mb
    sums = [ge.block_sum(torch.as_tensor(G.chunks[k], dtype=torch.float64, device=dev), mb) for k in used]
    good = ~ge.block_any(torch.as_tensor(ge.recurring(G.flags, len(G.ids)), device=dev), mb)
    for s in sums:
        good &= s > 0
    devs = [ge.rel_dev(s, good, ge._map_win(mb)) for s in sums]
    keep = good & ge.interior(good.shape, max(2, ge.BORDER_PX // mb), dev)
    cps = ge.change_points(devs, keep)
    print(f"{n} movies, change after movie index {at - 1} (pattern B = {a.mix:g} x A turned 180 deg + "
          f"{1 - a.mix:g} x A), {G.K} chunks of ~{n // G.K}")
    print(f"chunks' correlations:\n{np.round(np.asarray(ge._chunk_corr(devs, keep)), 2)}")
    members = [[j for j in range(len(G.ids)) if G.chunk_idx[j] == k] for k in used]
    for c in cps:
        b = c["after_chunk"]
        left = [j for k in range(b) for j in members[k]]
        right = [j for k in range(b + 2, len(used)) for j in members[k]]
        first = ge._refine_boundary(G.maps, left, right, sorted(j for k in (b, b + 1) for j in members[k]))
        print(f"change point after chunk {b} (ratio {c['ratio']}, z {c['z']}): first movie of the new pattern at "
              f"index {first} (true {at})")
    if not cps:
        print("no change point found")


def _labelled(prj, type_, label):
    """The project's finished job of this type and label, or None (a second run of this script reuses it)."""
    df = prj.jobs(type=type_)
    if len(df):
        df = df[(df["label"] == label) & (df["status"] == "finished")]
    return prj.job(int(df["id"].iloc[-1])) if len(df) else None


def cmd_arms(a):
    import celeris as cel
    prj = cel.open(a.root, create=True)
    imp = _labelled(prj, "Import", "movies") or prj.import_movies(movies=a.movies, label="movies", log=False)
    base = dict(apix=a.apix, dose_total=a.dose, bin=a.bin, kv=a.kv, cs_mm=a.cs, flip_y=a.flip, figures="none")
    arms = {"gain file": a.gain, "gain estimate": "estimate", "no gain": ""}
    key = {k: k.replace(" ", "_") for k in arms}
    mc, ex = {}, {}
    for k, g in arms.items():
        t0 = time.time()
        mc[k] = _labelled(prj, "MotionCtf", key[k]) or prj.motion_ctf(movies=imp, gain=g, label=key[k], log=False, **base)
        print(f"{k}: {mc[k].name} ({time.time() - t0:.0f} s) {json.dumps(mc[k].summary.get('fixed_pattern'))}", flush=True)
    pk = _labelled(prj, "Pick", "picks") or prj.pick(micrographs=mc["gain file"], diameter_a=a.diameter, label="picks",
                                                    log=False)
    for k in arms:
        ex[k] = _labelled(prj, "Extract", "from_" + key[k])
        if ex[k] is None:
            h = prj.extract(picks=pk, particle_a=a.particle, label="from_" + key[k], wait=False, log=False)
            prj.store.update_params(prj.store.job(h.id), micrographs=mc[k].id)   # the same picks, this arm's micrographs
            ex[k] = h.wait(log=False)
    ref = _labelled(prj, "Refine3D", "ref_gain_file") or prj.refine3d(particles=ex["gain file"], reference_map=a.ref,
                                                                       sym=a.sym, label="ref_gain_file", log=False)
    mask = ref.file("mask.mrc")
    r0 = float(ref.summary["resolution_a"])
    band = (r0, 1.25 * r0)
    out = {}
    for k in arms:
        rc = _labelled(prj, "Reconstruct", "at_ref_" + key[k]) or prj.reconstruct(
            particles=ex[k], poses=ref, sym=a.sym, mask=mask, label="at_ref_" + key[k], log=False)
        rf = None
        if a.refine:
            rf = _labelled(prj, "Refine3D", "own_" + key[k]) or prj.refine3d(
                particles=ex[k], reference_map=a.ref, sym=a.sym, label="own_" + key[k], log=False)
        out[k] = dict(reconstruct=_res(rc, band), refine3d=_res(rf, band) if rf is not None else None, band_a=band,
                      motion=_motion(prj, mc["gain file"], mc[k]), ctf=_ctf(prj, mc["gain file"], mc[k]),
                      fixed_pattern=mc[k].summary.get("fixed_pattern"), estimate=mc[k].summary.get("gain_estimated"),
                      seconds=mc[k].summary.get("seconds"))
        print(k, json.dumps(out[k], default=str), flush=True)
    with open(os.path.join(a.root, "gain_eval.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)


def _res(r, band_a=None) -> dict:
    """A map job's resolution (corrected masked FSC 0.143, shell rule and interpolated) and its mean corrected FSC in
    band_a (lo, hi A: the same band for every arm, from the gain-file arm's refinement)."""
    s = r.summary
    res = s.get("resolution_a")
    lo, hi = band_a or (res, 1.25 * res)
    try:
        c = r.fsc().curves
        band = c[(c["resolution_a"] <= hi) & (c["resolution_a"] >= lo)]
        col = "corrected"
    except Exception:                                    # noqa: BLE001 - the band mean is an extra
        band, col = None, None
    return dict(job=r.name, resolution_a=res, interpolated_a=s.get("resolution_interp_a"),
                mean_fsc_band=round(float(band[col].mean()), 4) if band is not None and len(band) else None,
                particles=s.get("particles"))


def _stats(prj, mc):
    m = prj.store.micrographs(prj.store.job(mc.id))
    out = {}
    for r in m.to_dict("records"):
        st = os.path.join(prj.store.job(mc.id).data_path, "Stats", r["subdir"] or "", r["stem"] + ".json")
        try:
            with open(st) as fh:
                out[r["movie_id"]] = (json.load(fh), r)
        except OSError:
            pass
    return out


def _motion(prj, ref, mc) -> dict:
    A, B = _stats(prj, ref), _stats(prj, mc)
    d, drift = [], []
    for k in set(A) & set(B):
        sa, sb = np.asarray(A[k][0]["shifts"]), np.asarray(B[k][0]["shifts"])
        if sa.shape == sb.shape:
            d.append(float(np.sqrt(((sa - sb) ** 2).sum(1).mean())))
        drift.append(float(B[k][0].get("motion_path_a") or 0))
    return dict(shift_rms_vs_gain_file_a=round(float(np.mean(d)), 3) if d else None,
                drift_a=round(float(np.mean(drift)), 2) if drift else None)


def _ctf(prj, ref, mc) -> dict:
    A, B = _stats(prj, ref), _stats(prj, mc)
    dd, fr = [], []
    for k in set(A) & set(B):
        ra, rb = A[k][1], B[k][1]
        dd.append(abs(0.5 * (ra["defocus_u"] + ra["defocus_v"]) - 0.5 * (rb["defocus_u"] + rb["defocus_v"])))
        fr.append(rb["ctf_fit_res"])
    return dict(defocus_diff_a=round(float(np.median(dd)), 1) if dd else None,
                fit_res_a=round(float(np.nanmean(fr)), 2) if fr else None)


# ------------------------------------------------------------------------------------- bench: three arms per case
MC_SKIP = ("gain", "gain_movies", "gain_base", "figures", "gpus", "run_pid", "run_host", "requested_by", "run_gpus",
           "run_device", "movies", "settings_version")


def _src_refine(sp, want):
    if str(want) not in ("", "auto"):
        return sp.job(int(want))
    df = sp.jobs(type="Refine3D")
    df = df[df["status"] == "finished"]
    if not len(df):
        raise SystemExit("the source project has no finished Refine3D")
    return sp.job(int(df["id"].iloc[-1]))


def _place_picks(prj, mc, coords: dict, diameter: float, label: str):
    """A Pick job on MotionCtf mc holding the given coordinates (stem -> (n, 2) A), made here, not run (as
    e2e_bench.deposited_picks writes the authors' coordinates)."""
    from celeris.jobs import new_job
    st = prj.store
    j = new_job(st, "Pick", dict(micrographs=mc.id), dict(diameter_a=diameter), label)
    mics = st.micrographs(mc.id)
    n = 0
    for mid, stem, ny, nx, ap in zip(mics["movie_id"], mics["stem"], mics["ny"], mics["nx"], mics["apix"]):
        xy = np.asarray(coords.get(str(stem), np.zeros((0, 2))), np.float32).reshape(-1, 2)
        ok = (xy[:, 0] >= 0) & (xy[:, 1] >= 0) & (xy[:, 0] <= nx * ap) & (xy[:, 1] <= ny * ap)
        xy = xy[ok]
        k = len(xy)
        cols = dict(xy_a=xy, score=np.ones(k), local_std=np.ones(k), local_mean=np.zeros(k), inside=np.ones(k),
                    region=np.ones(k), manual=np.ones(k))
        st.add_picks(j, int(mid), cols, np.ones(k, bool), 0.0)
        n += k
    st.set_status(j, "finished", dict(micrographs=len(mics), picks=n, diameter_a=diameter, source="refined centres"))
    return prj.job(j.id), n


def _inv_dev(g: torch.Tensor, win: int):
    good = (g > 0) & torch.isfinite(g)
    return ge.rel_dev(torch.where(good, 1 / torch.where(good, g, 1.0), 0.0), good, win), good


def compare_gains(est: torch.Tensor, real: torch.Tensor, b: int) -> dict:
    """The estimate vs the deposited gain (both multiplicative, the frames' orientation): correlation and rms of their
    sensitivity deviations (1 / gain over its background box) at the frame pixel and at the micrographs' pixel (block
    means), defect pixels, rms difference at the micrographs' pixel (gainest.gain_diff_pct)."""
    out = {}
    ra, rb = real.to(torch.float64), est.to(torch.float64)
    for win in (ge.SMOOTH_PX, ge.GAIN_SMOOTH_PX):
        da, ga = _inv_dev(ra, win)
        db, gb = _inv_dev(rb, win)
        keep = ga & gb & ge.interior(ga.shape, dev=ga.device)
        st = ge.pair_stats(da, db, keep)
        out[f"frame_px_box{win}"] = dict(r=round(st["r"], 4), rms_deposited_pct=round(100 * math.sqrt(st["var_a"]), 3),
                                         rms_estimate_pct=round(100 * math.sqrt(st["var_b"]), 3))
    if b > 1:
        sa, sb = ge.block_sum(1 / ra.clamp_min(1e-6), b), ge.block_sum(1 / rb.clamp_min(1e-6), b)
        good = ~ge.block_any(~((ra > 0) & (rb > 0)), b)
        da, db = ge.rel_dev(sa, good, ge.SMOOTH_PX), ge.rel_dev(sb, good, ge.SMOOTH_PX)
        st = ge.pair_stats(da, db, good & ge.interior(good.shape, dev=good.device))
        out[f"mic_px_bin{b}"] = dict(r=round(st["r"], 4), rms_deposited_pct=round(100 * math.sqrt(st["var_a"]), 3),
                                     rms_estimate_pct=round(100 * math.sqrt(st["var_b"]), 3))
    dr = pp.gain_defects(ra.cpu()).numpy()
    de = (rb <= 0).cpu().numpy()
    out["defects"] = dict(deposited=int(dr.sum()), estimate=int(de.sum()), both=int((dr & de).sum()))
    out["rms_difference_mic_px_pct"] = round(float(ge.gain_diff_pct(rb.cpu().numpy(), ra.cpu().numpy(), b)), 3)
    return out


def _crop(g: torch.Tensor, n: int = 256) -> np.ndarray:
    """A central n x n crop of a gain's sensitivity deviation (1 / gain over its GAIN_SMOOTH_PX background - 1)."""
    d, _ = _inv_dev(g.to(torch.float64), ge.GAIN_SMOOTH_PX)
    H, W = d.shape
    y, x = H // 2 - n // 2, W // 2 - n // 2
    return d[y:y + n, x:x + n].cpu().numpy().astype(np.float32)


def heldout_pattern(paths, gains: dict, b: int, apix_mic: float, flip: bool, dev, nbins: int = 64) -> dict:
    """The fixed pattern of movies NOT used by the estimate, as read and times each gain: two interleaved halves of
    the raw frame sums (recurring hot pixels left out), block-summed to the micrographs' pixel; per variant
    gainest.pattern_stats (rms of the halves' reproducible deviation) and the cross-power spectrum of the halves'
    deviations (noise-free: the halves' noise is independent) - radial mean over |k| (1/A) and the power on the
    kx = 0 / ky = 0 axes (row / column patterns) relative to the next three lines either side."""
    A = B = hot = None
    for k, p in enumerate(paths):
        fr = read(p, flip)
        h, _, tot = pp.frame_defects(fr, None, dev, want_sum=True)
        if A is None:
            A = torch.zeros(tot.shape, dtype=torch.float64, device=dev)
            B = torch.zeros_like(A)
            hot = torch.zeros(tot.shape, dtype=torch.int32, device=dev)
        (A if k % 2 == 0 else B).add_(tot.to(torch.float64))
        hot += h.to(torch.int32)
        del fr, tot, h
    rec = hot >= max(1, int(math.ceil(0.2 * len(paths))))
    out, spec = {}, {}
    for name, g in gains.items():
        G = torch.ones_like(A) if g is None else g.to(torch.float64)
        if G.shape != A.shape:
            raise ValueError(f"{name}: gain {tuple(G.shape)} vs frames {tuple(A.shape)}")
        good = ~ge.block_any(rec | ~(G > 0), b)
        Ab, Bb = ge.block_sum(A * G, b), ge.block_sum(B * G, b)
        st = ge.pattern_stats(Ab, Bb, good)
        keep = good & ge.interior(good.shape, dev=good.device)
        dA = torch.where(keep, ge.rel_dev(Ab, good), 0.0)
        dB = torch.where(keep, ge.rel_dev(Bb, good), 0.0)
        for d in (dA, dB):
            s = float(d[keep].std())
            d.clamp_(-ge.CLIP_SD * s, ge.CLIP_SD * s)
        X = (torch.fft.rfft2(dA) * torch.fft.rfft2(dB).conj()).real / float(keep.sum())
        ny, nx = dA.shape
        ky = torch.fft.fftfreq(ny, d=apix_mic, device=dev)[:, None]
        kx = torch.fft.rfftfreq(nx, d=apix_mic, device=dev)[None, :]
        kr = torch.sqrt(ky ** 2 + kx ** 2)
        edges = torch.linspace(0, 0.5 / apix_mic, nbins + 1, device=dev)
        idx = torch.bucketize(kr.flatten(), edges[1:-1])
        on_axis = ((kx == 0) | (ky == 0)).expand_as(kr).flatten()
        w = (~on_axis).to(torch.float64)
        rad = torch.bincount(idx, weights=X.flatten() * w, minlength=nbins) / \
            torch.bincount(idx, weights=w, minlength=nbins).clamp_min(1)
        col = float(X[1:, 0].mean())                                  # kx = 0: patterns constant along x (rows)
        row = float(X[0, 1:].mean())                                  # ky = 0: patterns constant along y (columns)
        near_c = float(X[1:, 1:4].mean())
        near_r = float(torch.cat([X[1:4, 1:], X[-3:, 1:]]).mean())
        out[name] = dict(st, row_lines_vs_near=round(col / near_c, 2) if near_c > 0 else None,
                         column_lines_vs_near=round(row / near_r, 2) if near_r > 0 else None,
                         total_power=round(float(X[1:, 1:].sum()), 6))
        spec[name] = rad.cpu().numpy()
        del Ab, Bb, dA, dB, X, kr, idx
    spec["k_inv_a"] = (0.5 * (edges[1:] + edges[:-1])).cpu().numpy()
    return dict(movies=len(paths), bin=b, apix_a=round(apix_mic, 4), variants=out), spec


def cmd_bench(a):
    import celeris as cel
    from celeris import bestmics as bm
    from celeris.pipeline import _aligned_centres
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from e2e_bench import score as e2e_score
    c = json.load(open(a.config))
    t_all = time.time()
    root = os.path.abspath(a.root)
    os.makedirs(root, exist_ok=True)
    dev = gpu.default()
    res = dict(case=c["case"], entry=c.get("entry"), n_best=c["n_best"], started=time.strftime("%Y-%m-%d %H:%M"))

    def save():
        res["elapsed_s"] = round(time.time() - t_all, 1)
        for p in (os.path.join(root, "gain_bench.json"), a.out):
            if p:
                with open(p + ".tmp", "w") as fh:
                    json.dump(res, fh, indent=1, default=str)
                os.replace(p + ".tmp", p)

    # 1. the source: BestMicrographs (ranking only) on its refinement; the set's movies and good particles
    sp = cel.open(c["source_root"])
    rf = _src_refine(sp, c.get("source_refine", "auto"))
    smc = sp.job(bm.behind(sp.store, sp.store.job(rf.id))["mc"].id if str(c.get("source_mc", "auto")) == "auto"
                 else int(c["source_mc"]))
    ref_map = rf.file("map.mrc") if c.get("reference_map", "source") == "source" else c["reference_map"]
    lab = f"gainbench_n{c['n_best']}"
    bj = _labelled(sp, "BestMicrographs", lab) or sp.run("BestMicrographs", inputs=dict(particles=rf.id),
                                                       settings=dict(n_best=int(c["n_best"]), measure=False),
                                                       inline=True, log=False, label=lab)
    st = sp.store
    bjob = st.job(bj.id)
    ids = np.asarray(bm._set_data(bjob)["movie_ids"], np.int64)
    keep, _ = bm._set_uids(st, bjob, ids)
    from celeris.project import movie_stem
    mv = st.movies().set_index("id")          # (by file name: an Import of the source's own micrographs, as the
    stem_of = {int(i): movie_stem(str(mv.at[int(i), "path"])) for i in mv.index}    # panel's deposited arm, renames)
    imp = st.ancestor(st.job(smc.id), "Import")
    src_movies = st.movies(imp)
    src_movies = src_movies.assign(stem=[movie_stem(p) for p in src_movies["path"].astype(str)])
    path_of = dict(zip(src_movies["stem"].astype(str), src_movies["path"].astype(str)))
    set_stems = [stem_of[int(m)] for m in ids]
    miss = [s for s in set_stems if s not in path_of]
    if miss:
        raise SystemExit(f"{len(miss)} set micrographs have no movie in {imp.name}: {miss[:3]}")
    uid, centre, _, _, _, movie, _ = _aligned_centres(st, st.job(rf.id))
    sel = np.isin(uid, keep)
    coords = {}
    for m, xy in zip(movie[sel], centre[sel]):
        coords.setdefault(stem_of[int(m)], []).append(xy)
    coords = {k: np.asarray(v) for k, v in coords.items()}
    df, order, _ = bm.table_of(bjob)
    res["selection"] = dict(source_refine_resolution_a=sp.job(rf.id).summary.get("resolution_a"),
                            source_micrographs=int(len(df)), set_micrographs=int(len(ids)),
                            good_particles_set=int(sel.sum()), good_particles_all=int(len(uid)),
                            good_per_micrograph_set=[int(x) for x in df.set_index("movie_id").loc[ids, "good"]])
    print(f"[bench] set: {len(ids)} micrographs, {int(sel.sum()):,} particles of {sp.job(rf.id).name}", flush=True)
    order_all = [s for s in src_movies.sort_values("id")["stem"].astype(str)]
    rest = [s for s in order_all if s not in set(set_stems)]
    held = [rest[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(rest) - 1, min(c["held_out"], len(rest)))})]
    save()

    # 2. the arms' project: the set's movies, MotionCtf x arms with the source's settings
    mdir = os.path.join(root, "movies")
    os.makedirs(mdir, exist_ok=True)
    for s in set_stems:
        src = path_of[s]
        dst = os.path.join(mdir, os.path.basename(src))
        if not os.path.lexists(dst):
            os.symlink(src, dst)
    prj = cel.open(os.path.join(root, "project"), create=True)
    imp2 = _labelled(prj, "Import", "set") or prj.run("Import", settings=dict(movies=mdir), inline=True, log=False,
                                                      label="set")
    mcp = {k: v for k, v in smc.params.items() if k not in MC_KEYS_SKIP(smc.params)}
    gain = smc.params.get("gain") or ""
    arms = ({"deposited gain": gain} if gain else {}) | {"no gain": "", "gain estimate": "estimate"}
    first = next(iter(arms))
    key = {k: k.replace(" ", "_") for k in arms}
    mc = {}
    for k, g in arms.items():
        mc[k] = _labelled(prj, "MotionCtf", key[k]) or prj.run(
            "MotionCtf", inputs=dict(movies=imp2.id), settings=dict(mcp, gain=g, figures="none"), inline=True,
            log=False, label=key[k])
        print(f"[bench] {k}: {mc[k].name} fixed pattern {json.dumps(mc[k].summary.get('fixed_pattern'))}", flush=True)
    res["motion_settings"] = {k: v for k, v in mcp.items() if not isinstance(v, (dict, list))}
    res["arms"] = list(arms)

    # 3. the same particles in every arm: picks at the refined centres, Extract, Refine3D, Reconstruct at fixed poses
    ex, ref3, rec3 = {}, {}, {}
    if c.get("extract"):
        xs = dict(c["extract"])
    else:                                      # the box of the extraction behind the source refinement
        exs = bm.behind(st, st.job(rf.id))["ex"]
        xs = dict(raw_box=int(exs.params["src_box"]), box_px=int(exs.params["box"]))
    xs["micrograph_limits"] = "none"
    res["extract_settings"] = xs
    for k in arms:
        ex[k] = _labelled(prj, "Extract", "ex_" + key[k])
        if ex[k] is None:
            pk = _labelled(prj, "Pick", "coords_" + key[k])
            if pk is None:
                pk, n = _place_picks(prj, mc[k], coords, float(c["diameter_a"]), "coords_" + key[k])
                print(f"[bench] {k}: {n:,} picks", flush=True)
            ex[k] = prj.run("Extract", inputs=dict(picks=pk.id), settings=xs, inline=True, log=False,
                            label="ex_" + key[k])
    for k in arms:
        ref3[k] = _labelled(prj, "Refine3D", "ref_" + key[k]) or prj.run(
            "Refine3D", inputs=dict(particles=ex[k].id), settings=dict(c.get("refine") or {}, reference_map=ref_map, sym=c["sym"]),
            inline=True, log=False, label="ref_" + key[k])
        print(f"[bench] {k}: {ref3[k].name} {ref3[k].summary.get('resolution_a')} A", flush=True)
    mask = ref3[first].file("mask.mrc")
    r0 = float(ref3[first].summary["resolution_a"])
    band = (r0, 1.25 * r0)
    for k in arms:
        rec3[k] = _labelled(prj, "Reconstruct", "at_" + key[first] + "_" + key[k]) or prj.run(
            "Reconstruct", inputs=dict(particles=ex[k].id, poses=ref3[first].id), settings=dict(sym=c["sym"], mask=mask),
            inline=True, log=False, label="at_" + key[first] + "_" + key[k])
    sc = e2e_score(dict(model=c["model"], bands=c.get("bands") or [[8, 5], [5, 4], [4, 3.5], [3.5, 3.0]]),
                   os.path.join(root, "project"), [ref3[k].id for k in arms] + [rec3[k].id for k in arms], [],
                   os.path.join(root, "scores.json"), hold=False)
    by_job = {r["job"]: r for r in sc["rows"]}
    drop = ("name", "dock_log", "job", "type", "apix", "box")
    res["arms_results"] = {}
    for k in arms:
        mic = prj.store.micrographs(mc[k].id)
        fit = mic["ctf_fit_res"].to_numpy(float) if "ctf_fit_res" in mic else np.zeros(0)
        res["arms_results"][k] = dict(
            refine3d=dict(_res(ref3[k], band), **{x: v for x, v in by_job.get(ref3[k].id, {}).items() if x not in drop}),
            reconstruct_at_first_arm_poses=dict(_res(rec3[k], band),
                                                **{x: v for x, v in by_job.get(rec3[k].id, {}).items() if x not in drop}),
            particles_extracted=ex[k].summary.get("particles"),
            ctf=dict(_ctf(prj, mc[first], mc[k]), fit_res_median_a=round(float(np.nanmedian(fit)), 2) if len(fit) else None,
                     micrographs=int(len(mic))),
            motion=_motion(prj, mc[first], mc[k]), fixed_pattern_in_job=mc[k].summary.get("fixed_pattern"),
            gain_estimated=mc[k].summary.get("gain_estimated"), motion_seconds=mc[k].summary.get("seconds"))
    res["band_a"] = band
    save()

    # 4. the gains: the estimate vs the deposited gain; the held-out movies' fixed pattern with each
    b = ge.check_bin(float(mcp.get("bin") or 1))
    apix_mic = float(mcp["apix"]) * b
    flip = bool(mcp.get("flip_y"))
    fr0 = read(path_of[set_stems[0]], flip)
    gains, npz = {"as read": None}, {}
    if gain:
        gains["deposited gain"], res["deposited_orientation"] = gain_on(gain, fr0, dev)
        if gains["deposited gain"] is None:          # (its pixel correction not applied by MotionCtf - matched in no
            # orientation, or its defect map alone: as read, not a gain of its own)
            del gains["deposited gain"]
    ge_sum = mc["gain estimate"].summary.get("gain_estimated") or {}
    segs = [s for g in ge_sum.get("groups", []) for s in g.get("segments", [])]
    seg = max(segs, key=lambda s: s.get("movies") or 0)
    gains["gain estimate"], res["estimate_orientation"] = estimate_on(prj.store.abs(seg["file"]), fr0, dev)
    res["estimate_segments"] = len(segs)
    del fr0
    if gains.get("deposited gain") is not None and gains["gain estimate"] is not None:
        res["gain_agreement"] = compare_gains(gains["gain estimate"], gains["deposited gain"], b)
        npz["crop_deposited"] = _crop(gains["deposited gain"])
    npz["crop_estimate"] = _crop(gains["gain estimate"])
    save()
    t0 = time.time()
    pat, spec = heldout_pattern([path_of[s] for s in held], gains, b, apix_mic, flip, dev)
    res["heldout_pattern"] = dict(pat, seconds=round(time.time() - t0, 1))
    for k, v in spec.items():
        npz["spectrum_" + k.replace(" ", "_")] = v
    np.savez_compressed(os.path.join(root, "gain_bench.npz"), **npz)
    res["finished"] = time.strftime("%Y-%m-%d %H:%M")
    save()
    print(json.dumps(res, indent=1, default=str), flush=True)


# ------------------------------------------------------------------------------------- bench2: part 2 (4 arms, 200)
def gain_usable(paths, gain_path, b: int, flip: bool, dev) -> dict:
    """Does a session's gain file describe these movies' fixed pattern? gainest.gain_terms on two interleaved halves of
    their raw frame sums at the micrographs' pixel, for each of the gain's 16 orientations (preprocess.GAIN_ORIENT, each
    also inverted, at the frames' size); the best match counts: usable when it is >= gainest.MATCH_MIN (part 2's rule).
    (The first version oriented the gain on one movie's frames, preprocess.orient_gain: on a faint pattern - an EER
    detector - that pick can be wrong, and the gain is then judged in an orientation MotionCtf does not use.)"""
    A = B = hot = None
    raw_gain = None
    for k, p in enumerate(paths):
        fr = read(p, flip)
        if raw_gain is None:
            raw_gain = np.nan_to_num(pp.read_gain(gain_path), nan=0.0)
        h, _, tot = pp.frame_defects(fr, None, dev, want_sum=True)
        if A is None:
            A = torch.zeros(tot.shape, dtype=torch.float64, device=dev)
            B = torch.zeros_like(A)
            hot = torch.zeros(tot.shape, dtype=torch.int32, device=dev)
        (A if k % 2 == 0 else B).add_(tot.to(torch.float64))
        hot += h.to(torch.int32)
    rec = hot >= max(1, int(math.ceil(0.2 * len(paths))))
    Ab, Bb = ge.block_sum(A, b), ge.block_sum(B, b)
    raw = ge.pattern_stats(Ab, Bb, ~ge.block_any(rec, b))
    best = None
    for inv in (False, True):
        base = pp._inverted(np.asarray(raw_gain, np.float32)) if inv else raw_gain
        for name, f in pp.GAIN_ORIENT.items():
            g = pp._gain_to_shape(np.asarray(f(base)), tuple(A.shape))
            if g is None:
                continue
            G = torch.as_tensor(np.array(g, dtype=np.float32), device=dev)
            good = ~ge.block_any(rec | ~(G > 0), b)
            terms = ge.gain_terms(Ab, Bb, ge.block_sum(G.to(torch.float64), b), good, raw,
                                  ((len(paths) + 1) // 2, len(paths) // 2))
            m = terms.get("match")
            if best is None or (m is not None and (best[1].get("match") is None or m > best[1]["match"])):
                best = (name + (", inverted" if inv else ""), terms, G, good)
    name, terms, G, good = best
    cor = ge.pattern_stats(ge.block_sum(A * G, b), ge.block_sum(B * G, b), good)
    m = terms.get("match")
    return dict(movies=len(paths), orientation=name, raw=raw, corrected=cor, terms=terms, version=2,
                usable=bool(m is not None and m >= ge.MATCH_MIN)), G


def _links(paths, d):
    os.makedirs(d, exist_ok=True)
    for src in paths:
        dst = os.path.join(d, os.path.basename(src))
        if not os.path.lexists(dst):
            os.symlink(src, dst)
    return d


def _even(seq, n):
    if len(seq) <= n:
        return list(seq)
    return [seq[i] for i in sorted({int(round(x)) for x in np.linspace(0, len(seq) - 1, n)})]


def part2_selection(c: dict, G: dict):
    """Part 2's selection (bench2; gain-vs-relion uses it unchanged): the source refinement and its MotionCtf; held-out
    movies (c["held_out"], evenly spaced in acquisition order over the pool); the set = the n_best best of the rest by
    BestMicrographs' ranking (good >= 1; the job labelled gainbench_n<n_best>, made when missing); rest = the pool less
    the held-out; the set's good particles at their aligned centres (stem -> (n, 2) A)."""
    import re as _re
    from types import SimpleNamespace
    import celeris as cel
    from celeris import bestmics as bm
    from celeris.pipeline import _aligned_centres
    from celeris.project import movie_stem
    sp = cel.open(c["source_root"])
    rf = _src_refine(sp, c.get("source_refine", "auto"))
    st = sp.store
    smc = sp.job(bm.behind(st, st.job(rf.id))["mc"].id if str(c.get("source_mc", "auto")) == "auto"
                 else int(c["source_mc"]))
    ref_map = rf.file("map.mrc") if c.get("reference_map", "source") == "source" else c["reference_map"]
    lab = f"gainbench_n{c['n_best']}"
    bj = _labelled(sp, "BestMicrographs", lab) or sp.run(
        "BestMicrographs", inputs=dict(particles=rf.id), settings=dict(n_best=int(c["n_best"]), measure=False, **G),
        inline=True, log=False, label=lab)
    bjob = st.job(bj.id)
    mv = st.movies().set_index("id")
    stem_of = {int(i): movie_stem(str(mv.at[int(i), "path"])) for i in mv.index}
    imp = st.ancestor(st.job(smc.id), "Import")
    src = st.movies(imp).sort_values("id")
    path_of = {movie_stem(p): p for p in src["path"].astype(str)}
    flt = _re.compile(c["movie_filter"]) if c.get("movie_filter") else None
    pool = [s for s in (movie_stem(p) for p in src["path"].astype(str)) if flt is None or flt.search(s)]
    held = _even(pool, int(c["held_out"]))
    hs = set(held)
    df, order, _ = bm.table_of(bjob)
    mids = df["movie_id"].to_numpy(np.int64)[order]
    good = df["good"].to_numpy()[order]
    ranked = [stem_of[int(m)] for m, g in zip(mids, good) if g >= 1 and stem_of[int(m)] in path_of]
    ranked = [s for s in ranked if s not in hs and (flt is None or flt.search(s))]
    set_stems = ranked[:int(c["n_best"])]
    sset = set(set_stems)
    rest = [s for s in pool if s not in hs]
    # (the set's movie ids in the refinement's micrographs job: through the stems, as the panel's imports rename)
    rid = {stem_of[int(m)]: int(m) for m in df["movie_id"]}
    ids = np.asarray([rid[s] for s in set_stems], np.int64)
    keep, _ = bm._set_uids(st, bjob, ids)
    uid, centre, _, _, _, movie, _ = _aligned_centres(st, st.job(rf.id))
    sel = np.isin(uid, keep)
    coords = {}
    for m, xy in zip(movie[sel], centre[sel]):
        coords.setdefault(stem_of[int(m)], []).append(xy)
    coords = {k: np.asarray(v) for k, v in coords.items()}
    selection = dict(source_refine_resolution_a=sp.job(rf.id).summary.get("resolution_a"), source_movies=len(pool),
                     ranked_micrographs=int(len(df)), set_micrographs=len(set_stems), held_out=len(held),
                     good_particles_set=int(sel.sum()), good_particles_all=int(len(uid)))
    return SimpleNamespace(sp=sp, rf=rf, st=st, smc=smc, ref_map=ref_map, path_of=path_of, pool=pool, held=held,
                           set_stems=set_stems, sset=sset, rest=rest, coords=coords, selection=selection)


def cmd_bench2(a):
    """Part 2 (records/benchmarks/gain-estimate.md, part 2): held-out movies first (30, evenly spaced in
    acquisition order over the source's movies), the set = the n_best best of the rest by BestMicrographs' ranking
    (good >= 1), "many" = up to `many` of the rest (the set included) evenly spaced; arms deposited (when the session's
    gain describes the movies: gain_usable) / none / estimate (MotionCtf gain "estimate": the set's own movies) /
    estimate from many (gainest.estimate on the many movies in a project of their own, its gain file given to MotionCtf
    as a gain). Everything else as bench."""
    import celeris as cel
    from celeris import bestmics as bm
    from celeris.jobs import new_job
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from e2e_bench import score as e2e_score
    from eval_gpu import held_gpu
    c = json.load(open(a.config))
    t_all = time.time()
    root = os.path.abspath(a.root)
    os.makedirs(root, exist_ok=True)
    res = dict(case=c["case"], entry=c.get("entry"), detector=c.get("detector"), n_best=c["n_best"],
               part=2, started=time.strftime("%Y-%m-%d %H:%M"))

    def save():
        res["elapsed_s"] = round(time.time() - t_all, 1)
        for p in (os.path.join(root, "gain_bench.json"), a.out):
            if p:
                with open(p + ".tmp", "w") as fh:
                    json.dump(res, fh, indent=1, default=str)
                os.replace(p + ".tmp", p)

    with held_gpu(f"gain benchmark {c['case']}", timeout=7 * 86400) as dev:
        # inline jobs run on the GPU this process holds, named explicitly: "auto" inside a held block asks the ledger
        # for GPUs again, which a workstation's ledger cannot grant while this process holds one (a deadlock)
        from celeris import gpulock
        G = {}
        if gpulock.ledger() is not None and gpu.is_gpu(dev) and gpu.count() > 1:   # (one visible GPU: "auto" is it)
            num = gpulock.number_of(gpu.uuid(dev.index or 0))
            if num is not None and num >= 0:
                G = dict(gpus=str(num))
        res["inline_gpus"] = G.get("gpus", "auto")
        # 1. the source: ranking, held-out, set, many
        S = part2_selection(c, G)
        sp, rf, st, smc, ref_map = S.sp, S.rf, S.st, S.smc, S.ref_map
        path_of, pool, held, set_stems, sset, rest, coords = (S.path_of, S.pool, S.held, S.set_stems, S.sset, S.rest,
                                                              S.coords)
        many = _even(rest, int(c.get("many", 500)))
        res["selection"] = dict(S.selection, many_movies=len(many), many_includes_set=int(len(sset & set(many))))
        print(f"[bench2] {c['case']}: set {len(set_stems)}, held-out {len(held)}, many {len(many)}, "
              f"{S.selection['good_particles_set']:,} particles of {sp.job(rf.id).name}", flush=True)
        save()

        mcp = {k: v for k, v in smc.params.items() if k not in MC_KEYS_SKIP(smc.params)}
        mcp.update(c.get("motion") or {})
        gain = c.get("gain", smc.params.get("gain") or "")
        b = ge.check_bin(float(mcp.get("bin") or 1))
        apix_mic = float(mcp["apix"]) * b
        flip = bool(mcp.get("flip_y"))
        res["motion_settings"] = {k: v for k, v in mcp.items() if not isinstance(v, (dict, list))}

        # 2. is the session's gain usable (it describes the movies' pattern)? 32 movies of the rest, not the set
        if gain:
            probe = _even([s for s in rest if s not in sset] or rest, 32)
            res["gain_check"], dep_gain = gain_usable([path_of[s] for s in probe], gain, b, flip, dev)
            print(f"[bench2] gain check: {json.dumps(res['gain_check']['terms'])} usable "
                  f"{res['gain_check']['usable']}", flush=True)
            save()

        # 3. the estimate from many movies, in a project of its own (no motion correction: the estimate alone)
        mp = cel.open(os.path.join(root, "many_project"), create=True)
        mimp = _labelled(mp, "Import", "many") or mp.run(
            "Import", settings=dict(movies=_links([path_of[s] for s in many], os.path.join(root, "many_movies"))),
            inline=True, log=False, label="many")
        mrec = ge.read_record(mp.store.job(_labelled(mp, "MotionCtf", "estimate_many").id)) \
            if _labelled(mp, "MotionCtf", "estimate_many") is not None else None
        if mrec is None:
            j = new_job(mp.store, "MotionCtf", dict(movies=mimp.id), dict(mcp, gain="estimate", gain_movies=len(many),
                                                                         figures="none"), "estimate_many")
            t0 = time.time()
            mrec = ge.estimate(mp.store, mp.store.job(j.id), log=print)
            mp.store.set_status(mp.store.job(j.id), "finished", dict(estimate_seconds=round(time.time() - t0, 1)))
        msegs = [s for g in mrec.get("groups", []) for s in g.get("segments", [])]
        mseg = max(msegs, key=lambda s: s.get("movies") or 0)
        many_gain = mp.store.abs(mseg["file"])
        res["estimate_many"] = dict(movies_used=mrec.get("movies_used"), segments=len(msegs),
                                    segment_movies=[s.get("movies") for s in msegs], seconds=mrec.get("seconds"))
        save()

        # 4. the arms
        prj = cel.open(os.path.join(root, "project"), create=True)
        imp2 = _labelled(prj, "Import", "set") or prj.run(
            "Import", settings=dict(movies=_links([path_of[s] for s in set_stems], os.path.join(root, "movies"))),
            inline=True, log=False, label="set")
        arms = {}
        if gain and res["gain_check"]["usable"]:
            arms["deposited gain"] = gain
        arms.update({"no gain": "", "gain estimate": "estimate", "estimate many": many_gain})
        first = next(iter(arms))
        key = {k: k.replace(" ", "_") for k in arms}
        redo = [x.strip() for x in (a.redo or "").split(",") if x.strip()]
        for k in redo:                               # (--redo: this arm's jobs made again under new labels - part 3:
            key[k] += "_v2"                          # apof_f4's deposited arm with MotionCtf's corrected orientation)
        res["redone_arms"] = redo
        res["arms"] = list(arms)
        mc = {}
        for k, g in arms.items():
            mc[k] = _labelled(prj, "MotionCtf", key[k]) or prj.run(
                "MotionCtf", inputs=dict(movies=imp2.id), settings=dict(mcp, gain=g, figures="none", **G), inline=True,
                log=False, label=key[k])
            print(f"[bench2] {k}: {mc[k].name} fixed pattern {json.dumps(mc[k].summary.get('fixed_pattern'))}",
                  flush=True)
        bh = bm.behind(st, st.job(rf.id))
        if c.get("extract"):
            xs = dict(c["extract"])
        else:
            ep = bh["ex"].params                 # (a version-1 extraction has no src_box: its box is the raw box)
            xs = dict(raw_box=int(ep.get("src_box") or ep["box"]), box_px=int(ep["box"]))
        xs["micrograph_limits"] = "none"
        res["extract_settings"] = xs
        diameter = float(c.get("diameter_a") or bh["picks"].params.get("diameter_a"))
        res["diameter_a"] = diameter
        ex, ref3 = {}, {}
        for k in arms:
            ex[k] = _labelled(prj, "Extract", "ex_" + key[k])
            if ex[k] is None:
                pk = _labelled(prj, "Pick", "coords_" + key[k])
                if pk is None:
                    pk, n = _place_picks(prj, mc[k], coords, diameter, "coords_" + key[k])
                ex[k] = prj.run("Extract", inputs=dict(picks=pk.id), settings=dict(xs, **G), inline=True, log=False,
                                label="ex_" + key[k])
        for k in arms:
            ref3[k] = _labelled(prj, "Refine3D", "ref_" + key[k]) or prj.run(
                "Refine3D", inputs=dict(particles=ex[k].id),
                settings=dict(c.get("refine") or {}, reference_map=ref_map, sym=c["sym"], **G),
                inline=True, log=False, label="ref_" + key[k])
            print(f"[bench2] {k}: {ref3[k].name} {ref3[k].summary.get('resolution_a')} A", flush=True)
        ref_arm = reference_arm({k: mc[k].params.get("gain_orientation") for k in arms})   # (verdicts()' reference)
        r0 = float(ref3[ref_arm].summary["resolution_a"])
        band = (r0, 1.25 * r0)
        res["band_reference"] = ref_arm
        by_job = {}
        if c.get("model"):
            sc = e2e_score(dict(model=c["model"], bands=c.get("bands") or [[8, 5], [5, 4], [4, 3.5], [3.5, 3.0]]),
                           os.path.join(root, "project"), [ref3[k].id for k in arms], [],
                           os.path.join(root, "scores.json"), hold=False)
            by_job = {r["job"]: r for r in sc["rows"]}
        drop = ("name", "dock_log", "job", "type", "apix", "box")
        res["arms_results"] = {}
        for k in arms:
            mic = prj.store.micrographs(mc[k].id)
            fit = mic["ctf_fit_res"].to_numpy(float) if "ctf_fit_res" in mic else np.zeros(0)
            res["arms_results"][k] = dict(
                refine3d=dict(_res(ref3[k], band), **{x: v for x, v in by_job.get(ref3[k].id, {}).items()
                                                      if x not in drop}),
                particles_extracted=ex[k].summary.get("particles"),
                ctf=dict(_ctf(prj, mc[first], mc[k]),
                         fit_res_median_a=round(float(np.nanmedian(fit)), 2) if len(fit) else None,
                         micrographs=int(len(mic))),
                motion=_motion(prj, mc[first], mc[k]), fixed_pattern_in_job=mc[k].summary.get("fixed_pattern"),
                gain_orientation=mc[k].params.get("gain_orientation"),
                gain_estimated=mc[k].summary.get("gain_estimated"), motion_seconds=mc[k].summary.get("seconds"))
        res["band_a"] = band
        res["bands"] = c.get("bands") or PART2_BANDS
        save()

        # 5. the gains and the held-out movies' fixed pattern
        fr0 = read(path_of[set_stems[0]], flip)
        gains, npz = {"as read": None}, {}
        if "deposited gain" in arms:                 # (the orientation the gain check found best)
            gains["deposited gain"], res["deposited_orientation"] = dep_gain, res["gain_check"]["orientation"]
        ge_sum = mc["gain estimate"].summary.get("gain_estimated") or {}
        segs = [s for g in ge_sum.get("groups", []) for s in g.get("segments", [])]
        seg = max(segs, key=lambda s: s.get("movies") or 0)
        gains["gain estimate"], res["estimate_orientation"] = estimate_on(prj.store.abs(seg["file"]), fr0, dev)
        gains["estimate many"], res["estimate_many_orientation"] = estimate_on(many_gain, fr0, dev)
        res["estimate_segments"] = len(segs)
        del fr0
        if "deposited gain" in gains:
            res["gain_agreement"] = compare_gains(gains["gain estimate"], gains["deposited gain"], b)
            res["gain_agreement_many"] = compare_gains(gains["estimate many"], gains["deposited gain"], b)
            npz["crop_deposited"] = _crop(gains["deposited gain"])
        res["gain_agreement_set_vs_many"] = compare_gains(gains["gain estimate"], gains["estimate many"], b)
        npz["crop_estimate"] = _crop(gains["gain estimate"])
        npz["crop_estimate_many"] = _crop(gains["estimate many"])
        save()
        t0 = time.time()
        pat, spec = heldout_pattern([path_of[s] for s in held], gains, b, apix_mic, flip, dev)
        res["heldout_pattern"] = dict(pat, seconds=round(time.time() - t0, 1))
        for k, v in spec.items():
            npz["spectrum_" + k.replace(" ", "_")] = v
        np.savez_compressed(os.path.join(root, "gain_bench.npz"), **npz)
        res["finished"] = time.strftime("%Y-%m-%d %H:%M")
        save()
    print(json.dumps(res, indent=1, default=str), flush=True)


def MC_KEYS_SKIP(params: dict) -> tuple:
    """MotionCtf parameters not copied into the arms: the gain fields and run bookkeeping (anything not a setting)."""
    from celeris.pipeline import MotionSettings
    from dataclasses import fields
    names = {f.name for f in fields(MotionSettings)}
    return tuple(k for k in params if k in MC_SKIP or k not in names)


# ------------------------------------------------------------------------------- vsrelion: Celeris vs relion_estimate_gain
RELION_ARMS = ("relion", "relion_all")


def _write_movie_star(path: str, paths: list):
    """A movie STAR file relion_estimate_gain reads (data_movies, _rlnMicrographMovieName), written by temp + replace."""
    with open(path + ".tmp", "w") as fh:
        fh.write("\ndata_movies\n\nloop_\n_rlnMicrographMovieName #1\n")
        for p in paths:
            fh.write(os.path.abspath(p) + "\n")
    os.replace(path + ".tmp", path)


def _wait_file(path: str, fail: str, hours: float, what: str):
    t0 = time.time()
    while not os.path.exists(path):
        if os.path.exists(fail):
            raise SystemExit(f"{what} failed: {open(fail).read()[-2000:]}")
        if time.time() - t0 > hours * 3600:
            raise SystemExit(f"{what}: not done after {hours} h")
        time.sleep(30)
    with open(path) as fh:
        return json.load(fh)


def _mc_oriented(prj, imp, mcp: dict, gain: str, orientation: str | None, G: dict, label: str):
    """A MotionCtf job (inline) with gain file `gain` applied in a fixed orientation: written into the job's params
    before its run, which then reuses it as its own recorded orientation (pipeline: own run, recorded orientation)."""
    from celeris.jobs import new_job
    from celeris.scheduler import run_job
    st = prj.store
    j = new_job(st, "MotionCtf", dict(movies=imp.id), dict(mcp, gain=gain, figures="none", **G), label)
    if orientation:
        st.update_params(st.job(j.id), gain_orientation=orientation)
    if st.job(j.id).status not in ("finished", "waiting"):
        run_job(st, j.id, log=lambda *x: None, auto_select=False)
    out = prj.job(j.id)
    if out.status != "finished":
        raise SystemExit(f"{label}: MotionCtf {out.status}")
    if orientation and out.params.get("gain_orientation") != orientation:
        raise SystemExit(f"{label}: ran with {out.params.get('gain_orientation')}, not {orientation}")
    return out


def _own_rule(path: str, fr, dev) -> dict:
    """What MotionCtf's own rule (preprocess.orientation_scores, model 2) decides for a gain file on one movie."""
    try:
        try:
            sc = pp.orientation_scores(pp.read_gain(path), fr, dev)
        except gpu.OutOfMemoryError:                     # (the same statistic on the host)
            sc = pp.orientation_scores(pp.read_gain(path), fr, torch.device("cpu"))
    except Exception as e:                               # noqa: BLE001 - recorded, not a failure of the comparison
        return dict(error=str(e)[:300])
    best = sc["scores"][0][0] if sc["scores"] else None
    ok = not sc["reason"] and sc["z"] >= pp.ORIENT_Z and sc["margin_z"] >= pp.ORIENT_MARGIN_Z
    return dict(orientation=best, applied=bool(ok), z=round(float(sc["z"]), 1), lead=round(float(sc["margin_z"]), 1),
                runner_up=sc["runner_up"], reason=sc["reason"],
                removed_pct=round(100 * math.copysign(math.sqrt(abs(sc["drop"])), sc["drop"]), 3),
                before_pct=round(100 * math.sqrt(max(sc["before"], 0.0)), 3))


def _defects(g: torch.Tensor) -> dict:
    """A gain's own defect marking (0 or not finite) and what Celeris's gain-defect rule finds in it."""
    d = pp.gain_defects(g.detach().cpu().to(torch.float64))
    d = d.numpy() if hasattr(d, "numpy") else np.asarray(d)
    gn = g.detach().cpu().numpy()
    return dict(marked=int((~np.isfinite(gn) | (gn <= 0)).sum()), celeris_rule=int(d.sum())), d


def cmd_vsrelion(a):
    """Celeris's gain estimate vs relion_estimate_gain (records/benchmarks/gain-vs-relion.md). Part 2's selection
    (part2_selection); writes ROOT/relion/set.star and all.star (the movies of the set / of the pool less the held-out,
    acquisition order) and ROOT/relion/lists.json, then waits for ROOT/relion/<list>.done.json (written by the RELION
    job: gain file, seconds, command, version, host) or <list>.failed. Arms, one MotionCtf each on the set: deposited
    (gain check passes) / none / celeris (gain "estimate") / relion / relion_all / celeris_all (gainest.estimate on
    "all" in a project of its own) - every gain file applied in the gain check's orientation (gain_usable, 32 probe
    movies), recorded in the job before it runs; then Pick / Extract / Refine3D as bench2, Refine3D again with
    split_seed 2 for the reference arm, celeris and relion; map-model scores; the gains vs the deposited gain and vs
    each other; the held-out pattern with every gain; MotionCtf's own rule on each RELION gain; the estimates' times."""
    import celeris as cel
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from e2e_bench import score as e2e_score
    from eval_gpu import held_gpu
    from celeris.jobs import new_job
    c = json.load(open(a.config))
    t_all = time.time()
    root = os.path.abspath(a.root)
    rdir = os.path.join(root, "relion")
    os.makedirs(rdir, exist_ok=True)
    res = dict(case=c["case"], entry=c.get("entry"), detector=c.get("detector"), n_best=c["n_best"],
               part="vs relion", started=time.strftime("%Y-%m-%d %H:%M"))

    def save():
        res["elapsed_s"] = round(time.time() - t_all, 1)
        for p in (os.path.join(root, "vsrelion.json"), a.out):
            if p:
                with open(p + ".tmp", "w") as fh:
                    json.dump(res, fh, indent=1, default=str)
                os.replace(p + ".tmp", p)

    import contextlib
    with (contextlib.nullcontext(gpu.default()) if a.prep_only else
          held_gpu(f"gain vs relion {c['case']}", timeout=7 * 86400)) as dev:
        from celeris import gpulock
        G = {}
        if gpulock.ledger() is not None and gpu.is_gpu(dev) and gpu.count() > 1:
            num = gpulock.number_of(gpu.uuid(dev.index or 0))
            if num is not None and num >= 0:
                G = dict(gpus=str(num))
        res["inline_gpus"] = G.get("gpus", "auto")
        S = part2_selection(c, G)
        st, rf, smc, path_of, pool = S.st, S.rf, S.smc, S.path_of, S.pool
        set_stems, sset, rest, held = S.set_stems, S.sset, S.rest, S.held
        bad = set(c.get("damaged_movies") or [])     # (movies that do not decode: left out of "all" for both programs)
        if bad & (sset | set(held)):
            raise SystemExit(f"damaged movies in the set or the held-out: {sorted(bad & (sset | set(held)))}")
        rest = [s for s in rest if s not in bad]
        order = {s: i for i, s in enumerate(pool)}
        set_acq = sorted(set_stems, key=order.get)
        all_same = set(rest) == sset
        lists = {"set": set_acq} if all_same else {"set": set_acq, "all": list(rest)}
        res["selection"] = dict(S.selection, all_movies=len(rest), all_same_as_set=all_same,
                                damaged_left_out=sorted(bad & set(S.rest)))
        for k, v in lists.items():
            _write_movie_star(os.path.join(rdir, k + ".star"), [path_of[s] for s in v])
        with open(os.path.join(rdir, "lists.json.tmp"), "w") as fh:
            json.dump({k: len(v) for k, v in lists.items()}, fh)
        os.replace(os.path.join(rdir, "lists.json.tmp"), os.path.join(rdir, "lists.json"))
        print(f"[vsrelion] {c['case']}: set {len(set_stems)}, all {len(rest)}, held-out {len(held)}, "
              f"{S.selection['good_particles_set']:,} particles", flush=True)
        save()
        if a.prep_only:                              # (the selection and the RELION lists only: a CPU job)
            return

        mcp = {k: v for k, v in smc.params.items() if k not in MC_KEYS_SKIP(smc.params)}
        mcp.update(c.get("motion") or {})
        gain = c.get("gain", smc.params.get("gain") or "")
        b = ge.check_bin(float(mcp.get("bin") or 1))
        apix_mic = float(mcp["apix"]) * b
        flip = bool(mcp.get("flip_y"))
        res["motion_settings"] = {k: v for k, v in mcp.items() if not isinstance(v, (dict, list))}
        probe = [path_of[s] for s in _even([s for s in rest if s not in sset] or rest, 32)]
        res["probe_movies_outside_set"] = int(len([s for s in rest if s not in sset]))
        files, checks, gtens = {}, {}, {}
        if gain:
            checks["deposited"], gtens["deposited"] = gain_usable(probe, gain, b, flip, dev)
            res["gain_check"] = checks["deposited"]
            print(f"[vsrelion] deposited gain check: {json.dumps(checks['deposited']['terms'])}", flush=True)
            save()

        # Celeris from "all" (a project of its own: the estimate alone)
        est_sec = {}
        if not all_same:
            mp = cel.open(os.path.join(root, "all_project"), create=True)
            mimp = _labelled(mp, "Import", "all") or mp.run(
                "Import", settings=dict(movies=_links([path_of[s] for s in rest], os.path.join(root, "all_movies"))),
                inline=True, log=False, label="all")
            jj = _labelled(mp, "MotionCtf", "estimate_all")
            mrec = ge.read_record(mp.store.job(jj.id)) if jj is not None else None
            if mrec is None:
                j = new_job(mp.store, "MotionCtf", dict(movies=mimp.id),
                            dict(mcp, gain="estimate", gain_movies=len(rest), figures="none"), "estimate_all")
                mrec = ge.estimate(mp.store, mp.store.job(j.id), log=print)
                mp.store.set_status(mp.store.job(j.id), "finished", dict(estimate_seconds=mrec.get("seconds")))
            msegs = [s for g in mrec.get("groups", []) for s in g.get("segments", [])]
            files["celeris_all"] = mp.store.abs(max(msegs, key=lambda s: s.get("movies") or 0)["file"])
            res["celeris_all_estimate"] = dict(movies_used=mrec.get("movies_used"), segments=len(msegs),
                                               segment_movies=[s.get("movies") for s in msegs])
            est_sec["celeris_all"] = mrec.get("seconds")
            save()

        # RELION's gains (CPU jobs of their own, started on lists.json)
        res["relion_runs"] = {}
        for k in lists:
            arm = "relion" if k == "set" else "relion_all"
            d = _wait_file(os.path.join(rdir, k + ".done.json"), os.path.join(rdir, k + ".failed"), a.wait_hours,
                           f"relion_estimate_gain ({k})")
            files[arm] = d["gain"]
            est_sec[arm] = d.get("seconds")
            res["relion_runs"][arm] = {x: v for x, v in d.items() if x != "gain"}
        for arm in [x for x in ("celeris_all", "relion", "relion_all") if x in files]:
            checks[arm], gtens[arm] = gain_usable(probe, files[arm], b, flip, dev)
        gtens = {k: v.cpu() for k, v in gtens.items()}   # (on the host while the arms' jobs run)
        res["gain_checks"] = {k: v for k, v in checks.items()}
        fr0 = read(path_of[set_acq[0]], flip)
        res["own_rule"] = {arm: _own_rule(files[arm], fr0, dev) for arm in files}
        del fr0
        save()

        # the arms
        prj = cel.open(os.path.join(root, "project"), create=True)
        imp2 = _labelled(prj, "Import", "set") or prj.run(
            "Import", settings=dict(movies=_links([path_of[s] for s in set_stems], os.path.join(root, "movies"))),
            inline=True, log=False, label="set")
        arms = {}
        if gain and checks["deposited"]["usable"]:
            arms["deposited"] = (gain, checks["deposited"]["orientation"])
        arms["none"] = ("", None)
        arms["celeris"] = ("estimate", None)
        arms["relion"] = (files["relion"], checks["relion"]["orientation"])
        for arm in ("celeris_all", "relion_all"):
            if arm in files:
                arms[arm] = (files[arm], checks[arm]["orientation"])
        first = next(iter(arms))
        res["arms"] = list(arms)
        res["reference"] = first
        mc = {}
        for k, (g, o) in arms.items():
            mc[k] = _labelled(prj, "MotionCtf", k) or _mc_oriented(prj, imp2, mcp, g, o, G, k)
            print(f"[vsrelion] {k}: {mc[k].name} {mc[k].params.get('gain_orientation')} fixed pattern "
                  f"{json.dumps(mc[k].summary.get('fixed_pattern'))}", flush=True)
        ge_sum = mc["celeris"].summary.get("gain_estimated") or {}
        est_sec["celeris"] = ge_sum.get("seconds")
        res["estimate_seconds"] = est_sec
        save()
        from celeris import bestmics as bm
        bh = bm.behind(st, st.job(rf.id))
        if c.get("extract"):
            xs = dict(c["extract"])
        else:
            ep = bh["ex"].params
            xs = dict(raw_box=int(ep.get("src_box") or ep["box"]), box_px=int(ep["box"]))
        xs["micrograph_limits"] = "none"
        res["extract_settings"] = xs
        diameter = float(c.get("diameter_a") or bh["picks"].params.get("diameter_a"))
        res["diameter_a"] = diameter
        ex, ref3, rep = {}, {}, {}
        for k in arms:
            ex[k] = _labelled(prj, "Extract", "ex_" + k)
            if ex[k] is None:
                pk = _labelled(prj, "Pick", "coords_" + k)
                if pk is None:
                    pk, _ = _place_picks(prj, mc[k], S.coords, diameter, "coords_" + k)
                ex[k] = prj.run("Extract", inputs=dict(picks=pk.id), settings=dict(xs, **G), inline=True, log=False,
                                label="ex_" + k)
        rs = dict(c.get("refine") or {}, reference_map=S.ref_map, sym=c["sym"], **G)
        for k in arms:
            ref3[k] = _labelled(prj, "Refine3D", "ref_" + k) or prj.run(
                "Refine3D", inputs=dict(particles=ex[k].id), settings=rs, inline=True, log=False, label="ref_" + k)
            print(f"[vsrelion] {k}: {ref3[k].name} {ref3[k].summary.get('resolution_a')} A "
                  f"({ref3[k].summary.get('resolution_interp_a')})", flush=True)
        for k in dict.fromkeys([first, "celeris", "relion"]):
            rep[k] = _labelled(prj, "Refine3D", "ref_" + k + "_s2") or prj.run(
                "Refine3D", inputs=dict(particles=ex[k].id), settings=dict(rs, split_seed=2), inline=True, log=False,
                label="ref_" + k + "_s2")
            print(f"[vsrelion] {k} repeat: {rep[k].summary.get('resolution_a')} A "
                  f"({rep[k].summary.get('resolution_interp_a')})", flush=True)
        r0 = float(ref3[first].summary["resolution_a"])
        band = (r0, 1.25 * r0)
        by_job = {}
        if c.get("model"):
            ids = [ref3[k].id for k in arms] + [rep[k].id for k in rep]
            sc = e2e_score(dict(model=c["model"], bands=c.get("bands") or PART2_BANDS),
                           os.path.join(root, "project"), ids, [], os.path.join(root, "scores.json"), hold=False)
            by_job = {r["job"]: r for r in sc["rows"]}
        drop = ("name", "dock_log", "job", "type", "apix", "box")

        def _scored(r):
            return dict(_res(r, band), **{x: v for x, v in by_job.get(r.id, {}).items() if x not in drop})
        res["arms_results"] = {}
        for k in arms:
            mic = prj.store.micrographs(mc[k].id)
            fit = mic["ctf_fit_res"].to_numpy(float) if "ctf_fit_res" in mic else np.zeros(0)
            res["arms_results"][k] = dict(
                refine3d=_scored(ref3[k]), repeat=_scored(rep[k]) if k in rep else None,
                particles_extracted=ex[k].summary.get("particles"),
                ctf=dict(_ctf(prj, mc[first], mc[k]),
                         fit_res_median_a=round(float(np.nanmedian(fit)), 2) if len(fit) else None,
                         micrographs=int(len(mic))),
                motion=_motion(prj, mc[first], mc[k]), fixed_pattern_in_job=mc[k].summary.get("fixed_pattern"),
                gain_orientation=mc[k].params.get("gain_orientation"),
                gain_defects_in_job=mc[k].summary.get("gain_defects"),
                gain_estimated=mc[k].summary.get("gain_estimated"), motion_seconds=mc[k].summary.get("seconds"))
        res["band_a"] = band
        res["bands"] = c.get("bands") or PART2_BANDS
        save()

        # the gains: directly, and on the held-out movies
        fr0 = read(path_of[set_acq[0]], flip)
        segs = [s for g in ge_sum.get("groups", []) for s in g.get("segments", [])]
        seg = max(segs, key=lambda s: s.get("movies") or 0)
        gtens = {k: v.to(dev) for k, v in gtens.items()}
        gtens["celeris"], _ = estimate_on(prj.store.abs(seg["file"]), fr0, dev)
        res["celeris_segments"] = len(segs)
        del fr0
        gains = {"as read": None}
        for k in ("deposited", "celeris", "relion", "celeris_all", "relion_all"):
            if k in gtens and (k != "deposited" or "deposited" in arms):
                gains[k] = gtens[k]
        res["defects"] = {}
        masks = {}
        for k in [x for x in ("deposited", "celeris", "relion", "celeris_all", "relion_all") if x in gtens]:
            res["defects"][k], masks[k] = _defects(gtens[k])
        if "deposited" in masks:
            for k in masks:
                if k != "deposited":
                    res["defects"][k]["celeris_rule_shared_with_deposited"] = int((masks[k] & masks["deposited"]).sum())
        res["gain_agreement"] = {}
        if "deposited" in gtens:                     # (bgal_k3's too: descriptive, its gain flagged not usable)
            for k in [x for x in ("celeris", "relion", "celeris_all", "relion_all") if x in gtens]:
                res["gain_agreement"][k + " vs deposited"] = compare_gains(gtens[k], gtens["deposited"], b)
        res["gain_agreement"]["relion vs celeris"] = compare_gains(gtens["relion"], gtens["celeris"], b)
        if "relion_all" in gtens:
            res["gain_agreement"]["relion_all vs celeris_all"] = compare_gains(gtens["relion_all"],
                                                                               gtens["celeris_all"], b)
        npz = {"crop_" + k: _crop(v) for k, v in gtens.items()}
        save()
        t0 = time.time()
        pat, spec = heldout_pattern([path_of[s] for s in held], gains, b, apix_mic, flip, dev)
        res["heldout_pattern"] = dict(pat, seconds=round(time.time() - t0, 1))
        for k, v in spec.items():
            npz["spectrum_" + k.replace(" ", "_")] = v
        np.savez_compressed(os.path.join(root, "vsrelion.npz"), **npz)
        res["verdicts"] = vsrelion_verdicts(res)
        res["finished"] = time.strftime("%Y-%m-%d %H:%M")
        save()
    print(json.dumps(res.get("verdicts"), indent=1, default=str), flush=True)


def _band_key(r: dict, ref: str, t: float):
    arm = r["arms_results"][ref]["refine3d"]
    key = None
    for lo, hi in r.get("bands") or PART2_BANDS:
        if hi <= t <= lo and f"mm_{lo:g}_{hi:g}" in arm:
            key = f"mm_{lo:g}_{hi:g}"
    return key or "mean_fsc_band"


def vsrelion_verdicts(r: dict) -> dict:
    """gain-vs-relion.md's rule, fixed in advance. Floors from the split_seed 2 repeats (reference arm, celeris, relion):
    floor_res = max(0.05 A, 2 x the largest |repeat - first run| of the interpolated FSC 0.143), floor_band = max(0.01,
    2 x the same for the primary-band mean). Head-to-heads (relion side - celeris side): relion vs celeris (primary),
    relion_all vs celeris_all, relion_all vs celeris. Each arm vs the reference by part 2's rule and by the floors."""
    arms = r["arms_results"]
    ref = r.get("reference") or ("deposited" if "deposited" in arms else "none")
    r0 = float(arms[ref]["refine3d"]["resolution_a"])
    key = _band_key(r, ref, 1.25 * r0)

    def res_i(x):
        v = x.get("interpolated_a")
        return float(v if v is not None else x["resolution_a"])
    dr, db = [], []
    for k, a in arms.items():
        if a.get("repeat"):
            dr.append(abs(res_i(a["repeat"]) - res_i(a["refine3d"])))
            if a["repeat"].get(key) is not None and a["refine3d"].get(key) is not None:
                db.append(abs(float(a["repeat"][key]) - float(a["refine3d"][key])))
    floor_res = max(0.05, 2 * max(dr)) if dr else 0.05
    floor_band = max(0.01, 2 * max(db)) if db else 0.01
    out = dict(reference=ref, r0=r0, primary=key, primary_ref=arms[ref]["refine3d"].get(key),
               repeat_spread_res_a=round(max(dr), 3) if dr else None, repeat_spread_band=round(max(db), 4) if db else None,
               floor_res_a=round(floor_res, 3), floor_band=round(floor_band, 4), arms={}, head_to_head={})
    b0 = arms[ref]["refine3d"].get(key)
    for k, a in arms.items():
        res, bb = float(a["refine3d"]["resolution_a"]), a["refine3d"].get(key)
        d_res = round(res - r0, 3)
        d_ri = round(res_i(a["refine3d"]) - res_i(arms[ref]["refine3d"]), 3)
        d_b = round(float(bb) - float(b0), 4) if bb is not None and b0 is not None else None
        out["arms"][k] = dict(d_res_a=d_res, d_res_interp_a=d_ri, d_primary=d_b,
                              as_good_part2=bool(d_res <= 0.05 + 1e-9 and d_b is not None and d_b >= -0.01 - 1e-9),
                              as_good_floors=bool(d_ri <= floor_res + 1e-9 and d_b is not None
                                                  and d_b >= -floor_band - 1e-9))
    for x, y in (("relion", "celeris"), ("relion_all", "celeris_all"), ("relion_all", "celeris")):
        if x not in arms or y not in arms:
            continue
        d_res = round(res_i(arms[x]["refine3d"]) - res_i(arms[y]["refine3d"]), 3)
        bx, by = arms[x]["refine3d"].get(key), arms[y]["refine3d"].get(key)
        d_b = round(float(bx) - float(by), 4) if bx is not None and by is not None else 0.0
        better = d_res <= -floor_res - 1e-9 or d_b >= floor_band + 1e-9
        worse = d_res >= floor_res + 1e-9 or d_b <= -floor_band - 1e-9
        v = "mixed" if better and worse else "RELION better" if better else "RELION worse" if worse else "similar"
        out["head_to_head"][f"{x} vs {y}"] = dict(d_res_interp_a=d_res, d_primary=d_b, verdict=v)
    hp = (r.get("heldout_pattern") or {}).get("variants") or {}

    def rms(k):
        v = (hp.get(k) or {}).get("rms_pct")
        return float(v) if v is not None else None
    out["heldout"] = {}
    for x, y in (("relion", "celeris"), ("relion_all", "celeris_all"), ("relion_all", "celeris")):
        rx, ry = rms(x), rms(y)
        if rx is None or ry is None:
            continue
        lo, hi = min(rx, ry), max(rx, ry)
        diff = hi - lo >= 0.1 and hi - lo >= 0.1 * hi
        out["heldout"][f"{x} vs {y}"] = dict(rms_pct=(rx, ry), verdict=(
            "the same" if not diff else "RELION leaves less" if rx < ry else "RELION leaves more"))
    return out


def cmd_record_vsrelion(a):
    """The repository record of vsrelion results (paths dropped: scripts/public_record), verdicts recomputed, crops and
    spectra in one npz."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from public_record import leftovers, public_arguments
    cases = []
    for p in a.results:
        r = json.load(open(p))
        for arm in (r.get("arms_results") or {}).values():
            for g in ((arm.get("gain_estimated") or {}).get("groups") or []):
                for sg in g.get("segments") or []:
                    sg.pop("file", None)
        for d in (r.get("relion_runs") or {}).values():
            for x in ("star", "log", "host"):         # (no machine names in the record)
                d.pop(x, None)
        if r.get("arms_results") and r.get("heldout_pattern"):
            r["verdicts"] = vsrelion_verdicts(r)
        cases.append(r)
    rec = dict(benchmark="gain estimated from the movies: Celeris vs relion_estimate_gain vs the deposited gain vs "
                         "none (gain_eval.py vsrelion)", date=time.strftime("%Y-%m-%d"),
               arguments=public_arguments(dict(results=a.results)), code=a.code, cases=cases)
    for where, v in leftovers(rec):
        print(f"path-like value at {where}: {v}")
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    if a.npz:
        arrs = {}
        for p, r in zip(a.results, cases):
            z = np.load(os.path.join(os.path.dirname(p), "vsrelion.npz"))
            for k in z.files:
                arrs[f"{r['case']}__{k}"] = z[k].astype(np.float16) if k.startswith("crop") else z[k]
        np.savez_compressed(a.npz, **arrs)


def cmd_record(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from public_record import leftovers, public_arguments
    cases = []
    for p in a.results:
        r = json.load(open(p))
        for arm in (r.get("arms_results") or {}).values():      # project-relative gain file names: not results
            for g in ((arm.get("gain_estimated") or {}).get("groups") or []):
                for sg in g.get("segments") or []:
                    sg.pop("file", None)
        cases.append(r)
    rec = dict(benchmark="gain estimate from the movies vs the deposited gain vs none (gain_eval.py bench)",
               date=time.strftime("%Y-%m-%d"), arguments=public_arguments(dict(results=a.results)), code=a.code,
               cases=cases)
    left = leftovers(rec)
    for where, v in left:
        print(f"path-like value at {where}: {v}")
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    if a.npz:
        arrs = {}
        if old is not None and os.path.exists(a.npz):
            z0 = np.load(a.npz)
            arrs = {k: z0[k] for k in z0.files if k.split("__")[0] not in new_cases}
        for p, r in zip(a.results, [r for r in cases if r["case"] in new_cases] if old is not None else cases):
            z = np.load(os.path.join(os.path.dirname(p), "gain_bench.npz"))
            for k in z.files:
                arrs[f"{r['case']}__{k}"] = z[k].astype(np.float16) if k.startswith("crop") else z[k]
        np.savez_compressed(a.npz, **arrs)


PART2_BANDS = [[8, 5], [5, 4], [4, 3.5], [3.5, 3.0], [3.0, 2.6], [2.6, 2.2], [2.2, 1.9]]


def reference_arm(orientations: dict) -> str:
    """Part 2's reference arm from each arm's MotionCtf gain orientation: the deposited gain if MotionCtf applied it,
    else no gain (a gain matched in no orientation was not applied; a defects-only one - its defect pixels replaced,
    its pixel correction not applied - is not the deposited gain either)."""
    used = "deposited gain" in orientations and not pp.gain_unmatched(orientations["deposited gain"])
    return "deposited gain" if used else "no gain"


def verdicts(r: dict) -> dict:
    """Part 2's rule (gain-estimate.md, fixed in advance): reference arm = deposited gain if used, else no gain; r0 its
    FSC 0.143; primary band = the fixed band holding 1.25 r0 (map-model band mean with a model, else the mean corrected
    half-map FSC over r0 - 1.25 r0, which bench2 computed for every arm over the same band). An arm is as good as the
    reference when its FSC 0.143 <= r0 + 0.05 A and its primary-band mean >= the reference's - 0.01."""
    arms = r["arms_results"]
    ref = reference_arm({k: a.get("gain_orientation") for k, a in arms.items()})
    r0 = float(arms[ref]["refine3d"]["resolution_a"])
    t = 1.25 * r0
    key = None
    for lo, hi in r.get("bands") or PART2_BANDS:
        if hi <= t <= lo and f"mm_{lo:g}_{hi:g}" in arms[ref]["refine3d"]:
            key = f"mm_{lo:g}_{hi:g}"
    if key is None:
        key = "mean_fsc_band"
        band = r.get("band_a")                       # (bench2's half-map band must start at this reference's r0)
        if band is not None and abs(float(band[0]) - r0) > 1e-6:
            raise ValueError(f"{r.get('case')}: the half-map band {band} was measured from another arm's resolution "
                             f"than the reference '{ref}' ({r0} A); run bench2 of this case again")
    b0 = arms[ref]["refine3d"].get(key)
    out = dict(reference=ref, r0=r0, primary=key, primary_ref=b0, arms={})
    for k, a in arms.items():
        res, b = a["refine3d"]["resolution_a"], a["refine3d"].get(key)
        d_res = round(float(res) - r0, 3)
        d_b = round(float(b) - float(b0), 4) if b is not None and b0 is not None else None
        out["arms"][k] = dict(d_res_a=d_res, d_primary=d_b,
                              as_good=bool(d_res <= 0.05 + 1e-9 and d_b is not None and d_b >= -0.01 - 1e-9))
    return out


def cmd_record2(a):
    """The repository record of part 2: bench2 results (paths dropped), each case's verdicts (verdicts()), crops and
    spectra in one npz."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from public_record import leftovers, public_arguments
    cases = []
    for p in a.results:
        r = json.load(open(p))
        for arm in (r.get("arms_results") or {}).values():
            for g in ((arm.get("gain_estimated") or {}).get("groups") or []):
                for sg in g.get("segments") or []:
                    sg.pop("file", None)
        if r.get("arms_results"):
            r["verdicts"] = verdicts(r)
        cases.append(r)
    loaded = [(p, r["case"]) for p, r in zip(a.results, cases)]
    new_cases = {r["case"] for r in cases}
    old = json.load(open(a.out)) if a.update and os.path.exists(a.out) else None
    if old is not None:                              # --update: the record's other cases kept as they are
        cases = [r for r in old["cases"] if r["case"] not in new_cases] + cases
        order = [r["case"] for r in old["cases"]]
        cases.sort(key=lambda r: order.index(r["case"]) if r["case"] in order else len(order))
    rec = dict(benchmark="gain estimate, part 2: deposited / none / estimate from the set / estimate from many "
                         "(gain_eval.py bench2)", date=time.strftime("%Y-%m-%d"),
               arguments=public_arguments(dict(results=a.results)), code=a.code, cases=cases)
    if old is not None:
        rec.update(arguments=old.get("arguments"), code=old.get("code"),
                   updated=[dict(date=time.strftime("%Y-%m-%d"), cases=sorted(new_cases), code=a.code)]
                   + list(old.get("updated") or []))
    for where, v in leftovers(rec):
        print(f"path-like value at {where}: {v}")
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    if a.npz:
        arrs = {}
        if old is not None and os.path.exists(a.npz):
            z0 = np.load(a.npz)
            arrs = {k: z0[k] for k in z0.files if k.split("__")[0] not in new_cases}
        for p, case in loaded:
            f = os.path.join(os.path.dirname(p), "gain_bench.npz")
            if os.path.exists(f):
                z = np.load(f)
                for k in z.files:
                    arrs[f"{case}__{k}"] = (z[k][64:192, 64:192].astype(np.float16) if k.startswith("crop")
                                                 else z[k])
        np.savez_compressed(a.npz, **arrs)


# ------------------------------------------------------------------------------- orient: part 3 (gain orientation)
def flatness_pick(gain: np.ndarray, frames: np.ndarray, dev) -> dict:
    """The orientation the earlier preprocess.orient_gain picked: of the 16, the one whose
    product with the frame sum has the least pixel-to-pixel roughness (squared neighbour differences / mean^2, 16 px
    border, defect pixels at the mean); plain = the frame sum's own roughness."""
    s = pp._frame_sum(frames, dev)
    best = None
    for inv in (False, True):
        base = pp._inverted(np.asarray(gain, np.float32)) if inv else gain
        for name, f in pp.GAIN_ORIENT.items():
            g = pp._gain_to_shape(np.asarray(f(base)), s.shape)
            if g is None:
                continue
            gt = torch.as_tensor(np.array(g, dtype=np.float32), device=dev)
            ok = (torch.isfinite(gt) & (gt > 0))[16:-16, 16:-16]
            x = (s * gt.nan_to_num(0.0))[16:-16, 16:-16]
            x = torch.where(ok, x, x[ok].mean())
            rough = float(((x[1:, :] - x[:-1, :]).pow(2).mean() + (x[:, 1:] - x[:, :-1]).pow(2).mean()) / x.mean() ** 2)
            if best is None or rough < best[0]:
                best = (rough, name + (", inverted" if inv else ""))
    x = s[16:-16, 16:-16]
    plain = float(((x[1:, :] - x[:-1, :]).pow(2).mean() + (x[:, 1:] - x[:, :-1]).pow(2).mean()) / x.mean() ** 2)
    return dict(orientation=best[1], roughness=round(best[0], 5), plain=round(plain, 5), smoother_without=best[0] > plain)


def _orient_movie(path: str, ms: dict) -> np.ndarray:
    """A movie's frames as MotionCtf reads them (EER grouping, frame window, flip_y)."""
    fr = pp.read_movie(path, **pp.eer_args(ms))
    fr = fr[None] if fr.ndim == 2 else fr
    lo, hi = pp.frame_window(ms, len(fr))
    fr = fr[lo:hi]
    return np.ascontiguousarray(fr[:, ::-1]) if ms.get("flip_y") else fr


SE_TILES = (16, 32, 64, 128, 256, 512)


def _tile_se(qmap: torch.Tensor, keep: torch.Tensor) -> tuple[float, dict]:
    """(mean of qmap over keep, {"px": standard error with pixels independent - the rule's, preprocess._mean_se;
    T: from the spread of T x T tile means, a ratio estimator, for T in SE_TILES with >= 8 tiles})."""
    mean, se = pp._mean_se(qmap, keep)
    k = keep.to(torch.float64)
    x = qmap.to(torch.float64) * k
    by = {"px": se}
    H, W = x.shape
    for t in SE_TILES:
        h, w = H // t * t, W // t * t
        if h == 0 or w == 0:
            continue
        sx = x[:h, :w].reshape(h // t, t, w // t, t).sum((1, 3)).reshape(-1)
        sn = k[:h, :w].reshape(h // t, t, w // t, t).sum((1, 3)).reshape(-1)
        use = sn > 0
        m = int(use.sum())
        if m < 8:
            continue
        sx, sn = sx[use], sn[use]
        mt = float(sx.sum() / sn.sum())
        by[t] = float(math.sqrt(m / (m - 1) * float(((sx - mt * sn) ** 2).sum())) / float(sn.sum()))
    return mean, by


def orient_se(gain: np.ndarray, frames: np.ndarray, sc: dict, dev, groups: int = 8) -> dict:
    """The standard error of orientation_scores' drop (best orientation) and lead (over its runner-up) measured three
    ways: per pixel (each pixel's products independent: the rule's), from T x T tile means (SE_TILES; neighbouring
    pixels' shared background / specimen / pattern inside a tile), and by a delete-a-group jackknife over the judged
    parts' frames (up to `groups` groups of each part, frame numbers j mod groups; var = sum over the two parts of (g -
    1) / g sum (theta_j - theta)^2). The frames' counting noise is independent between frames whatever its spatial
    correlation within a frame (charge sharing, EER / super-resolution sub-pixels, the 33 px local mean), so the
    jackknife is the drop's error given this movie's fixed pattern and specimen - the question the rule asks. The tile
    error also counts how much the gain's effect varies over the detector, which is not noise of this movie's drop."""
    from celeris import gainest as ge
    shape = tuple(frames.shape[-2:])
    hot, _, s = pp.frame_defects(frames, None, dev, want_sum=True)
    good = torch.isfinite(s) & ~hot & ge.interior(shape, dev=dev)
    del hot, s
    raw = np.nan_to_num(np.asarray(gain, np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    def gain_of(name):
        G = torch.as_tensor(pp.oriented_gain(raw, name, shape), device=dev)
        return G, good & (G > 0)
    parts = [np.arange(k, len(frames), 3) for k in (1, 2)]
    S = [pp._frame_sum(frames[p], dev) for p in parts]
    best, runner = sc["scores"][0][0], sc["runner_up"]
    G1, ok1 = gain_of(best)
    if runner:
        G2, ok2 = gain_of(runner)
        keep = ok1 & ok2

    def drop_map(S1, S2):
        pb, pa = pp.held_out_products(S1, S2, G1, ok1)
        return torch.where(ok1, pb - pa, torch.zeros_like(pb))

    def lead_map(S1, S2):
        _, pa2 = pp.held_out_products(S1, S2, G2, keep)
        _, pa1 = pp.held_out_products(S1, S2, G1, keep)
        return torch.where(keep, pa2 - pa1, torch.zeros_like(pa1))

    def measured(fmap, mask):
        mean, by = _tile_se(fmap(*S), mask)
        n = float(mask.sum())
        var, gs = 0.0, []
        for k in (0, 1):
            idx = parts[k]
            g = min(groups, len(idx))
            gs.append(g)
            if g < 2:
                var = float("nan")
                continue
            th = []
            for j in range(g):
                Sk = S[k] - pp._frame_sum(frames[idx[j::g]], dev)
                m = fmap(Sk, S[1]) if k == 0 else fmap(S[0], Sk)
                th.append(float(m.sum()) / n)
            th = np.asarray(th)
            var += (g - 1) / g * float(((th - th.mean()) ** 2).sum())
        by["jackknife"] = math.sqrt(var) if math.isfinite(var) else None
        return mean, by, gs

    drop, se, gs = measured(drop_map, ok1)
    out = dict(best=best, drop=float(f"{drop:.4g}"), drop_check=float(f"{sc['drop']:.4g}"), groups=gs,
               se={str(k): (float(f"{v:.4g}") if v else None) for k, v in se.items()},
               z={str(k): (round(drop / v, 1) if v else None) for k, v in se.items()}, runner_up=runner)
    if runner:
        lead, lse, _ = measured(lead_map, keep)
        out.update(lead=float(f"{lead:.4g}"), lead_check=round(sc["margin_z"], 1),
                   lead_se={str(k): (float(f"{v:.4g}") if v else None) for k, v in lse.items()},
                   lead_z={str(k): (round(lead / v, 1) if v else None) for k, v in lse.items()})
    return out


def cmd_orient_se(a):
    """orient-se: the drop's / lead's standard error per pixel, from tile means and by a frame jackknife (orient_se) on
    the movies `orient` reads, at full dose, on the first shares of the frames (--windows) and with a control gain."""
    import celeris as cel
    from celeris import bestmics as bm
    c = json.load(open(a.config))
    root = os.path.abspath(a.root)
    ms = json.load(open(os.path.join(root, "gain_bench.json")))["motion_settings"]
    sp = cel.open(c["source_root"])
    rf = _src_refine(sp, c.get("source_refine", "auto"))
    st = sp.store
    smc = sp.job(bm.behind(st, st.job(rf.id))["mc"].id if str(c.get("source_mc", "auto")) == "auto"
                 else int(c["source_mc"]))
    gain = pp.read_gain(c.get("gain", smc.params.get("gain") or ""))
    other = pp.read_gain(a.other_gain) if a.other_gain else None
    paths = sorted(glob.glob(os.path.join(root, "movies", "*")))
    pick = sorted(set(np.linspace(0, len(paths) - 1, a.n).round().astype(int).tolist()))
    dev = gpu.default()
    fracs = [float(x) for x in a.windows.split(",") if x.strip()] if a.windows else []
    out = dict(case=c["case"], entry=c.get("entry"), detector=c.get("detector"), groups=a.groups, tiles=list(SE_TILES),
               rule=dict(orient_z=pp.ORIENT_Z, margin_z=pp.ORIENT_MARGIN_Z), control_case=a.other_case or None,
               rows=[])

    def one(what, i, g, f, **kw):
        sc = pp.orientation_scores(g, f, dev)
        row = dict(what=what, index=int(i), frames=int(len(f)), reason=sc["reason"], **kw)
        if not sc["reason"]:
            row.update(z_rule=round(sc["z"], 1), **orient_se(g, f, sc, dev, a.groups))
        out["rows"].append(row)
        print(f"{c['case']} {what} movie {i}: {row}", flush=True)
    for i in pick:
        fr = _orient_movie(paths[i], ms)
        one("movie", i, gain, fr)
        for f in fracs:
            k = max(1, int(round(f * len(fr))))
            one("window", i, gain, fr[:k], share=f)
        if other is not None:
            one("control", i, other, fr)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=str)


def cmd_orient(a):
    import celeris as cel
    from celeris import bestmics as bm
    c = json.load(open(a.config))
    root = os.path.abspath(a.root)
    res = json.load(open(os.path.join(root, "gain_bench.json")))
    ms = res["motion_settings"]
    sp = cel.open(c["source_root"])
    rf = _src_refine(sp, c.get("source_refine", "auto"))
    st = sp.store
    smc = sp.job(bm.behind(st, st.job(rf.id))["mc"].id if str(c.get("source_mc", "auto")) == "auto"
                 else int(c["source_mc"]))
    gain_path = c.get("gain", smc.params.get("gain") or "")
    paths = sorted(glob.glob(os.path.join(root, "movies", "*")))
    pick = sorted(set(np.linspace(0, len(paths) - 1, a.n).round().astype(int).tolist()))
    dev = gpu.default()
    gain = pp.read_gain(gain_path)
    recorded = None
    mc_dir = sorted(glob.glob(os.path.join(root, "project", "jobs", "*_motionctf_deposited_gain")))
    if mc_dir:
        recorded = json.load(open(os.path.join(mc_dir[0], "job.json"))).get("params", {}).get("gain_orientation")
    chk = res.get("gain_check") or {}
    out = dict(case=c["case"], entry=c.get("entry"), detector=c.get("detector"), gain_shape=list(gain.shape),
               motionctf_recorded=recorded, gain_check=dict(orientation=chk.get("orientation"), movies=chk.get("movies"),
                                                           match=(chk.get("terms") or {}).get("match")),
               rule=dict(model=pp.GAIN_ORIENT_MODEL, statistic="fixed-pattern drop on held-out frames", orient_z=pp.ORIENT_Z,
                         margin_z=pp.ORIENT_MARGIN_Z, same=pp.ORIENT_SAME, min_pixels=pp.ORIENT_MIN_PIXELS),
               movies=[], windows=[], control=[])
    other = pp.read_gain(a.other_gain) if a.other_gain else None
    if other is not None:
        out["control_gain"] = dict(case=a.other_case, shape=list(other.shape))
    fracs = [float(x) for x in a.windows.split(",") if x.strip()] if a.windows else []

    def rule(g, f):
        sc = pp.orientation_scores(g, f, dev)
        clear = not sc["reason"] and sc["z"] >= pp.ORIENT_Z and sc["margin_z"] >= pp.ORIENT_MARGIN_Z
        return dict(best=sc["scores"][0][0] if sc["scores"] else None, z=round(sc["z"], 1),
                    drop=float(f"{sc['drop']:.4g}"), before=float(f"{sc['before']:.4g}"), reason=sc["reason"],
                    margin_z=round(sc["margin_z"], 1) if math.isfinite(sc["margin_z"]) else "none distinct",
                    runner_up=sc["runner_up"], orientation=sc["scores"][0][0] if clear else pp.GAIN_UNMATCHED)
    for i in pick:
        t0 = time.time()
        fr = pp.read_movie(paths[i], **pp.eer_args(ms))
        fr = fr[None] if fr.ndim == 2 else fr
        lo, hi = pp.frame_window(ms, len(fr))
        fr = fr[lo:hi]
        if ms.get("flip_y"):
            fr = np.ascontiguousarray(fr[:, ::-1])
        t1 = time.time()
        old = flatness_pick(gain, fr, dev)
        t2 = time.time()
        sc = pp.orientation_scores(gain, fr, dev)
        t3 = time.time()
        best = sc["scores"][0] if sc["scores"] else (None, 0.0)      # (an unjudgeable movie: no scores)
        clear = not sc["reason"] and sc["z"] >= pp.ORIENT_Z and sc["margin_z"] >= pp.ORIENT_MARGIN_Z
        out["movies"].append(dict(
            index=int(i), frames=int(len(fr)), shape=list(fr.shape[1:]),
            counts_per_px=round(float(np.mean(fr.sum(0, dtype=np.float64))), 2), flatness=old,
            scores=[dict(orientation=n, score=float(f"{v:.4g}")) for n, v in sc["scores"]],
            z=round(sc["z"], 1), margin_z=round(sc["margin_z"], 1) if math.isfinite(sc["margin_z"]) else "none distinct",
            drop=float(f"{sc['drop']:.4g}"), before=float(f"{sc['before']:.4g}"), reason=sc["reason"],
            leads={k: round(v, 1) for k, v in (sc.get("leads") or {}).items()},
            orientation=best[0] if clear else pp.GAIN_UNMATCHED, runner_up=sc["runner_up"],
            seconds=dict(read=round(t1 - t0, 1), flatness=round(t2 - t1, 1), scores=round(t3 - t2, 1))))
        m = out["movies"][-1]
        print(f"{c['case']} movie {i}: flatness {old['orientation']} (smoother without: {old['smoother_without']}); "
              f"covariance {best[0]} z {m['z']}, next distinct {m['runner_up']}, lead {m['margin_z']} "
              f"-> {m['orientation']} ({m['seconds']})", flush=True)
        for f in fracs:                              # dose sweep: the first share of the frames only
            k = max(1, int(round(f * len(fr))))
            w = dict(index=int(i), share=f, frames=k,
                     counts_per_px=round(float(np.mean(fr[:k].sum(0, dtype=np.float64))), 2), **rule(gain, fr[:k]))
            out["windows"].append(w)
            print(f"  {c['case']} movie {i} first {k} frames ({w['counts_per_px']} e/px): {w}", flush=True)
        if other is not None:                        # (a gain that fits no orientation: best None, unmatched)
            w = dict(index=int(i), **rule(other, fr))
            out["control"].append(w)
            print(f"  {c['case']} movie {i} unrelated gain ({a.other_case}): {w}", flush=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=str)


def cmd_injob(a):
    import celeris as cel
    from celeris import bestmics as bm
    c = json.load(open(a.config))
    root = os.path.abspath(a.root)
    sp = cel.open(c["source_root"])
    rf = _src_refine(sp, c.get("source_refine", "auto"))
    st = sp.store
    smc = sp.job(bm.behind(st, st.job(rf.id))["mc"].id if str(c.get("source_mc", "auto")) == "auto"
                 else int(c["source_mc"]))
    gain = c.get("gain", smc.params.get("gain") or "")
    paths = sorted(glob.glob(os.path.join(root, "movies", "*")))
    pick = [paths[i] for i in sorted(set(np.linspace(0, len(paths) - 1, a.n).round().astype(int).tolist()))]
    work = os.path.abspath(a.work)
    _links(pick, os.path.join(work, "movies"))
    prj = cel.open(os.path.join(work, "project"), create=True)
    imp = _labelled(prj, "Import", "set") or prj.run("Import", settings=dict(movies=os.path.join(work, "movies")),
                                                     inline=True, log=False, label="set")
    mcp = {k: v for k, v in smc.params.items() if k not in MC_KEYS_SKIP(smc.params)}
    t0 = time.time()
    mc = _labelled(prj, "MotionCtf", "deposited_gain") or prj.run(
        "MotionCtf", inputs=dict(movies=imp.id), settings=dict(mcp, gain=gain, figures="none", ctf="none"),
        inline=True, log=False, label="deposited_gain")
    out = dict(case=c["case"], entry=c.get("entry"), movies=len(pick), orientation=mc.params.get("gain_orientation"),
               fixed_pattern=mc.summary.get("fixed_pattern"), seconds=round(time.time() - t0, 1))
    print(json.dumps(out, indent=1, default=str), flush=True)
    with open(os.path.join(work, "injob.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)


def cmd_record3(a):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from public_record import leftovers, public_arguments
    got = [json.load(open(p)) for p in a.results]
    rec = dict(what="benchmark record gain-estimate.md, part 3: the gain's orientation on single movies (the "
                    "earlier flatness test vs the covariance rule: orientation_scores, orient_gain), "
                    "MotionCtf runs with the new rule (injob), cgrp's refinement noise (replicate)",
               date=time.strftime("%Y-%m-%d"), arguments=public_arguments(dict(results=a.results)), code=a.code,
               orient=[r for r in got if "rule" in r and "statistic" in r["rule"]],
               orient_shift_null=[r for r in got if "rule" in r and "shifts" in r["rule"]],   # (second version)
               orient_v1=[r for r in got if "rule" in r and "rows" not in r
                          and not {"shifts", "statistic"} & set(r["rule"])],
               injob=[r for r in got if "fixed_pattern" in r],
               replicate=[r for r in got if "runs" in r],
               orient_se=[r for r in got if "rows" in r])
    if a.update and os.path.exists(a.out):         # results of these cases replace the record's, the rest is kept
        old = json.load(open(a.out))
        for k, v in rec.items():
            if isinstance(v, list) and v:
                new = {r.get("case") for r in v}
                old[k] = [r for r in old.get(k) or [] if r.get("case") not in new] + v
        old["updates"] = (old.get("updates") or []) + [dict(date=rec["date"], code=a.code, arguments=rec["arguments"],
                                                            keys=[k for k, v in rec.items() if isinstance(v, list) and v])]
        rec = old
    for where, v in leftovers(rec):
        print(f"path-like value at {where}: {v}")
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)


# ------------------------------------------------------------------------ replicate: part 3 (refinement noise)
ARM_KEYS = {"deposited gain": "deposited_gain", "no gain": "no_gain", "gain estimate": "gain_estimate",
            "estimate many": "estimate_many"}


def cmd_replicate(a):
    import celeris as cel
    c = json.load(open(a.config))
    root = os.path.abspath(a.root)
    res = json.load(open(os.path.join(root, "gain_bench.json")))
    prj = cel.open(os.path.join(root, "project"))
    arms = [k for k in res["arms"] if k in res.get("arms_results", {})]
    band = tuple(res["band_a"])
    ex = {k: _labelled(prj, "Extract", "ex_" + ARM_KEYS[k]) for k in arms}
    ref = {k: _labelled(prj, "Refine3D", "ref_" + ARM_KEYS[k]) for k in arms}
    parts = {k: ex[k].particles()[["uid", "stem"]] for k in arms}
    stems = sorted(set(parts[arms[0]]["stem"].astype(str)))
    out = dict(case=c["case"], entry=c.get("entry"), band_a=list(band), arms=arms, subsets=a.k, frac=a.frac,
               micrographs=len(stems), original={k: _res(ref[k], band) for k in arms}, runs=[])
    path = a.out

    def save():
        with open(path + ".tmp", "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        os.replace(path + ".tmp", path)

    def refine(k, inp, label):
        j = _labelled(prj, "Refine3D", label)
        if j is None:
            st = {x: ref[k].params[x] for x in ("reference_map", "sym") if x in ref[k].params}
            j = prj.run("Refine3D", inputs=dict(particles=inp), settings=dict(c.get("refine") or {}, **st),
                        inline=True, log=False, label=label)
        return j

    first = arms[0]
    j = refine(first, ex[first].id, "rerun_" + ARM_KEYS[first])
    out["rerun"] = dict(arm=first, **_res(j, band))
    print(f"[replicate] rerun {first}: {out['rerun']}", flush=True)
    save()
    for s in range(1, a.k + 1):
        rng = np.random.default_rng(s)
        keep = set(rng.choice(stems, int(round(a.frac * len(stems))), replace=False).tolist())
        for k in arms:
            p = parts[k]
            uids = p["uid"].to_numpy(np.int64)[p["stem"].astype(str).isin(keep).to_numpy()]
            lab = f"sub{s}_{ARM_KEYS[k]}"
            sel = _labelled(prj, "Select", lab) or prj.job(prj.store.select(ex[k].id, uids, label=lab).id)
            j = refine(k, sel.id, f"rep{s}_{ARM_KEYS[k]}")
            out["runs"].append(dict(subset=s, arm=k, micrographs=len(keep), particles_selected=int(len(uids)),
                                    **_res(j, band)))
            print(f"[replicate] subset {s} {k}: {out['runs'][-1]}", flush=True)
            save()
    save()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    rp = sp.add_parser("replicate")
    rp.add_argument("config")
    rp.add_argument("--root", required=True)
    rp.add_argument("-k", type=int, default=4)
    rp.add_argument("--frac", type=float, default=0.9)
    rp.add_argument("--out", required=True)
    o = sp.add_parser("orient")
    o.add_argument("config")
    o.add_argument("--root", required=True)
    o.add_argument("-n", type=int, default=6)
    o.add_argument("--out", required=True)
    o.add_argument("--windows", default="", help="shares of the frames for a dose sweep, e.g. 0.5,0.25,0.1")
    o.add_argument("--other-gain", default="", help="an unrelated gain file (a control: must be unmatched)")
    o.add_argument("--other-case", default="", help="the control gain's case name (for the record)")
    ose = sp.add_parser("orient-se")
    ose.add_argument("config")
    ose.add_argument("--root", required=True)
    ose.add_argument("-n", type=int, default=6)
    ose.add_argument("--out", required=True)
    ose.add_argument("--groups", type=int, default=8, help="jackknife groups per judged part (frames j mod groups)")
    ose.add_argument("--windows", default="", help="shares of the frames, e.g. 0.5,0.25")
    ose.add_argument("--other-gain", default="", help="an unrelated gain file (a control)")
    ose.add_argument("--other-case", default="", help="the control gain's case name (for the record)")
    ij = sp.add_parser("injob")
    ij.add_argument("config")
    ij.add_argument("--root", required=True)
    ij.add_argument("--work", required=True)
    ij.add_argument("-n", type=int, default=40)
    r3 = sp.add_parser("record3")
    r3.add_argument("out")
    r3.add_argument("results", nargs="+")
    r3.add_argument("--code", default="")
    r3.add_argument("--update", action="store_true", help="replace these cases' results in an existing record")
    vr = sp.add_parser("vsrelion")
    vr.add_argument("config")
    vr.add_argument("--root", required=True)
    vr.add_argument("--out", default="")
    vr.add_argument("--wait-hours", type=float, default=48.0, help="how long to wait for the RELION gains")
    vr.add_argument("--prep-only", action="store_true", help="the selection and the RELION movie lists only (CPU)")
    rv = sp.add_parser("record-vsrelion")
    rv.add_argument("out")
    rv.add_argument("results", nargs="+")
    rv.add_argument("--npz", default="")
    rv.add_argument("--code", default="")
    b2 = sp.add_parser("bench2")
    b2.add_argument("config")
    b2.add_argument("--root", required=True)
    b2.add_argument("--out", default="")
    b2.add_argument("--redo", default="", help="arms (comma-separated) whose jobs are made again (labels + _v2)")
    bn = sp.add_parser("bench")
    bn.add_argument("config")
    bn.add_argument("--root", required=True)
    bn.add_argument("--out", default="")
    r2 = sp.add_parser("record2")
    r2.add_argument("out")
    r2.add_argument("results", nargs="+")
    r2.add_argument("--npz", default="")
    r2.add_argument("--code", default="")
    r2.add_argument("--update", action="store_true", help="replace these cases in an existing record (and npz)")
    rc = sp.add_parser("record")
    rc.add_argument("out")
    rc.add_argument("results", nargs="+")
    rc.add_argument("--npz", default="")
    rc.add_argument("--code", default="", help="the commit the runs used (they ran on another machine)")
    c = sp.add_parser("check")
    c.add_argument("movies")
    c.add_argument("--gain", default="")
    c.add_argument("--bin", type=float, default=1.0)
    c.add_argument("-n", type=int, default=64)
    c.add_argument("--flip", action="store_true")
    c.add_argument("--estimate", default="")
    r = sp.add_parser("regain")
    r.add_argument("movies")
    r.add_argument("--gain", required=True)
    r.add_argument("--bin", type=float, default=1.0)
    r.add_argument("--flip", action="store_true")
    r.add_argument("--mix", type=float, default=1.0)
    r.add_argument("--at", type=float, default=0.5)
    m = sp.add_parser("arms")
    m.add_argument("root")
    m.add_argument("movies")
    m.add_argument("--gain", required=True)
    m.add_argument("--apix", type=float, required=True)
    m.add_argument("--dose", type=float, required=True)
    m.add_argument("--bin", type=float, default=1.0)
    m.add_argument("--kv", type=float, default=300.0)
    m.add_argument("--cs", type=float, default=2.7)
    m.add_argument("--flip", action="store_true")
    m.add_argument("--diameter", type=float, required=True)
    m.add_argument("--particle", type=float, required=True)
    m.add_argument("--ref", required=True)
    m.add_argument("--sym", default="C1")
    m.add_argument("--refine", action="store_true", help="also a Refine3D of each arm from --ref")
    a = ap.parse_args()
    dict(injob=cmd_injob, replicate=cmd_replicate, orient=cmd_orient, **{"orient-se": cmd_orient_se, "record-vsrelion": cmd_record_vsrelion}, vsrelion=cmd_vsrelion, record3=cmd_record3, check=cmd_check, regain=cmd_regain, arms=cmd_arms, bench=cmd_bench, bench2=cmd_bench2, record=cmd_record, record2=cmd_record2)[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

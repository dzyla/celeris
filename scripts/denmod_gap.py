# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Why Phenix resolve_cryo_em scores above DensityModify against independent models, and arms that test the causes:
one scoring pass over development cases for any set of DensityModify arms and Phenix output directories.

    python scripts/denmod_gap.py --config cases.json --arms arms.json --record gap.json [--only ID] [--q]

cases.json (private, never in the repo): {"cases": [{"id": "e6_01", "half1": .., "half2": .., "model": <model in the
map frame>, "reported_a": 3.05, "phenix": {"rep": <rcm_0 dir>, "meas": .., ...}, "independent": true}]}.
arms.json: [{"name": "base"}, {"name": "x", "settings": {"filter_power": 0.5, ...}}, ...] (DensityModifySettings
fields; unknown names refused).

Per case: masks.auto_mask(h1, h2) (the job's mask "auto"); res = the input halves' corrected masked FSC 0.143 there
(density_modify's resolution_input_a). Every map is scored by denmod_vs_phenix.Scorer (model mask 3 A + 3 A edge,
solvent level removed): mean map-model FSC over res .. res - 0.6 A (M1 of E6), over 6 A .. res, over res + 0.6 .. res,
and over res .. max(res - 0.6, d_phenix) per Phenix arm (shells both reach). Per-shell curves kept. Celeris arms: the
unsharpened average of the modified halves ("full"); Phenix: denmod_map.ccp4 put back by its header start.
Diagnosis rows (not pre-registered): --amp, the input and every Phenix map put on one per-shell amplitude profile
(the model map's, in the model mask, zero past res - 0.6 A; M1 then differs only by phases / local content); each Phenix arm's denmod half maps, if written, as
FSC(P_i, A_j) / FSC(A_i, A_j) per shell in the auto mask beside Celeris's FSC(U_i, A_j) / FSC(A_i, A_j) (how much
each method's modified half gains on the other, untouched half). --q: per-residue Q (modelval.q_scores) of the
delivered maps (Celeris "map", the input through Sharpen's filter, Phenix denmod_map).
GPU through the ledger (eval_gpu.held_gpu); the record through public_record.public_arguments.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from celeris import denmod, modelval  # noqa: E402


def bands(fsc, box_a, res, dphx=None):
    from denmod_eval import band_mean
    out = dict(band=band_mean(fsc, box_a, res, res - 0.6), b6=band_mean(fsc, box_a, 6.0, res),
               pre=band_mean(fsc, box_a, res + 0.6, res))
    for k, d in (dphx or {}).items():
        if d:
            out[f"common_{k}"] = band_mean(fsc, box_a, res, max(res - 0.6, d))
    return {k: round(v, 4) for k, v in out.items()}


def cv_gain(p1, p2, a1, a2, m):
    """FSC(P1, A2) and FSC(P2, A1) over FSC(A1, A2) per shell (masked, corrected), the mean of the two."""
    f12 = denmod._fsc(a1, a2, m)
    g = 0.5 * (denmod._fsc(p1, a2, m) + denmod._fsc(p2, a1, m))
    return g.cpu().numpy(), f12.cpu().numpy()


def run_case(c, arms, args, dev, log):
    from celeris.masks import auto_mask
    from celeris.maputil import read_mrc
    from denmod_eval import _read_into
    from denmod_independent import amplitude_matched, q_residues
    from denmod_vs_phenix import Scorer, phenix_dmin
    h1, apix = read_mrc(c["half1"])
    h2, _ = read_mrc(c["half2"])
    n = h1.shape[0]
    box_a = n * apix
    T = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)  # noqa: E731
    mask, _ = auto_mask(h1, h2, apix)
    a1, a2, mt = T(h1), T(h2), T(mask)
    model = modelval.read_model(c["model"])
    sc = Scorer(model, n, apix, dev)
    out = dict(id=c["id"], box=n, apix=round(apix, 4), independent=bool(c.get("independent")), arms={},
               phenix={})
    phx = {}
    for lab, d in (c.get("phenix") or {}).items():
        p = os.path.join(d, "denmod_map.ccp4")
        if not os.path.exists(p):
            continue
        dm, secs = phenix_dmin(os.path.join(d, "..", "run.log"))
        if dm is None:
            dm, secs = phenix_dmin(os.path.join(d, "run.log"))
        phx[lab] = dict(dir=d, dm=dm, seconds=secs)
    dphx = {k: v["dm"] for k, v in phx.items()}
    res = None
    curves = {}
    delivered = {}
    amp_maps = {}
    mass_kda = None
    for arm in arms:
        kw = dict(arm.get("settings", {}))
        if kw.get("protein_mass_kda") == -1:        # from the scoring model's residues (what a sequence gives)
            if mass_kda is None:
                from celeris import modelgeom as mg
                mass_kda = 0.110 * len(mg.residues(modelval.one_conformer(model))["start"])
            kw["protein_mass_kda"] = mass_kda
        s = denmod.DensityModifySettings(**kw)
        t0 = time.perf_counter()
        r = denmod.density_modify(h1, h2, mask, apix, s, dev=dev, log=lambda *x: None)
        secs = time.perf_counter() - t0
        if res is None:
            res = float(r["resolution_input_a"])
            out.update(res=round(res, 3), mask_fraction=round(float(mask.mean()), 4))
            fin, _ = sc.overall(T(0.5 * (h1 + h2)))
            curves["input"] = fin
            out["input"] = bands(fin, box_a, res, dphx)
            delivered["input"] = T(r["map_input"])
        f, cone = sc.overall(T(r["full"]))
        curves[arm["name"]] = f
        g, f12 = cv_gain(T(r["half1"]), T(r["half2"]), a1, a2, mt)
        e = bands(f, box_a, res, dphx)
        e.update(cv_a=round(float(r["resolution_a"]), 3), seconds=round(secs, 2),
                 cone_band=round(float(np.nanmean(cone[int(np.ceil(box_a / res)):int(box_a / (res - 0.6)) + 1])), 4))
        e["curve"] = [round(float(x), 4) for x in f[: int(box_a / max(res - 1.2, 2 * apix)) + 2]]
        e["cv_ratio"] = [round(float(x), 4) for x in (g / np.where(np.abs(f12) > 1e-3, f12, np.nan))
                         [: int(box_a / max(res - 1.2, 2 * apix)) + 2]]
        cvb = bands(g, box_a, res, None)            # each modified half against the other untouched half: the
        e["cv_num"] = dict(band=cvb["band"], b6=cvb["b6"], pre=cvb["pre"])   # selection statistic (no model)
        out["arms"][arm["name"]] = e
        if args.amp:
            amp_maps[arm["name"]] = T(r["full"])
            amp_maps[arm["name"] + "_map"] = T(r["map"])
        if arm.get("q") and args.q:
            delivered[arm["name"]] = T(r["map"])
            if args.q_same:                 # the modified average through the input's own Sharpen filter (E6 diagnosis)
                from denmod_independent import same_filter
                delivered[arm["name"] + "_same"] = same_filter(T(r["full"]), r, n, apix, dev)
            if args.q_full:                 # map_unsharpened as written (what a model builder may sharpen itself)
                delivered[arm["name"] + "_full"] = T(r["full"])
        log(f"[{c['id']}] {arm['name']:24s} band {e['band']:.4f} (input {out['input']['band']:.4f}) 6-res "
            f"{e['b6']:.4f} cv {e['cv_a']:.2f} A {secs:.1f} s")
        del r
    out["input_curve"] = [round(float(x), 4) for x in curves["input"][: int(box_a / max(res - 1.2, 2 * apix)) + 2]]
    for lab, p in phx.items():
        v = T(_read_into(os.path.join(p["dir"], "denmod_map.ccp4"), n))
        f, cone = sc.overall(v)
        e = bands(f, box_a, res, dphx)
        e.update(dm=p["dm"], seconds=p["seconds"])
        e["curve"] = [round(float(x), 4) for x in f[: int(box_a / max(res - 1.2, 2 * apix)) + 2]]
        hp = [os.path.join(p["dir"], f"denmod_half_map_{i}.ccp4") for i in (1, 2)]
        if all(os.path.exists(x) for x in hp):
            g, f12 = cv_gain(T(_read_into(hp[0], n)), T(_read_into(hp[1], n)), a1, a2, mt)
            e["cv_ratio"] = [round(float(x), 4) for x in (g / np.where(np.abs(f12) > 1e-3, f12, np.nan))
                             [: int(box_a / max(res - 1.2, 2 * apix)) + 2]]
        out["phenix"][lab] = e
        if args.q:
            delivered[f"phenix_{lab}"] = v
        log(f"[{c['id']}] phenix {lab:17s} band {e['band']:.4f} 6-res {e['b6']:.4f} dm {p['dm']}")
    if args.amp:
        # (b) one common amplitude: every map on the input average's per-shell amplitude in the model mask, cut at
        # res - 0.6 A: what is left are phases / local content
        tgt = sc.mm
        amp = {}
        for k, v in [("input", T(0.5 * (h1 + h2)))] + list(amp_maps.items()) + [
                (f"phenix_{lab}", T(_read_into(os.path.join(p["dir"], "denmod_map.ccp4"), n))) for lab, p in phx.items()]:
            fa, _ = sc.overall(amplitude_matched(v, tgt, sc.mask, apix, res - 0.6))
            bb = bands(fa, box_a, res, dphx)
            amp[k] = dict(band=bb["band"], b6=bb["b6"])
        out["amplitude_matched_band"] = amp
    if args.q and delivered and args.q_amp:     # every delivered map on the model map's amplitude (E6 secondary)
        for k in list(delivered):
            delivered[k + "_amp"] = amplitude_matched(delivered[k], sc.mm, sc.mask, apix, res - 0.6)
    if args.q and delivered:
        qs = {k: q_residues(v, model, apix) for k, v in delivered.items()}
        out["q"] = {k: round(float(np.nanmean(v)), 4) for k, v in qs.items()}
        out["q_frac_down_005"] = {k: round(float(np.nanmean((v - qs["input"])[np.isfinite(v - qs["input"])]
                                                               < -0.05)), 4) for k, v in qs.items()}
        log(f"[{c['id']}] Q " + " ".join(f"{k} {v:.4f}" for k, v in out["q"].items()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--record", default="")
    ap.add_argument("--only", action="append", default=[])
    ap.add_argument("--q", action="store_true", help="per-residue Q of the delivered maps (arms with \"q\": true)")
    ap.add_argument("--q-amp", action="store_true", help="--q also on every delivered map amplitude-matched")
    ap.add_argument("--q-full", action="store_true", help="--q also on each arm's map_unsharpened")
    ap.add_argument("--q-same", action="store_true", help="--q also on each arm's average through the input's filter")
    ap.add_argument("--amp", action="store_true", help="(b) every map on one amplitude profile")
    a = ap.parse_args(argv)
    cases = json.load(open(a.config))["cases"]
    if a.only:
        cases = [c for c in cases if c["id"] in a.only]
    arms = json.load(open(a.arms))
    for arm in arms:                                            # refuse unknown settings before any run
        denmod.DensityModifySettings(**arm.get("settings", {}))
    from celeris import gpu
    from eval_gpu import held_gpu
    t0 = time.perf_counter()
    results = []
    with held_gpu("density modification gap diagnosis") as dev:
        for c in cases:
            try:
                results.append(run_case(c, arms, a, dev, print))
            except Exception as ex:                              # reported, never silent
                import traceback
                traceback.print_exc()
                results.append(dict(id=c["id"], failed=f"{type(ex).__name__}: {ex}"))
            gpu.empty_cache() if gpu.is_gpu(dev) else None
    if a.record:
        from public_record import public_arguments
        rec = dict(arguments=public_arguments(a), arms=arms, torch=torch.__version__,
                   device=gpu.name(torch.device(dev).index or 0) if gpu.is_gpu(dev) else "cpu",
                   seconds=round(time.perf_counter() - t0, 1), cases=results)
        with open(a.record, "w") as f:
            json.dump(rec, f, indent=1)
    return 1 if any("failed" in r for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())

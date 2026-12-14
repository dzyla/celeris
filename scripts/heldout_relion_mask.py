# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""E1 addendum: RELION 5 Refine3D with a solvent mask, and with a solvent mask and Blush, on the nine E1 sets
(protocol: records/benchmarks/heldout-refine-relion-mask.md; E1: records/benchmarks/heldout-refine.md).

    python scripts/heldout_relion_mask.py setup --e1 E1_ROOT        # ROOT: links to E1's prep/ and data/, E1 rows copied
    python scripts/heldout_relion_mask.py mask SET                  # MaskCreate from E1's RELION seed 1 map + checks
    python scripts/heldout_relion_mask.py refine SET SEED --arm mask|blush
    python scripts/heldout_relion_mask.py score SET                 # E1's scorer (heldout_refine.py score, E1 mask basis)
    python scripts/heldout_relion_mask.py table RECORD.json [--md OUT.md]
    python scripts/heldout_relion_mask.py record OUT.json

Environment as heldout_refine.py: HELDOUT_ROOT (this study's own folder), HELDOUT_RELION_ENV (RELION 5's environment
script). Every input (particles.star, start.mrc, the deposited model) is E1's, read through links; E1's folders are only
read. The arms run E1's RELION command (heldout_refine.RELION_CMD: same particles, start map, --ini_high 30
--firstiter_cc, sampling, diameter, symmetry, two GPUs, the same pre-read rule) plus `--solvent_mask mask.mrc
--solvent_correct_fsc` ("RELION mask") and plus `--blush` ("RELION mask Blush"); then relion_postprocess with the same
mask.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import heldout_refine as H  # noqa: E402

ROOT = H.ROOT
ARMS = {"mask": ("RELION mask", " --solvent_mask mask.mrc --solvent_correct_fsc"),
        "blush": ("RELION mask Blush", " --solvent_mask mask.mrc --solvent_correct_fsc --blush")}
# RELION 5 tutorial MaskCreate (job020 on Refine3D/job019): --lowpass 15 --ini_threshold 0.01 --extend_inimask 3
# --width_soft_edge 8; 0.01 is 0.3393 of that map's 15 A low-pass maximum (0.02947; relion-compare.md)
MASK_SHARE = 0.3393
MASK_ARGS = "--lowpass 15 --extend_inimask 3 --width_soft_edge 8"
COVER_MIN = 0.99            # share of the docked model's atoms inside the mask (>= 0.5) a mask must hold
LOWER = 0.8                 # threshold factor per step when it does not (at most MAX_STEPS steps)
MAX_STEPS = 5


def env_cmd(cmd):
    return (f"source {H.RELION_ENV} && " if H.RELION_ENV else "") + cmd


def setup(a):
    """This study's folder: prep/ and data/ link to E1's (read only), E1's rows copied once (the scorer reads them)."""
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    for d in ("prep", "data"):
        p = os.path.join(ROOT, d)
        if not os.path.exists(p):
            os.symlink(os.path.join(a.e1, d), p)
    rows = os.path.join(ROOT, "rows.jsonl")
    if not os.path.exists(rows):
        shutil.copy(os.path.join(a.e1, "rows.jsonl"), rows)
        H.row(dict(step="setup", e1_rows=sum(1 for _ in open(os.path.join(a.e1, "rows.jsonl")))))


def lowpass_max(v, apix, res_a=15.0):
    """Maximum of a map low-passed at res_a (hard sphere in Fourier space; scripts/relion_compare.lowpass_max)."""
    import numpy as np
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*[np.fft.fftfreq(n) for n in v.shape], indexing="ij"))) / apix
    return float(np.fft.ifftn(np.fft.fftn(v) * (k <= 1.0 / res_a)).real.max())


def _e1_relion(set_, seed):
    r = [x for x in H.rows(set=set_, program="RELION", seed=seed, status="finished") if x.get("h1")]
    if not r:
        raise SystemExit(f"{set_}: no finished E1 RELION seed {seed}")
    return r[-1]


def mask(a):
    """MaskCreate on E1's RELION seed 1 refinement (run_class001.mrc): lowpass 15 A, initial threshold = MASK_SHARE x
    the map's 15 A low-pass maximum, extend 3 px, soft edge 8 px. Check: the deposited model docked into the same map
    (Celeris FitModel's search, both hands) must have >= COVER_MIN of its atoms inside the mask (>= 0.5); if not, the
    threshold is lowered by LOWER per step (at most MAX_STEPS). Then relion_postprocess of E1's three default RELION
    maps with the mask."""
    import numpy as np
    from celeris.maputil import read_mrc
    from celeris import modelval as mv, modelfit as mf, voltools as vt
    if H.rows(set=a.set, step="relion_mask", status="finished") and not a.again:
        H.log("done already", a.set)
        return
    s = H.sets()[a.set]
    first = os.path.join(os.path.dirname(_e1_relion(a.set, 1)["h1"]), "run_class001.mrc")
    d = os.path.join(ROOT, "mask", a.set)
    os.makedirs(d, exist_ok=True)
    v, apix = read_mrc(first)
    v = np.asarray(v, np.float32)
    lp = lowpass_max(v, apix)
    t0 = time.time()
    model = mv.read_model(os.path.join(ROOT, "data", a.set, f"{s['pdb'].lower()}.cif"))
    fit = mf.fit_model(model, v, apix, 6.0, sym=s["sym"], check_hand=True, log=lambda *x, **k: None)
    xyz = np.asarray(fit["model"].xyz, np.float64)
    fit_s = time.time() - t0
    n = v.shape[0]
    ijk = np.clip(np.rint(xyz / apix).astype(int), 0, n - 1)          # x y z (A) -> voxel; maps are (z, y, x)
    sd = float(v.std())
    at_atoms = float(v[ijk[:, 2], ijk[:, 1], ijk[:, 0]].mean()) / sd if not fit["hand_flipped"] else None
    thr = MASK_SHARE * lp
    tries = []
    for step in range(MAX_STEPS + 1):
        out = os.path.join(d, f"mask_step{step}.mrc")
        H.sh(env_cmd(f"relion_mask_create --i {first} --o {out} {MASK_ARGS} --ini_threshold {thr:.6g} --j 8"))
        m, _ = read_mrc(out)
        m = np.asarray(m, np.float32)
        mm = np.ascontiguousarray(vt.flip_hand(m)) if fit["hand_flipped"] else m     # the model sits in the mirrored map
        cover = float((mm[ijk[:, 2], ijk[:, 1], ijk[:, 0]] >= 0.5).mean())
        tries.append(dict(step=step, threshold=round(thr, 6), coverage=round(cover, 4),
                          volume_nm3=round(float(m.sum()) * apix ** 3 / 1e3, 1),
                          volume_above_half_nm3=round(float((m >= 0.5).sum()) * apix ** 3 / 1e3, 1)))
        H.log(a.set, tries[-1])
        if cover >= COVER_MIN:
            break
        thr *= LOWER
    ok = tries[-1]["coverage"] >= COVER_MIN
    shutil.copy(out, os.path.join(d, "mask.mrc"))
    # the E1 common scoring mask's volume beside it (csbench_score, E1 record), for the record only
    pp = {}
    for seed in (1, 2, 3):
        r = _e1_relion(a.set, seed)
        pp[str(seed)] = {k: v_ for k, v_ in H.postprocess(r["h1"], r["h2"], os.path.join(d, "mask.mrc"), round(apix, 5),
                                                           os.path.join(d, f"pp_default_s{seed}")).items()
                         if k != "command"}
    H.row(dict(set=a.set, step="relion_mask", status="finished" if ok else "failed", source="E1 RELION seed 1 map",
               rule=f"relion_mask_create {MASK_ARGS} --ini_threshold {MASK_SHARE} x 15 A low-pass maximum",
               lowpass_max=round(lp, 6), share=MASK_SHARE, tries=tries, threshold=tries[-1]["threshold"],
               coverage=tries[-1]["coverage"], volume_nm3=tries[-1]["volume_nm3"],
               volume_above_half_nm3=tries[-1]["volume_above_half_nm3"], fit_cc=round(float(fit["cc"]), 4),
               fit_hand_flipped=bool(fit["hand_flipped"]), fit_s=round(fit_s, 1),
               map_at_atoms_sd=None if at_atoms is None else round(at_atoms, 2), atoms=int(len(xyz)),
               postprocess_default=pp, mask=os.path.join(d, "mask.mrc")))


def refine(a):
    prog, extra = ARMS[a.arm]
    s = H.sets()[a.set]
    if H.rows(set=a.set, program=prog, seed=a.seed, status="finished"):
        H.log("done already", a.set, prog, a.seed)
        return
    mk = [r for r in H.rows(set=a.set, step="relion_mask", status="finished")]
    if not mk:
        raise SystemExit(f"{a.set}: no mask (run mask first)")
    d = os.path.join(ROOT, f"relion_{a.arm}", a.set, f"s{a.seed}")
    rd = os.path.join(d, "Refine3D")
    if os.path.exists(rd):
        shutil.rmtree(rd)
    os.makedirs(rd, exist_ok=True)
    pdir = os.path.join(ROOT, "prep", a.set)
    for f, src in (("particles.star", os.path.join(pdir, "particles.star")), ("start.mrc", os.path.join(pdir, "start.mrc")),
                   ("mask.mrc", mk[-1]["mask"])):
        if not os.path.exists(os.path.join(d, f)):
            os.symlink(src, os.path.join(d, f))
    info = H.prep_info(a.set)
    gb = info["particles"] * info["box"] ** 2 * 4 / 1e9
    # E1's rule (pre-read up to 16 GB, else the node's scratch disk); --read scratch: always the scratch disk (a host
    # with a memory cap; amendment 2)
    pre = gb <= H.PREREAD_MAX_GB and a.read != "scratch"
    read = "--preread_images" if pre else f"--scratch_dir {os.environ.get('TMPDIR', '/tmp')}"
    cmd = H.RELION_CMD.format(mpirun="mpirun --oversubscribe", bin=(H.RELION.rstrip("/") + "/") if H.RELION else "",
                              diam=int(round(info["diameter_a"])), sym=s["sym"], seed=a.seed, read=read,
                              gpu="0:1" if a.gpus == 2 else "0") + extra
    t0 = time.time()
    status = "finished"
    try:
        H.sh(env_cmd(cmd), cwd=d, out=os.path.join(rd, "stdout.txt"))
    except SystemExit as e:
        status = "failed"
        H.log(e)
    wall = time.time() - t0
    h1 = os.path.join(rd, "run_half1_class001_unfil.mrc")
    ok = status == "finished" and os.path.exists(h1) and os.path.getsize(h1) > 0
    final, masked, it_res, blush_it = None, None, [], 0
    out_txt = os.path.join(rd, "run.out") if os.path.exists(os.path.join(rd, "run.out")) else os.path.join(rd, "stdout.txt")
    try:
        for line in open(out_txt, errors="replace"):
            if "Final resolution (without masking) is:" in line:
                final = float(line.split(":")[-1])
            if "Final resolution (already with masking) is:" in line:
                masked = float(line.split(":")[-1])
            if "Auto-refine: Resolution=" in line:
                it_res.append(float(re.findall(r"Resolution= *([0-9.]+)", line)[0]))
            if "with Blush regularization" in line:
                blush_it += 1
    except Exception:
        pass
    devices = sorted({m_ for f in glob.glob(os.path.join(rd, "**", "*.log"), recursive=True)
                      for m_ in re.findall(r"Selected device: (\S+)", open(f, errors="replace").read())})
    pp = None
    if ok:
        pp = H.postprocess(h1, h1.replace("half1", "half2"), os.path.join(d, "mask.mrc"), round(info["apix"], 5),
                           os.path.join(d, "PostProcess"))
        pp.pop("command", None)
    ver = H.sh(env_cmd(f"{(H.RELION.rstrip('/') + '/') if H.RELION else ''}relion_refine --version 2>&1 | head -1"))
    H.row(dict(set=a.set, program=prog, seed=a.seed, status="finished" if ok else "failed", wall_s=round(wall, 1),
               command=cmd, gpus_used=a.gpus, read="preread" if pre else "scratch", site=a.site,
               relion_build=os.environ.get("HELDOUT_RELION_BUILD", "cluster build"), error=H._relion_error(rd) if not ok else None, relion_version=ver.strip(),
               relion_own_final_a=final, relion_own_masked_a=masked, iteration_resolution_a=it_res,
               blush_iterations=blush_it, blush_devices=devices, postprocess_own_mask=pp,
               h1=h1 if ok else None, h2=h1.replace("half1", "half2") if ok else None, host=os.uname().nodename,
               gpus=H.gpu_info(), lsf_job=os.environ.get("LSB_JOBID")))


def score(a):
    a.again = True
    H.score(a)


# ----------------------------------------------------------------------------------------------------------- table
PROGS = ("Celeris", "RELION", "RELION mask", "RELION mask Blush", "cryoSPARC")
SHOWN = PROGS + ("Celeris main",)   # E1's after-tag extra arm (10309 only): tabled, never read
NOT_READ = {("cnga1", "cryoSPARC"): "inputs not equal (E1 amendment 8)"}
PAIRS = [("Celeris", "RELION"), ("Celeris", "RELION mask"), ("Celeris", "RELION mask Blush"),
         ("Celeris", "RELION best configured"), ("cryoSPARC", "RELION"), ("cryoSPARC", "RELION mask"),
         ("cryoSPARC", "RELION mask Blush"), ("cryoSPARC", "RELION best configured"),
         ("RELION mask", "RELION"), ("RELION mask Blush", "RELION"), ("RELION mask Blush", "RELION mask")]


def _per_set(sc, rows, key):
    per = {}
    for name, m in sc["maps"].items():
        prog, seed = name.rsplit(" seed ", 1)
        if prog not in SHOWN:
            continue
        do = m.get("dock_once") or {}
        pp = m.get("relion_postprocess") or {}
        r = [x for x in rows if x.get("set") == key and x.get("program") == prog and int(x.get("seed") or 0) == int(seed)]
        per.setdefault(prog, []).append(dict(
            seed=int(seed), b1c=do.get("map_model_band_mean_common_mask"), b1p=m.get("map_model_band_mean_common_mask"),
            b1m=do.get("map_model_band_mean"), b2c=do.get("map_model_band2_mean_common_mask"),
            mm05=do.get("map_model_masked_05_a"), res=pp.get("relion_postprocess_res_a"),
            own=((r[-1].get("postprocess_own_mask") or {}).get("relion_postprocess_res_a") if r else None),
            wall=(r[-1].get("job_seconds") or r[-1].get("wall_s")) if r else None))
    for p in per:
        per[p].sort(key=lambda x: x["seed"])
    return per


def _spread(xs, k="b1c"):
    v = [x[k] for x in xs if x[k] is not None]
    return round(max(v) - min(v), 4) if v else None


def _med(xs, k="b1c"):
    v = [x[k] for x in xs if x[k] is not None]
    return st.median(v) if v else None


def _verdict(P, Q, p, q):
    """Frozen E1 rule (worst seed above the other's best, under both placements) and the same with the effect-size
    floor F = 2 x max(seed spread of p, seed spread of q) (band 1, docked once): 'ahead' also needs both median
    differences (docked once, per map) >= F."""
    out = {}
    for k in ("b1c", "b1p"):
        vp = [x[k] for x in P if x[k] is not None]
        vq = [x[k] for x in Q if x[k] is not None]
        if len(vp) < 3 or len(vq) < 3:
            return None
        out[k] = (f"{p} ahead" if min(vp) > max(vq) else f"{q} ahead" if min(vq) > max(vp) else "within the spread",
                  round(st.median(vp) - st.median(vq), 4))
    frozen = out["b1c"][0] if out["b1c"][0] == out["b1p"][0] else "within the spread"
    floor = round(2 * max(_spread(P), _spread(Q)), 4)
    big = abs(out["b1c"][1]) >= floor and abs(out["b1p"][1]) >= floor and floor >= 0
    with_floor = frozen if (frozen == "within the spread" or big) else "within the floor"
    return dict(frozen=frozen, with_floor=with_floor, floor=floor, median_diff=out["b1c"][1],
                median_diff_per_map=out["b1p"][1])


def table(a):
    rec = json.load(open(a.record))
    sets = {s["key"]: s for s in rec["sets"]["sets"]}
    rows = [r for r in rec["rows"] if r.get("program") and r.get("status") == "finished" and not r.get("superseded")]
    L, summary = [], {}

    def fmt(v, f=".3f"):
        return "-" if v is None else format(v, f)
    for key in [s["key"] for s in rec["sets"]["sets"] if s["key"] in rec["scores"]]:
        s, per = sets[key], _per_set(rec["scores"][key], rows, key)
        conf = [p for p in ("RELION mask", "RELION mask Blush") if p in per and len(per[p]) == 3]
        best = max(conf, key=lambda p: _med(per[p])) if conf else None
        if best:
            per_best = per[best]
        L.append(f"\n### {s['empiar']} {s['name']} ({s['sym']}; band 1 {s['band'][0]}-{s['band'][1]} A)\n")
        L.append("| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | "
                 "Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | "
                 "Time per run (s) |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for p in SHOWN:
            if p not in per:
                continue
            xs = per[p]
            label = "Celeris main (after the tag, not the frozen arm; not read)" if p == "Celeris main" else p
            L.append(f"| {label} | {' / '.join(fmt(x['b1c']) for x in xs)} | {fmt(_med(xs))} | {fmt(_spread(xs))} | "
                     f"{' / '.join(fmt(x['b1p']) for x in xs)} | {' / '.join(fmt(x['b2c']) for x in xs)} | "
                     f"{' / '.join(fmt(x['mm05'], '.2f') for x in xs)} | {' / '.join(fmt(x['res'], '.2f') for x in xs)} | "
                     f"{' / '.join(fmt(x['own'], '.2f') for x in xs)} | {' / '.join(fmt(x['wall'], '.0f') for x in xs)} |")
        ver = {}
        for p, q in PAIRS:
            P = per.get(p)
            Q = per_best if q == "RELION best configured" and best else per.get(q)
            if not P or not Q:
                continue
            if NOT_READ.get((key, p)) or NOT_READ.get((key, q)):
                ver[f"{p} vs {q}"] = dict(frozen="not read", with_floor="not read")
                continue
            v = _verdict(P, Q, p, q if q != "RELION best configured" else "RELION")
            if v:
                if q == "RELION best configured":
                    v = {k: (x.replace("RELION ahead", "RELION best configured ahead") if isinstance(x, str) else x)
                         for k, x in v.items()}
                    v["best"] = best
                ver[f"{p} vs {q}"] = v
        summary[key] = dict(medians={p: _med(per[p]) for p in per}, spreads={p: _spread(per[p]) for p in per},
                            best_configured=best, pairs=ver)
        L.append("\nReading: " + "; ".join(
            f"{k}: {v['frozen']} / with floor {v['with_floor']}" + (
                f" (median difference {v['median_diff']:+.3f} once, {v['median_diff_per_map']:+.3f} per map, floor "
                f"{v['floor']:.3f})" if v.get("median_diff") is not None else "") for k, v in ver.items()))
        if best:
            L.append(f"\nBest configured RELION arm on this set (higher median): {best}.")
    tally = {}
    for key, v in summary.items():
        for pair, d in v["pairs"].items():
            for rule in ("frozen", "with_floor"):
                t = tally.setdefault(pair, {}).setdefault(rule, {})
                t[d[rule]] = t.get(d[rule], 0) + 1
    L.append("\n### Across sets\n")
    for pair, t in tally.items():
        L.append(f"- {pair}: frozen rule " + ", ".join(f"{k} {n}" for k, n in sorted(t["frozen"].items())) +
                 "; with the floor " + ", ".join(f"{k} {n}" for k, n in sorted(t["with_floor"].items())))
    if a.md:
        open(a.md, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    json.dump(dict(summary=summary, tally=tally), open(a.record.replace(".json", "_summary.json"), "w"), indent=1)


# ---------------------------------------------------------------------------------------------------------- record
def record(a):
    """This study's rows (masks, the two arms; E1's copied rows left out) and every set's scores (all maps of the
    rescoring, E1's protocol maps included), no paths, hosts or GPU UUIDs."""
    out = dict(what="E1 addendum: RELION 5 Refine3D with a solvent mask, and with a solvent mask and Blush",
               protocol="records/benchmarks/heldout-refine-relion-mask.md",
               e1="records/benchmarks/heldout-refine.md", made_by="scripts/heldout_relion_mask.py (record)",
               sets=json.load(open(H.SETS_FILE)), rows=[], scores={})
    e1_programs = {"Celeris", "RELION", "cryoSPARC", "Celeris main"}
    seen_setup = False
    for l in open(os.path.join(ROOT, "rows.jsonl")):
        try:
            r = json.loads(l)
        except ValueError:
            continue
        if r.get("step") == "setup":
            seen_setup = True
            continue
        if not seen_setup:
            if r.get("program") in e1_programs and r.get("status") == "finished" and not r.get("superseded"):
                # E1's rows the scores need for times (public fields only)
                out["rows"].append({k: r.get(k) for k in ("set", "program", "seed", "status", "wall_s", "job_seconds")
                                    if r.get(k) is not None})
            continue
        r = {k: v for k, v in r.items() if k not in ("h1", "h2", "mask", "lsf_job")}
        for k in ("host", "node", "hostname"):
            if r.get(k):
                r[k] = "workstation" if r.get("site") == "workstation" else "cluster node"
        if r.get("card"):                   # the run's own card (a workstation run: nvidia-smi lists every card)
            r.pop("gpus", None)
            r["gpu"] = r.pop("card")
        elif r.get("gpu") or r.get("gpus"):
            r["gpu"] = H._card(r.pop("gpus", None) or r.get("gpu"))
        r.setdefault("site", "cluster")
        out["rows"].append({k: H._public_value(v) for k, v in r.items()})
    for f in sorted(glob.glob(os.path.join(ROOT, "score", "*", "score.json"))):
        name = os.path.basename(os.path.dirname(f))
        sc = json.load(open(f))
        cs = json.load(open(os.path.join(ROOT, sc["csbench"])))
        per = {}
        for nm, m in cs["maps"].items():
            keep = {k: v for k, v in m.items() if not isinstance(v, (list, dict)) or k in ("dock_once",)}
            keep["relion_postprocess"] = {k: v for k, v in sc["postprocess"].get(nm, {}).items() if k != "command"}
            per[nm] = keep
        out["scores"][name] = dict(maps=per, mask=cs.get("mask"), dock_once=cs.get("dock_once"), mask_from=cs.get("mask_from"),
                                   scorer=sc.get("scorer"), scored_at=sc.get("scored_at"))
    txt = json.dumps(out, indent=1, default=str).replace(ROOT, "<run dir>")
    txt = re.sub(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", "GPU", txt)
    for nm in filter(None, os.environ.get("HELDOUT_PRIVATE_NAMES", "").split(",")):
        txt = re.sub(re.escape(nm.strip()) + r"\w*", "cluster node", txt)
    from public_record import leftovers
    left = [(w, v) for w, v in leftovers(json.loads(txt)) if not (isinstance(v, str) and v.startswith(("records/", "scripts/")))]
    if left:
        raise SystemExit(f"record: path-like values left: {left[:5]}")
    open(a.out, "w").write(txt)
    H.log("wrote", a.out)


def main():
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "mask", "refine", "score", "table", "record"])
    ap.add_argument("set", nargs="?")
    ap.add_argument("seed", nargs="?", type=int, default=1)
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--e1", help="setup: E1's run folder (HELDOUT_ROOT of E1)")
    ap.add_argument("--again", action="store_true")
    ap.add_argument("--md")
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--gpus", type=int, choices=(1, 2), default=2, help="refine: 2 = one GPU per follower (E1), 1 = all ranks and Blush on one GPU")
    ap.add_argument("--read", choices=("auto", "scratch"), default="auto", help="refine: auto = E1's pre-read rule")
    ap.add_argument("--site", default="cluster", help="refine: where the run is (recorded)")
    a = ap.parse_args()
    if a.cmd in ("table", "record"):
        a.record = a.out = a.set
    if a.cmd == "refine" and not a.arm:
        raise SystemExit("refine: --arm mask | blush")
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()

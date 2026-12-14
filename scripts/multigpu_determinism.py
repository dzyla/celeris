# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Multi-GPU determinism: the same Refine3D on 1 GPU and on 2-4 GPUs, compared particle by particle and voxel by voxel.

refine_particles shares the particles among the job's GPUs (abinitio.on_devices: contiguous shares of >= 2000
particles, E-step and back-projection on each GPU, accumulators added on the master). The poses of one particle do not
depend on which GPU scored it; the sums do (another order of float additions). This script measures how far the
results of several GPUs are from one GPU's, and how far two runs on the same GPUs are from each other (the floor).

    # each arm in its own process (the GPUs are taken through the machine's ledger before CUDA starts):
    python scripts/multigpu_determinism.py run PROJECT --gpus 1 --arm g1a --arms ARMS.jsonl \
        --particles 4 --reference 5 --set sym=D7 --set pad=2 [--model "RTX PRO 4000"] [--timeout-h 12]
    python scripts/multigpu_determinism.py run PROJECT --gpus 2 --arm g2a --arms ARMS.jsonl ...
    # then:
    python scripts/multigpu_determinism.py compare PROJECT --arms ARMS.jsonl --ref g1a --case case_01 --out REC.json

run: holds --gpus GPUs of one model (--model: a substring of the name; default the model with the most free cards)
exclusively (limit 1: no other job of the ledger on them, so no out-of-memory fallback from a neighbour) and runs the
job inline with gpus "all" in a child process that sees only them (CUDA_VISIBLE_DEVICES set before its CUDA starts; a
hold starts CUDA in the holding process with every GPU visible, and gpus "all" there took all four GPUs of a
workstation, two of them busy, at a 64 px working box); in a cluster batch job (CELERIS_GPU_LOCKS=off) the GPUs it was
given. Either way the process must see exactly --gpus GPUs of one model. A row goes to ARMS.jsonl (arm, job id, GPU
count and model, seconds, working box, box_capped, memory_fallback).

compare: every arm against --ref - poses (angle between the rotation matrices, raw and modulo the job's symmetry,
shifts, half set, used, scale), half maps and the map (correlation over the box, max |difference| / max |map|), the
FSC curves of the job's fsc.json (max |difference|) and the reported resolution, and per arm the pass rule's
verdict ([] = pass; an arm on fewer GPUs or shares than asked, with a memory fallback or another working box is not
valid; --repeat, the one-GPU repeat of --ref, sets the pose rule's floor). The record holds settings and numbers only
(scripts/public_record.public_arguments; the project and the arms file are private; --case an anonymous ID). Pass rule
and tolerance: records/benchmarks/multigpu-determinism.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)


def _value(s: str):
    try:
        return json.loads(s)
    except ValueError:
        return s


def hold(n: int, model: str | None, timeout_h: float, log=print):
    """Hold n GPUs of one model through the machine's ledger, exclusively (limit 1). Returns (hold, model). The hold
    makes CUDA start in this process (gpulock makes a held GPU current), with every GPU visible: the job itself runs in
    a child process that sees only the held ones (cmd_run)."""
    from celeris import gpulock                 # (the machine's ledger as configured: CELERIS_GPU_LOCKS / lanes.yaml)
    rows = gpulock.gpu_table(0.0)
    names = sorted({r["name"] for r in rows})
    if model:
        names = [m for m in names if model.lower() in m.lower()]
    best = max(names, key=lambda m: sum(1 for r in rows if r["name"] == m), default=None)
    cands = [r["uuid"] for r in rows if r["name"] == best]
    if len(cands) < n:
        raise SystemExit(f"{n} GPUs of one model wanted, {len(cands)} of {best!r} on this machine")
    h = gpulock.process_hold(candidates=cands, count=n, limit=1, label=f"multigpu determinism: {n} GPU(s)",
                             timeout=timeout_h * 3600, log=log)
    if h is None:
        raise SystemExit("no ledger hold (ledger off?): refusing to run without exclusive GPUs")
    return h, best


def given(n: int) -> str:
    """The GPUs this process sees (a cluster batch job's, or the held ones in the child): exactly n, of one model."""
    from celeris import gpu
    names = [gpu.name(i) for i in range(gpu.count())]
    if len(names) != n or len(set(names)) != 1:
        raise SystemExit(f"{n} GPUs of one model wanted, this process sees {names}")
    return names[0]


def cmd_run(a) -> None:
    if os.environ.get("CELERIS_GPU_LOCKS", "").lower() != "off" and not a.held:
        # ledger: hold here, run the job in a child that sees only the held GPUs (CUDA_VISIBLE_DEVICES set before its
        # CUDA starts) and takes the hold's slots over (gpulock.adopt, as a queued job's process does)
        import subprocess
        h, _ = hold(a.gpus, a.model, a.timeout_h)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(h.uuids), **h.env())
        rc = subprocess.call([sys.executable, os.path.abspath(__file__), *sys.argv[1:], "--held"], env=env,
                             pass_fds=h.fds)
        raise SystemExit(rc)
    if a.held:
        from celeris import gpulock
        gpulock.adopt()
    model = given(a.gpus)
    import celeris as cel
    prj = cel.open(a.project)
    settings = dict(_value_pair(s) for s in a.set)
    inputs = {k: v for k, v in (("particles", a.particles), ("reference", a.reference), ("poses", a.poses),
                                ("mask", a.mask)) if v is not None}
    # what the job really used: pick_devices' GPUs (one_gpu_if_broken may drop to one) and on_devices' most shares
    from celeris import abinitio as ab, cli
    used = dict(gpus=None, shares=0)
    pick, ond = cli.pick_devices, ab.on_devices

    def picked(*args, **kw):
        out = pick(*args, **kw)
        used["gpus"] = len(out)
        return out

    def shared(clf, n, work, min_share=2000):
        used["shares"] = max(used["shares"], max(1, min(len(ab._devices(clf)), n // max(1, min_share))))
        return ond(clf, n, work, min_share)
    cli.pick_devices, ab.on_devices = picked, shared
    t0 = time.time()
    try:
        r = prj.run(a.type, inline=True, label=f"mgpu_{a.arm}", gpus="all", **inputs, **settings)
    finally:
        cli.pick_devices, ab.on_devices = pick, ond
    seconds = time.time() - t0
    s = r.summary
    s = s() if callable(s) else s
    row = dict(arm=a.arm, job=int(r.id), gpus=a.gpus, used_gpus=used["gpus"], shares=used["shares"], model=model,
               seconds=round(seconds, 1), sym=s.get("sym"), commit=_commit(),
               resolution_a=s.get("resolution_a"), box=s.get("box"), box_capped=s.get("box_capped"),
               memory_fallback=s.get("memory_fallback"), t=time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(a.arms, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")
    print(json.dumps(row))


def _value_pair(s: str):
    k, _, v = s.partition("=")
    return k, _value(v)


# ------------------------------------------------------------------------------------------------------------- compare
def _poses(prj, jid):
    import numpy as np
    t = prj.store.table(prj.store.job(jid), "particles").read()
    t = {k: np.asarray(t[k]) for k in t}
    o = np.lexsort((t["copy"], t["uid"])) if "copy" in t else np.argsort(t["uid"], kind="stable")  # (symmetry copies)
    return {k: v[o] for k, v in t.items()}


def _maps(job) -> dict:
    import glob
    import mrcfile
    import numpy as np
    out = {}
    for key, pat in (("half1", "*_half1_unfil.mrc"), ("half2", "*_half2_unfil.mrc"), ("map", "*_map.mrc")):
        f = glob.glob(os.path.join(job.path, "maps", pat))
        if f:
            with mrcfile.open(f[0], permissive=True) as m:
                out[key] = np.asarray(m.data, np.float64)
    return out


def _fsc_json(job) -> dict:
    f = job.find("fsc.json")                    # (this job's own file: jNNN_fsc.json, or the flat layout of older ones)
    if not f:
        return {}
    with open(f, encoding="utf-8") as fh:
        return json.load(fh)


def pose_diff(p, q, ops=None) -> dict:
    """Particle-by-particle differences of two pose tables (same uids)."""
    import numpy as np
    import torch
    from celeris.abinitio import euler_to_matrix
    assert np.array_equal(p["uid"], q["uid"]), "the arms hold other particles"
    if "copy" in p or "copy" in q:
        assert np.array_equal(p.get("copy"), q.get("copy")), "the arms hold other symmetry copies"
    # (euler_to_matrix works in float32: equal angles give equal matrices, and the chord formula has no floor)
    A = euler_to_matrix(*(torch.as_tensor(p[k]) for k in ("rot", "tilt", "psi"))).double()
    B = euler_to_matrix(*(torch.as_tensor(q[k]) for k in ("rot", "tilt", "psi"))).double()

    def ang(P, Q):            # 2 asin(|P - Q|_F / sqrt(8)): exact, no arccos floor near 1 (~0.05 deg in float32)
        return torch.rad2deg(2 * torch.asin(((P - Q).flatten(1).norm(dim=1) / 8 ** 0.5).clamp(max=1)))
    raw = ang(A, B).numpy()
    mod = raw
    if ops is not None and len(ops) > 1:          # the same view in another symmetry copy: B R vs A, every R
        o = torch.as_tensor(np.asarray(ops), dtype=torch.float64)
        mod = torch.stack([ang(A, B @ o[i]) for i in range(len(o))]).min(0).values.numpy()
    ds = np.hypot(p["shift_x_a"] - q["shift_x_a"], p["shift_y_a"] - q["shift_y_a"])
    same = ((p["rot"] == q["rot"]) & (p["tilt"] == q["tilt"]) & (p["psi"] == q["psi"])
            & (p["shift_x_a"] == q["shift_x_a"]) & (p["shift_y_a"] == q["shift_y_a"]))
    n = len(raw)
    out = dict(particles=n, identical=float(same.mean()),
               angle_deg_median=float(np.median(raw)), angle_deg_p99=float(np.percentile(raw, 99)),
               angle_deg_max=float(raw.max()), angle_sym_deg_max=float(mod.max()),
               over_0p1_deg=float((mod > 0.1).mean()), over_1_deg=float((mod > 1).mean()),
               over_10_deg=float((mod > 10).mean()),
               shift_a_median=float(np.median(ds)), shift_a_max=float(ds.max()), over_0p5_a=float((ds > 0.5).mean()))
    for k in ("half", "used"):
        if k in p and k in q:
            out[f"{k}_same"] = float((p[k] == q[k]).mean())
    if "scale" in p and "scale" in q:
        out["scale_absdiff_max"] = float(np.abs(p["scale"] - q["scale"]).max())
    return out


def map_diff(a, b) -> dict:
    import numpy as np
    da, db = a - a.mean(), b - b.mean()
    cc = float((da * db).sum() / (np.sqrt((da * da).sum()) * np.sqrt((db * db).sum())))
    return dict(cc=cc, one_minus_cc=1.0 - cc, max_abs_rel=float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-30)),
                rms_rel=float(np.sqrt(((a - b) ** 2).mean()) / max(np.sqrt((a * a).mean()), 1e-30)))


def fsc_diff(f, g) -> dict:
    """Every curve of both fsc.json files on the same shells: max |difference| over the shells both define (null =
    undefined, written so by the FSC writer; a shell defined in one curve only counts as a difference of 1)."""
    import numpy as np
    out = dict(resolution_a=[f.get("resolution_a"), g.get("resolution_a")], missing=[])
    same_grid = f.get("spatial_frequency_inv_a") == g.get("spatial_frequency_inv_a")
    out["same_shells"] = bool(same_grid)
    for k in sorted(set(f.get("curves", {})) | set(g.get("curves", {}))):
        if k not in f.get("curves", {}) or k not in g.get("curves", {}):
            out["missing"].append(k)
            continue
        x = np.asarray([np.nan if v is None else v for v in f["curves"][k]], float)
        y = np.asarray([np.nan if v is None else v for v in g["curves"][k]], float)
        if x.shape != y.shape or not same_grid:
            out["missing"].append(k)
            continue
        both = np.isfinite(x) & np.isfinite(y)
        one = np.isfinite(x) != np.isfinite(y)
        out[f"{k}_max_absdiff"] = float(max(np.abs(x - y)[both].max(initial=0.0), 1.0 if one.any() else 0.0))
    return out


def _sym(prj, r) -> str:
    """The symmetry a finished arm's job used (its summary), else its row's, else its setting."""
    try:
        with open(os.path.join(prj.store.job(r["job"]).path, "summary.json"), encoding="utf-8") as fh:
            v = json.load(fh).get("sym")
    except (OSError, ValueError):
        v = None
    return str(v or r.get("sym") or (prj.store.job(r["job"]).params or {}).get("sym") or "C1")


def compare(prj, rows: list[dict], ref: str, repeat: str = "g1b") -> dict:
    """Every arm against `ref`; the pose rule's floor is `repeat` (a one-GPU repeat) against `ref`."""
    from celeris.abinitio import symmetry_ops
    by = {r["arm"]: r for r in rows}
    r0 = by[ref]
    j0 = prj.store.job(r0["job"])
    s0 = _sym(prj, r0)
    p0, m0, f0 = _poses(prj, r0["job"]), _maps(j0), _fsc_json(j0)
    out = {}
    for arm, r in by.items():
        if arm == ref:
            continue
        j = prj.store.job(r["job"])
        m = _maps(j)
        s1 = _sym(prj, r)
        ops = symmetry_ops(s0).double().cpu().numpy() if s0 == s1 and s0.upper() != "C1" else None
        out[arm] = dict(gpus=r["gpus"], ref_gpus=r0["gpus"], seconds=r["seconds"], ref_seconds=r0["seconds"],
                        memory_fallback=r.get("memory_fallback") or r0.get("memory_fallback"),
                        box=[r0.get("box"), r.get("box")], box_capped=bool(r.get("box_capped") or r0.get("box_capped")),
                        box_a=_box_a(j0), sym=[s0, s1],
                        used_gpus=r.get("used_gpus"), shares=r.get("shares"),
                        poses=pose_diff(p0, _poses(prj, r["job"]), ops),
                        maps={k: map_diff(m0[k], m[k]) for k in m0 if k in m},
                        maps_missing=sorted({"half1", "half2", "map"} - (set(m0) & set(m))),
                        fsc=fsc_diff(f0, _fsc_json(j)))
    rep_ = out.get(repeat)
    floor = rep_["poses"]["over_0p1_deg"] if rep_ is not None and not verdict(rep_, by[repeat], r0, None, True) \
        else None
    for a_, d in out.items():
        d["verdict"] = verdict(d, by[a_], r0, floor, a_ == repeat)
    return dict(sym=s0, ref=ref, repeat=repeat if floor is not None else None,
                arms={k: {kk: vv for kk, vv in v.items() if kk != "job"} for k, v in by.items()}, diffs=out)


def verdict(d: dict, r: dict, r0: dict, floor, is_repeat: bool = False) -> list[str]:
    """The pre-registered pass rule (benchmarks/multigpu-determinism.md) for one arm against the reference:
    [] = pass, else what failed (or why the arm is not valid). floor: the one-GPU repeat's share over 0.1 deg (None:
    no valid repeat - the rule's last part cannot be checked, which fails a several-GPU arm)."""
    import numpy as np
    bad = []
    if d["memory_fallback"] or d["box_capped"] or d["box"][0] != d["box"][1]:
        bad.append("not a valid arm: memory fallback or capped / other working box")
    for x in (r, r0):          # (both arms ran on the GPUs and shares they name)
        if x.get("used_gpus") != x["gpus"] or x.get("shares") != x["gpus"]:
            bad.append(f"not a valid arm: {x['arm']} asked {x['gpus']} GPUs, used {x.get('used_gpus')} with "
                       f"{x.get('shares')} shares")
    if d["sym"][0] != d["sym"][1]:
        bad.append(f"the arms used other symmetries ({d['sym'][0]} / {d['sym'][1]})")
    p = d["poses"]
    if p.get("half_same") != 1.0 or p.get("used_same") != 1.0:
        bad.append("half sets / used flags differ (or not recorded)")
    ra, rb = d["fsc"]["resolution_a"]
    if not (ra and rb) or abs(round(d["box_a"] / ra) - round(d["box_a"] / rb)) > 1:   # (shell = box_a / resolution)
        bad.append("reported resolution > 1 shell apart (or not reported)")
    if d["maps_missing"] or not all(np.isfinite(v["cc"]) and v["cc"] >= 0.9999 for v in d["maps"].values()):
        bad.append("map cc < 0.9999 (or a map missing / undefined)")
    if d["fsc"]["missing"] or any(v > 0.02 for k, v in d["fsc"].items() if k.endswith("_max_absdiff")):
        bad.append("an FSC curve > 0.02 apart (or missing)")
    if p["over_1_deg"] > 0.01:
        bad.append("> 1 % of the particles > 1 deg apart")
    if r["gpus"] != r0["gpus"] and not is_repeat:
        if floor is None:
            bad.append("no valid one-GPU repeat: the share over 0.1 deg is not checked")
        elif p["over_0p1_deg"] > 2 * floor + 0.01:
            bad.append("share > 0.1 deg above 2 x the one-GPU repeat's + 1 point")
    return bad


def _box_a(job) -> float:
    """The working box in A of a finished job (its summary: box x apix), the FSC's shell width = 1 / it."""
    with open(os.path.join(job.path, "summary.json"), encoding="utf-8") as fh:
        s = json.load(fh)
    return float(s["box"]) * float(s["apix"])


def cmd_compare(a) -> None:
    import celeris as cel
    from public_record import public_arguments
    rows = [json.loads(x) for x in open(a.arms, encoding="utf-8") if x.strip()]
    prj = cel.open(a.project)
        # (the project's and the arms file's names are the user's, often the data set's: never in the record)
    rec = dict(script="scripts/multigpu_determinism.py",
               arguments=public_arguments(dict(vars(a), arms="<private>", project="<private>"), case=a.case),
               comparator_commit=_commit(), run_commits=sorted({str(r.get("commit") or "?") for r in rows}),
               **compare(prj, rows, a.ref, a.repeat))
    for r in rec["arms"].values():
        r.pop("t", None)
    txt = json.dumps(rec, indent=1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(txt + "\n")
    print(txt)


def _commit() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "-C", os.path.join(HERE, ".."), "rev-parse", "--short=8", "HEAD"],
                              capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("project")
    r.add_argument("--gpus", type=int, required=True)
    r.add_argument("--arm", required=True)
    r.add_argument("--arms", required=True, help="JSON lines file the arm's row is appended to")
    r.add_argument("--type", default="Refine3D")
    r.add_argument("--particles", type=int)
    r.add_argument("--reference", type=int)
    r.add_argument("--poses", type=int)
    r.add_argument("--mask", type=int)
    r.add_argument("--set", action="append", default=[], help="a job setting, name=value (JSON values)")
    r.add_argument("--model", default=None, help="GPU model (substring of its name)")
    r.add_argument("--timeout-h", type=float, default=12.0)
    r.add_argument("--held", action="store_true", help=argparse.SUPPRESS)    # (the child of a ledger hold)
    c = sub.add_parser("compare")
    c.add_argument("project")
    c.add_argument("--arms", required=True)
    c.add_argument("--ref", required=True, help="the arm every other is compared with")
    c.add_argument("--repeat", default="g1b", help="the one-GPU repeat of --ref (the pose rule's floor)")
    c.add_argument("--case", default=None, help="anonymous case ID for the record")
    c.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    cmd_run(a) if a.cmd == "run" else cmd_compare(a)


if __name__ == "__main__":
    main()

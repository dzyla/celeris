# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Movies to a map without a class choice (the auto-chain benchmark protocol): one data set from movies
to scored maps in ONE LSF job, every route of the protocol from the same shared stages. Built on scripts/panel_run.py
(PanelBench: the panel's harness interventions, scoring) and scripts/e2e_bench.py (Bench: stage records).

    python scripts/autochain_run.py run SET --out-dir DIR [--routes A,B1,B2,R,B3,C] [--panel PANEL_JSON]
    python scripts/autochain_run.py report DIR [--md OUT.md] [--json OUT.json]

SET: betagal | t20s (the tutorial subsets, paths in TUTORIAL below) or a panel entry id (10028, 10345, 10444: its
panel.json entry through panel_run.entry_cfg).

Data folder ROOT: $CELERIS_BENCH_ROOT, else ~/celeris_runs; the tutorial subsets' paths and the default --panel file are
read under it: ROOT/relion30_tutorial/Movies (*.tiff, gain.mrc), ROOT/EMPIAR-10025-subset (movies, gain),
ROOT/models/6cvm.cif, ROOT/maps/emd_7770_half_map_[12].map, ROOT/references (6BDF.cif.gz, emd_6287.map.gz),
ROOT/panel.json (scripts/autochain_relion.py reads the same layout).

Shared: Import -> MotionCtf -> Pick (the stated diameter) -> Extract -> Class2D (defaults). Routes (the protocol's):
  A   InitialModel from the Class2D job itself (every particle it classified; start auto) -> Refine3D -> Sharpen
  B1  A's Refine3D -> HeteroRefine "Clean with decoys (junk removal)" (A's map, decoy, decoy) -> Refine3D "H:1" -> Sharpen
  B2  A's Refine3D -> Sieve -> Refine3D (the Sieve's particles and poses) -> Sharpen
  B3  HeteroRefine "Clean with decoys (junk removal)" on A's Refine3D particles with (R's map, decoy, decoy) -> Refine3D
      "H:1" -> Sharpen (needs R)
  R   Select by the Live rule (panel_run.PanelBench.select: <= 10 A, relaxed to 15 / 20 A as decisions) -> InitialModel
      -> Refine3D -> Sharpen
  C   Select mode auto (autoselect.py) -> InitialModel -> Refine3D -> Sharpen
Every job is made with explicit inputs (suggest=False): the Next button is not what is tested here.

The result JSON is PanelBench's (stages, interventions, branches, scores) plus `routes` {route: dict(final, jobs, wall_s,
stages)}; `report` writes the per-set table and each route's verdict under the protocol's pass rule.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import e2e_bench as eb  # noqa: E402
import panel_run as pr  # noqa: E402

log = eb.log
ROUTES = ("A", "B1", "B2", "R", "B3", "C")
DECOY_PRESET = "Clean with decoys (junk removal)"
ROOT = os.environ.get("CELERIS_BENCH_ROOT", os.path.expanduser("~/celeris_runs"))   # the data folder
# the tutorial subsets under ROOT (celeris/tutorial.py's values; the e2e configs' diameters)
TUTORIAL = {
    "betagal": dict(
        name="betagal", movies=f"{ROOT}/relion30_tutorial/Movies/*.tiff",
        gain=f"{ROOT}/relion30_tutorial/Movies/gain.mrc",
        acquisition=dict(apix=0.885, kv=200.0, cs_mm=1.4, amp_contrast=0.1, dose_total=30.6), sym="D2",
        diameter_a=150.0, model=f"{ROOT}/models/6cvm.cif",
        map_halves=[f"{ROOT}/maps/emd_7770_half_map_1.map", f"{ROOT}/maps/emd_7770_half_map_2.map"],
        entry=dict(id="betagal", particle="beta-galactosidase (RELION tutorial, 24 movies)", emdb="7770")),
    "t20s": dict(
        name="t20s", movies=f"{ROOT}/EMPIAR-10025-subset/*.frames.tif",
        gain=f"{ROOT}/EMPIAR-10025-subset/norm-amibox05-0.mrc",
        acquisition=dict(apix=0.6575, bin=2, kv=300.0, cs_mm=2.7, amp_contrast=0.1, dose_total=53.0), sym="D7",
        diameter_a=150.0, model=f"{ROOT}/references/6BDF.cif.gz", map=f"{ROOT}/references/emd_6287.map.gz",
        entry=dict(id="t20s", particle="T20S proteasome (tutorial subset, 20 movies)", emdb="6287")),
}
# the pass rule's human-curated references, scored by the same scorer (map-model FSC 0.5, A)
HUMAN_REF = {"betagal": dict(mm_fsc05_a=3.129, what="RELION 5 tutorial Refine3D job019 (records/benchmarks/benchmark-e2e.md)")}


def set_cfg(sid: str, root: str, panel: str) -> dict:
    if sid in TUTORIAL:
        c = json.loads(json.dumps(TUTORIAL[sid]))
        c.update(model_dir=os.path.join(root, "models"), post=[], coord=dict(files=[]), helical=None)
        os.makedirs(c["model_dir"], exist_ok=True)
        if c.get("map_halves"):                                # the deposited map = the mean of its half maps
            out = os.path.join(c["model_dir"], "deposited_mean.mrc")
            if not os.path.exists(out):
                from celeris.maputil import read_mrc, write_mrc
                a, apix = read_mrc(c["map_halves"][0])
                b, _ = read_mrc(c["map_halves"][1])
                write_mrc(out, 0.5 * (a + b), apix)
            c["map"] = out
        return c
    c = pr.entry_cfg(panel, sid, root)
    c["post"] = []
    return c


class AutoChain(pr.PanelBench):
    def step(self, stage, job_type, prev_id=None, inputs=None, user=None, settings=None, suggest=True, preset=None):
        if preset is None:
            return super().step(stage, job_type, prev_id, inputs=inputs, user=user, settings=settings, suggest=suggest)
        return eb.Bench.step(self, stage, job_type, prev_id, inputs=inputs, user=user, settings=settings,
                             suggest=suggest, preset=preset)

    def route_rec(self, route) -> dict:
        return self.res.setdefault("routes", {}).setdefault(route, dict(jobs={}, final=None))

    def ok(self, r):
        return r is not None and r.status == "finished"

    def finish_route(self, route, rf):
        """Sharpen after the route's final Refine3D (PanelBench.sharpen's record) and the route's final job."""
        rr = self.route_rec(route)
        rr["jobs"]["refine3d"] = rf.id
        rr["final"] = rf.id
        b = self.res["branches"].setdefault(route, dict(arm=route, jobs={}))
        b["jobs"]["refine3d"] = rf.id
        b["final"] = rf.id
        self.sharpen(route, b)
        if b["jobs"].get("sharpen"):
            rr["jobs"]["sharpen"] = b["jobs"]["sharpen"]
            rr["sharpen"] = b.get("sharpen")
        self.save()

    def im_refine(self, route, src):
        """InitialModel from src (a Class2D or a Select) -> Refine3D of its particles; the Refine3D or None."""
        sym = self.cfg["sym"]
        rr = self.route_rec(route)
        im = self.step(f"initialmodel_{route}", "InitialModel", None, inputs=dict(class2d=src.id), user=dict(sym=sym),
                       suggest=False)
        if not self.ok(im):
            return None
        rr["jobs"]["initialmodel"] = im.id
        rf = self.step(f"refine3d_{route}", "Refine3D", None, inputs=dict(particles=im.id), user=dict(sym=sym),
                       suggest=False)
        return rf if self.ok(rf) else None

    def decoys(self, route, particles_job, map_job):
        """HeteroRefine (map, decoy, decoy) on particles_job's particles and poses -> Refine3D of class 1."""
        sym = self.cfg["sym"]
        rr = self.route_rec(route)
        h = self.step(f"hetero_{route}", "HeteroRefine", None,
                      inputs=dict(particles=particles_job.id, references=[str(map_job.id), "decoy", "decoy"]),
                      user=dict(sym=sym), suggest=False, preset=DECOY_PRESET)
        if not self.ok(h):
            return None
        rr["jobs"]["hetero"] = h.id
        s = self.store.summary_of(self.store.job(h.id)) or {}
        rr["hetero_classes"] = [{k: r.get(k) for k in ("cls", "particles", "share", "resolution_a", "res_a")}
                                for r in (s.get("class_table") or [])]
        rf = self.step(f"refine3d_{route}", "Refine3D", None, inputs=dict(particles=f"{h.id}:1", poses=f"{h.id}:1"),
                       user=dict(sym=sym), suggest=False)
        return rf if self.ok(rf) else None

    def run(self, routes=ROUTES):
        c = self.cfg
        self.res["user_inputs"] = dict(acquisition=c["acquisition"], gain=c.get("gain", ""), sym=c["sym"],
                                       diameter_a=c["diameter_a"])
        self.res["routes_asked"] = list(routes)
        t0 = time.time()
        imp = self.step("import", "Import", user=dict(movies=c["movies"]), suggest=False)
        if not self.ok(imp):
            return self.finish()
        self.res["movies"] = self.store.movie_count(imp.id)
        mc_user = {k: v for k, v in c["acquisition"].items() if k in eb.MC_KEYS or k == "gain_base"}
        if c.get("gain"):
            mc_user["gain"] = c["gain"]
        mc = self.step("motion", "MotionCtf", None, inputs=dict(movies=imp.id), user=mc_user, suggest=False)
        if not self.ok(mc):
            return self.finish()
        pk = self.step("pick", "Pick", None, inputs=dict(micrographs=mc.id), user=dict(diameter_a=c["diameter_a"]),
                       suggest=False)
        if not self.ok(pk):
            return self.finish()
        ex = self.step("extract", "Extract", pk.id, inputs=dict(picks=pk.id), suggest=False)
        if not self.ok(ex):
            return self.finish()
        c2 = self.step("class2d", "Class2D", None, inputs=dict(particles=ex.id), suggest=False)
        if not self.ok(c2):
            return self.finish()
        self.class_table(c2)
        self.res["shared"] = dict(jobs=dict(import_=imp.id, motion=mc.id, pick=pk.id, extract=ex.id, class2d=c2.id),
                                  wall_s=round(time.time() - t0, 1))
        self.save()
        done = {}
        for route in routes:
            t1 = time.time()
            n0 = len(self.res["stages"])
            rr = self.route_rec(route)
            try:
                rf = None
                if route == "A":
                    rf = self.im_refine("A", c2)
                elif route == "B1" and done.get("A"):
                    rf = self.decoys("B1", done["A"], done["A"])
                elif route == "B2" and done.get("A"):
                    sv = self.step("sieve_B2", "Sieve", None, inputs=dict(refine=done["A"].id), suggest=False)
                    if self.ok(sv):
                        rr["jobs"]["sieve"] = sv.id
                        s = self.store.summary_of(self.store.job(sv.id)) or {}
                        rr["sieve"] = {k: s.get(k) for k in ("kept", "particles", "of", "rounds_run", "chosen_round",
                                                            "resolution_a") if s.get(k) is not None}
                        r2 = self.step("refine3d_B2", "Refine3D", None, inputs=dict(particles=sv.id, poses=sv.id),
                                       user=dict(sym=c["sym"]), suggest=False)
                        rf = r2 if self.ok(r2) else None
                elif route == "B3" and done.get("A") and done.get("R"):
                    rf = self.decoys("B3", done["A"], done["R"])
                elif route == "R":
                    sel = self.select("rule", c2, stage="select_R")
                    if sel is not None:
                        rr["jobs"]["select"] = sel.id
                        rf = self.im_refine("R", sel)
                elif route == "C":
                    sel = self.step("select_C", "Select", None, inputs=dict(source=c2.id), user=dict(mode="auto"),
                                    suggest=False)
                    if self.ok(sel):
                        rr["jobs"]["select"] = sel.id
                        rr["select"] = {k: (self.store.summary_of(self.store.job(sel.id)) or {}).get(k)
                                        for k in ("kept", "classes", "n_kept", "particles")}
                        rf = self.im_refine("C", sel)
                else:
                    self.intervene(route, "failure", f"route {route}: its inputs did not finish",
                                   f"A {bool(done.get('A'))}, R {bool(done.get('R'))}")
                if rf is not None:
                    done[route] = rf
                    self.finish_route(route, rf)
            except Exception as e:                             # noqa: BLE001 - one route's harness error
                self.intervene(route, "failure", f"harness: {type(e).__name__}: {e}", traceback.format_exc())
            rr["wall_s"] = round(time.time() - t1, 1)
            rr["stages"] = [s["stage"] for s in self.res["stages"][n0:]]
            self.save()
        return self.finish()


# ------------------------------------------------------------------------------------------------ verdicts
def verdicts(r: dict) -> dict:
    """The protocol's pass rule for every route of one result file: {route: dict(U, C, Q, ref, ...)}."""
    sc = {int(s["job"]): s for s in (r.get("scores") or {}).get("rows", []) if s.get("job")}
    stages = {s["stage"]: s for s in r.get("stages", [])}
    routes = r.get("routes") or {}
    out = {}
    for k, rr in routes.items():
        fj = rr.get("final")
        s = sc.get(int(fj)) if fj else None
        mm = (s or {}).get("mm_fsc05_a")
        res = (s or {}).get("resolution_a")
        corr = bool(mm is not None and res and mm <= 2 * float(res) and mm <= 12.0)
        own = set(rr.get("stages") or [])
        if k == "B3":                                          # B3 starts from R's map: R's interventions are its own
            own |= set((routes.get("R") or {}).get("stages") or [])
        bad = [i for i in r.get("interventions", []) if i["kind"] in ("wait", "failure", "decision", "review")
               and (i["stage"] in own or i["stage"] == k or i["stage"].endswith("_" + k))]
        out[k] = dict(final=fj, mm_fsc05_a=mm, resolution_a=res, resolution_interp_a=(s or {}).get("resolution_interp_a"),
                      cc_mask=(s or {}).get("cc_mask"), docking=(s or {}).get("docking"),
                      vs_emdb_a=(s or {}).get("map_fsc05_masked_a"), mirrored=(s or {}).get("hand_mirrored"),
                      particles=((stages.get(f"refine3d_{k}") or {}).get("numbers") or {}).get("particles"),
                      U=bool(fj) and not bad, C=corr, interventions=[f"{i['stage']} [{i['kind']}] {i['what']}"
                                                                    for i in bad],
                      review={st: stages[st].get("review") for st in own if stages.get(st, {}).get("review")},
                      warnings={st: len(stages[st].get("warnings") or []) for st in own if stages.get(st)},
                      wall_s=rr.get("wall_s"))
    refs = [v["mm_fsc05_a"] for kk, v in out.items() if kk in ("R", "C") and v["C"] and v["mm_fsc05_a"]]
    h = HUMAN_REF.get(r["dataset"])
    if h:
        refs.append(h["mm_fsc05_a"])
    ref = min(refs) if refs else None
    for v in out.values():
        v["ref"] = ref
        v["Q"] = v["C"] if ref is None else bool(v["C"] and v["mm_fsc05_a"] <= ref + max(0.3, 0.1 * ref))
        v["pass"] = bool(v["U"] and v["C"] and v["Q"])
    return out


def report(a):
    md, allv = [], {}
    for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        if "routes" not in r:
            continue
        v = verdicts(r)
        allv[r["dataset"]] = v
        env = r.get("env") or {}
        md.append(f"\n### {r['dataset']} (commit {env.get('commit')}, {env.get('host')}, "
                  f"{'; '.join(env.get('gpus_on_host') or [])})\n")
        md.append(f"Shared stages {((r.get('shared') or {}).get('wall_s'))} s; class table "
                  f"{len(r.get('class2d_table') or [])} classes.\n")
        md.append("| route | final | particles | resolution (A) | map-model FSC 0.5 (A) | CC_mask | vs EMDB (A) | "
                  "docking | U | C | Q (ref) | pass | route wall (s) | review codes |")
        md.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k in ROUTES:
            if k not in v:
                continue
            x = v[k]
            md.append(f"| {k} | {x['final']} | {x['particles']} | {x['resolution_a']} | {x['mm_fsc05_a']} | "
                      f"{x['cc_mask']} | {x['vs_emdb_a']} | {x['docking']} | {x['U']} | {x['C']} | {x['Q']} "
                      f"({x['ref']}) | {x['pass']} | {x['wall_s']} | "
                      f"{'; '.join(f'{s}: {c}' for s, c in x['review'].items())} |")
        md.append("\nInterventions:")
        for i in r.get("interventions", []):
            if i["kind"] != "input":
                md.append(f"- {i['stage']} [{i['kind']}] {i['what']}")
        md.append(f"\nTotals: {r.get('totals')}")
    text = "\n".join(md) + "\n"
    if a.md:
        with open(a.md, "w") as f:
            f.write(text)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(allv, f, indent=1, default=str)
    print(text)


def run_set(a):
    root = os.path.abspath(os.path.join(a.out_dir, a.set))
    os.makedirs(root, exist_ok=True)
    os.environ.setdefault("CELERIS_GPU_LOCKS", "off")
    vis = os.environ.get("CUDA_VISIBLE_DEVICES") or ""       # (panel_run.run_entry: this process keeps off the GPU;
    if vis and not os.environ.get("CELERIS_QUEUE_GPUS"):      # its jobs and the scoring run in processes of their own)
        os.environ["CELERIS_QUEUE_GPUS"] = vis
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    gpu_for_scoring = os.environ.get("CELERIS_QUEUE_GPUS", "") if not os.environ.get("CUDA_VISIBLE_DEVICES") else ""
    cfg = set_cfg(a.set, root, a.panel)
    with open(os.path.join(root, "panel_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    out = os.path.join(a.out_dir, f"{a.set}.json")
    b = AutoChain(cfg, root, out)
    b.res["mode"] = "autochain"
    commit_file = os.path.join(os.path.dirname(HERE), "COMMIT")
    if os.path.exists(commit_file):
        b.res["env"]["commit"] = open(commit_file).read().strip()
    try:
        b.run(routes=tuple(x for x in a.routes.split(",") if x))
    except Exception as e:                                     # noqa: BLE001
        b.intervene("harness", "failure", f"{type(e).__name__}: {e}", traceback.format_exc())
        b.finish()
    finals = sorted({int(v["final"]) for v in (b.res.get("routes") or {}).values() if v.get("final")})
    if finals:
        t0 = time.time()
        sc = pr.score_child(root, finals, gpu_for_scoring, b) if gpu_for_scoring else None
        if sc is None:
            sc = b.score_jobs(finals)
        b.res["scores"] = sc
        b.res["score_seconds"] = round(time.time() - t0, 1)
    b.res["verdicts"] = verdicts(b.res)
    b.res["finished_all"] = True
    b.finish()
    b.save()
    log(json.dumps(b.res["verdicts"], default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("set")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--routes", default=",".join(ROUTES))
    r.add_argument("--panel", default=f"{ROOT}/panel.json")
    p = sub.add_parser("report")
    p.add_argument("dir")
    p.add_argument("--md", default="")
    p.add_argument("--json", default="")
    a = ap.parse_args(argv)
    dict(run=run_set, report=report)[a.cmd](a)


if __name__ == "__main__":
    main()

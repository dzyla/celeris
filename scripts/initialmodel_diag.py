# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Why InitialModel gave wrong maps on the EMPIAR panel: per entry, variants
of the ab initio step from the panel's own Class2D / Extract jobs, each refined by the same Refine3D and scored against
the deposited model, in a COPY of the panel project (the panel's results stay as they are).

    python scripts/initialmodel_diag.py run PANEL_DIR OUT_DIR ID [ID ...] --gpu GPU
    python scripts/initialmodel_diag.py views ROOT --jobs J1,J2 --out FILE     (in a process with the GPU)
    python scripts/initialmodel_diag.py report OUT_DIR

Variants (the panel's jobs: 004 Extract, 005 Class2D K50, 006 Select by the Live rule, 008 InitialModel, 009 Refine3D):
  panel      008 / 009 as they are (scored again here, with the class matching below)
  seed1      InitialModel from 006 with seed 1: is the failure reproducible?
  user       InitialModel from a user-like class choice of 005 (USER_RULE below)
  particles  InitialModel start "particles" from 006 (random map, no class averages)
  user_particles   start "particles" from the user-like choice
  start_check / start_check_seed1   InitialModel from 006 with start_check (a random-start map judged against the
             class route's by the particles), seeds 0 / 1
  dedup_rule / dedup_user   duplicates removed before the 2D run (ParticleSets on 004, remove_duplicates) -> Class2D ->
             Select by the Live rule / by USER_RULE -> InitialModel
Every InitialModel -> Refine3D (the panel's way: the dashboard's suggestion after it, the user's symmetry).

USER_RULE stands in for a user's choice: a class is kept when it is centred (the maximum of
the class average low-passed to 20 A and correlated with a disk of the particle diameter lies within a quarter
diameter of the box centre) and autoselect.class_scores keeps it (resolution and contrast above its split, no straight
edge, no single bright dot).

Scores (the panel's): map-model FSC 0.5 against the deposited model docked (modelfit's global search when docking
fails), CC_mask; and the class matching: every 2D class average of the variant's Class2D against the map's projections
(classviews.match: best direction, in-plane angle and shift; cc of 18 A low-passed, masked images), for the panel's
correct maps (tm / deposited refinements) too, as a calibration of a check that the map explains the classes.

The rebuild: the panel purged micrographs and particle stacks; MotionCtf 002 and Extract 004 are made again here
(pipeline.rebuild, the same parameters and picks) before any variant runs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import e2e_bench as eb  # noqa: E402
import panel_run as pr  # noqa: E402

log = eb.log
VARIANTS = ("seed1", "user", "particles", "user_particles", "dedup_rule", "dedup_user")
EXTRA = ("start_check", "start_check_seed1")       # (run with --variants: InitialModel start_check from 006)
CENTRE_MAX = 0.25           # USER_RULE: the disk filter's maximum within this x the diameter of the box centre


def centred(images, apix: float, d: float):
    """Per class: distance (in diameters) of the maximum of the 20 A low-passed class correlated with a disk of
    diameter d from the box centre."""
    import numpy as np
    from celeris import autoselect
    b = images.shape[-1]
    y, x = np.mgrid[:b, :b] - b // 2
    r = np.hypot(x, y) * apix
    disk = (r < d / 2).astype(float)
    disk -= disk.mean()
    F = np.fft.fft2(np.fft.ifftshift(disk))
    inbox = r < (b // 2) * apix
    out = []
    for im in images:
        v = autoselect._lowpass(np.asarray(im, np.float64), apix, 20.0)
        c = np.real(np.fft.ifft2(np.fft.fft2(v - np.median(v)) * np.conj(F)))
        iy, ix = np.unravel_index(np.argmax(np.where(inbox, c, -np.inf)), c.shape)
        out.append(float(np.hypot(iy - b // 2, ix - b // 2) * apix / d))
    return np.array(out)


def user_rule(store, c2_id: int, d: float) -> tuple[list, list]:
    """USER_RULE on a Class2D job: (kept 1-based classes, a row per class)."""
    import numpy as np
    from celeris import autoselect
    from celeris.maputil import read_mrc
    from celeris.project import class_table
    c = store.job(c2_id)
    imgs, capix = read_mrc(c.find("classes.mrcs"))
    imgs = np.asarray(imgs)
    s = store.summary_of(c)
    tab = {int(r["cls"]): r for r in (s.get("table") or class_table(s))}
    K = len(imgs)
    n = np.array([int((tab.get(k + 1) or {}).get("particles") or 0) for k in range(K)])
    res = [(tab.get(k + 1) or {}).get("res_a") for k in range(K)]
    sc = autoselect.class_scores(imgs, capix, d, n, res)
    dist = centred(imgs, capix, d)
    keep = [k + 1 for k in range(K) if sc["keep"][k] and dist[k] <= CENTRE_MAX and n[k] > 0]
    rows = [dict(cls=k + 1, particles=int(n[k]), res_a=res[k], contrast=round(float(sc["contrast"][k]), 2),
                 centre_dist=round(float(dist[k]), 2), autoselect=bool(sc["keep"][k]), reason=sc["reason"][k],
                 kept=(k + 1) in keep) for k in range(K)]
    return keep, rows


class Diag(pr.PanelBench):
    def __init__(self, cfg, root, out):
        super().__init__(cfg, root, out)
        self.res["mode"] = "initialmodel_diag"
        self.res.setdefault("diag", {})

    def im_refine(self, key, sel_id, extra=None):
        """InitialModel from sel_id (the user's symmetry, extra settings) -> Refine3D as the panel's branch makes it."""
        sym = self.cfg["sym"]
        rec = dict(select=int(sel_id), settings=extra or {})
        self.res["diag"][key] = rec
        im = self.step(f"initialmodel_{key}", "InitialModel", int(sel_id), inputs=dict(class2d=int(sel_id)),
                       user=dict(sym=sym, **(extra or {})))
        if im is None or im.status != "finished":
            rec["error"] = "InitialModel did not finish"
            self.save()
            return
        rec["initialmodel"] = im.id
        rf = self.step(f"refine3d_{key}", "Refine3D", im.id, inputs=dict(particles=im.id), user=dict(sym=sym))
        if rf is not None and rf.status == "finished":
            rec["refine3d"] = rf.id
        self.save()

    def user_select(self, c2_id, stage):
        keep, rows = user_rule(self.store, c2_id, float(self.cfg["diameter_a"]))
        self.res.setdefault("user_rule", {})[str(c2_id)] = rows
        if len(keep) < 3:
            self.intervene(stage, "failure", f"USER_RULE keeps {len(keep)} classes of job {c2_id}", "")
            return None
        sel = self.prj.job(int(c2_id)).select(keep, note="initialmodel_diag: USER_RULE (a stand-in for a user's "
                                              "choice: centred, kept by autoselect's split)")
        self.res["stages"].append(self.job_record(sel, stage, time.time(), None, dict(classes=keep, rule="USER_RULE")))
        self.save()
        return sel

    def variants(self, which):
        d = self.res["diag"]
        d["panel"] = dict(select=6, initialmodel=8, refine3d=9)
        sel_user = None
        for v in which:
            t0 = time.time()
            try:
                if v == "seed1":
                    self.im_refine(v, 6, dict(seed=1))
                elif v in ("user", "user_particles"):
                    if sel_user is None:
                        sel_user = self.user_select(5, "select_user")
                    if sel_user is not None:
                        self.im_refine(v, sel_user.id, dict(start="particles") if v == "user_particles" else None)
                elif v == "particles":
                    self.im_refine(v, 6, dict(start="particles"))
                elif v == "start_check":
                    self.im_refine(v, 6, dict(start_check=True))
                elif v == "start_check_seed1":
                    self.im_refine(v, 6, dict(start_check=True, seed=1))
                elif v == "dedup_rule":
                    ps = self.step("dedup", "ParticleSets", None, inputs=dict(particles=["4"]),
                                   user=dict(remove_duplicates=True), suggest=False)
                    if ps is None or ps.status != "finished":
                        continue
                    c2 = self.step("class2d_dedup", "Class2D", ps.id, inputs=dict(particles=ps.id))
                    if c2 is None or c2.status != "finished":
                        continue
                    self.res["dedup"] = dict(particlesets=ps.id, class2d=c2.id)
                    sel = self.select("rule", c2, stage="select_dedup_rule")
                    if sel is not None:
                        self.im_refine(v, sel.id)
                elif v == "dedup_user":
                    c2 = (self.res.get("dedup") or {}).get("class2d")
                    if c2:
                        sel = self.user_select(c2, "select_dedup_user")
                        if sel is not None:
                            self.im_refine(v, sel.id)
            except Exception as e:                             # noqa: BLE001 - one variant's failure: the others go on
                self.intervene(v, "failure", f"harness: {type(e).__name__}: {e}", traceback.format_exc())
            (d.get(v) or {})["wall_s"] = round(time.time() - t0, 1)
            self.save()


def child(cmd, gpu, logf):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CELERIS_GPU_LOCKS="off")
    env.pop("CELERIS_QUEUE_GPUS", None)
    with open(logf, "a") as f:
        r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


REBUILD = """
import celeris as cel
from celeris import pipeline
p = cel.open(%r).store
for j in (2, 4):
    jj = p.job(j)
    if not jj.params.get("purged"):
        p.update_params(jj, purged=True)
    print("rebuild", jj.name, pipeline.rebuild(p, j, log=print), flush=True)
"""


def run_entry(panel_dir, out_dir, eid, gpu, which, tag=""):
    src = os.path.join(panel_dir, "projects", f"EMPIAR-{eid}")
    root = os.path.join(out_dir, f"EMPIAR-{eid}")
    logf = os.path.join(out_dir, f"diag_{eid}.log")
    if not os.path.exists(root):
        log(f"[{eid}] copying {src} -> {root}")
        shutil.copytree(src, root, symlinks=True,
                        ignore=shutil.ignore_patterns("scores_*.json", "e2e_jobs.log"))
    with open(os.path.join(root, "panel_config.json")) as f:
        cfg = json.load(f)
    cfg["model_dir"] = os.path.join(root, "models")
    with open(os.path.join(root, "panel_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    out = os.path.join(out_dir, f"diag_{eid}{tag}.json")
    if not os.path.exists(os.path.join(root, ".rebuilt")):
        t0 = time.time()
        rc = child([sys.executable, "-W", "ignore", "-c", REBUILD % root], gpu, logf)
        log(f"[{eid}] rebuild exit {rc} in {time.time() - t0:.0f} s")
        if rc:
            return
        open(os.path.join(root, ".rebuilt"), "w").close()
    b = Diag(cfg, root, out)
    b.variants(which)
    with open(os.path.join(panel_dir, "projects", f"EMPIAR-{eid}.json")) as f:
        pan = json.load(f)
    refs = {k: v.get("final") for k, v in (pan.get("branches") or {}).items() if k in ("tm", "deposited") and v.get("final")}
    b.res["references"] = refs
    jobs = sorted({int(v[k]) for v in b.res["diag"].values() for k in ("initialmodel", "refine3d") if v.get(k)}
                  | {int(x) for x in refs.values()})
    sc = pr.score_child(root, jobs, gpu, b)
    b.res["scores"] = sc
    vf = os.path.join(out_dir, f"views_{eid}{tag}.json")
    rc = child([sys.executable, "-W", "ignore", os.path.abspath(__file__), "views", root, "--jobs",
                ",".join(str(j) for j in jobs), "--out", vf], gpu, logf)
    if not rc and os.path.exists(vf):
        with open(vf) as f:
            b.res["views"] = json.load(f)
    b.res["purged_gb"] = round(pr.purge(root) / 1e9, 2)
    if os.path.exists(os.path.join(root, ".rebuilt")):       # (purged: the next run rebuilds)
        os.remove(os.path.join(root, ".rebuilt"))
    b.save()


def class2d_of(store, jid):
    """The Class2D job whose classes a map job's particles came from (the variant's), else 5."""
    j = store.job(jid)
    seen = 0
    while j is not None and seen < 12:
        seen += 1
        if j.type == "Class2D":
            return j.id
        if j.type == "Select" and j.params.get("source"):
            j = store.job(j.params["source"])
            continue
        nxt = j.params.get("class2d") or j.params.get("poses") or j.params.get("particles")
        if isinstance(nxt, list):
            nxt = nxt[0] if nxt else None
        try:
            j = store.job(int(nxt)) if nxt else None
        except (TypeError, ValueError):
            j = None
    return 5


def views_cmd(a):
    """classviews.match of each job's map against its Class2D's class averages."""
    import numpy as np
    import celeris as cel
    from celeris import classviews
    from celeris.jobinputs import map_paths
    from celeris.maputil import read_mrc
    store = cel.open(a.root).store
    out = {}
    for jid in [int(x) for x in a.jobs.split(",") if x]:
        try:
            j = store.job(jid)
            paths = map_paths(j, project=store)
            mp = paths.get("map") or paths.get("masked")
            vol, apix = read_mrc(mp)
            c2 = class2d_of(store, jid)
            cj = store.job(c2)
            imgs, capix = read_mrc(cj.find("classes.mrcs"))
            pops = np.bincount(store.table(cj, "particles").read(["cls"])["cls"], minlength=len(imgs))
            sym = str(store.summary_of(j).get("sym") or j.params.get("sym") or "C1")
            m = classviews.match(vol, apix, imgs, capix)
            out[str(jid)] = dict(job=jid, name=j.name, class2d=c2, sym=sym, map=mp,
                                 cc=[round(float(x), 4) for x in m["cc"]], particles=pops.tolist(),
                                 tilt=[round(float(x), 1) for x in m["tilt"]], rot=[round(float(x), 1) for x in m["rot"]])
            log(f"[views] {j.name}: median cc {np.median(m['cc']):.3f}")
        except Exception as e:                                 # noqa: BLE001
            out[str(jid)] = dict(job=jid, error=f"{type(e).__name__}: {e}", tb=traceback.format_exc()[-1500:])
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


def run_cmd(a):
    os.makedirs(a.out_dir, exist_ok=True)
    os.environ.setdefault("CELERIS_GPU_LOCKS", "off")
    os.environ["CELERIS_QUEUE_GPUS"] = a.gpu                   # the jobs run in processes of their own on this GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""                    # (Exclusive_Process: this process never opens it)
    which = tuple(x for x in a.variants.split(",") if x)
    for eid in a.ids:
        t0 = time.time()
        try:
            run_entry(os.path.abspath(a.panel_dir), os.path.abspath(a.out_dir), eid, a.gpu, which, a.tag)
        except Exception as e:                                 # noqa: BLE001 - the next entry goes on
            log(f"[{eid}] failed: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        log(f"[{eid}] done in {time.time() - t0:.0f} s")


def report_cmd(a):
    import numpy as np
    for f in sorted(glob.glob(os.path.join(a.out_dir, "diag_*.json"))):
        with open(f) as fh:
            r = json.load(fh)
        sc = {int(s["job"]): s for s in ((r.get("scores") or {}).get("rows") or []) if s.get("job")}
        vw = r.get("views") or {}
        print(f"\n## {r['dataset']} ({r['config']['sym']})")
        print("| variant | job | particles | resolution (A) | map-model FSC 0.5 (A) | CC_mask | classes cc kept (weighted) |"
              " all classes cc (median) |")
        print("|---|---|---|---|---|---|---|---|")
        stages = {s["job"]: s for s in r["stages"]}
        rows = [(k, v.get(x)) for k, v in r["diag"].items() for x in ("initialmodel", "refine3d") if v.get(x)]
        rows += [(f"ref_{k}", v) for k, v in (r.get("references") or {}).items()]
        for k, jid in rows:
            s, st, w = sc.get(int(jid), {}), stages.get(int(jid), {}), vw.get(str(jid), {})
            parts = (st.get("numbers") or {}).get("particles")
            kept = ""
            if w.get("cc"):
                cc, n = np.asarray(w["cc"]), np.asarray(w["particles"], float)
                sel = (r["diag"].get(k) or {}).get("select")
                kc = None
                if sel:
                    try:
                        import celeris as cel
                        kc = cel.open(os.path.join(a.out_dir, r["dataset"])).store.job(int(sel)).params.get("classes")
                    except Exception:                          # noqa: BLE001
                        kc = None
                m = np.zeros(len(cc), bool)
                if kc:
                    m[np.asarray(kc, int) - 1] = True
                else:
                    m[:] = True
                kept = f"{np.average(cc[m], weights=np.maximum(n[m], 1)):.3f}"
                allc = f"{np.median(cc):.3f}"
            else:
                allc = w.get("error", "")
            print(f"| {k} | {jid} | {parts} | {s.get('resolution_a')} | {s.get('mm_fsc05_a')} | {s.get('cc_mask')} | "
                  f"{kept} | {allc} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("panel_dir")
    r.add_argument("out_dir")
    r.add_argument("ids", nargs="+")
    r.add_argument("--gpu", required=True)
    r.add_argument("--variants", default=",".join(VARIANTS))
    r.add_argument("--tag", default="", help="suffix of diag_ID / views_ID json (a second run in the same copies)")
    v = sp.add_parser("views")
    v.add_argument("root")
    v.add_argument("--jobs", required=True)
    v.add_argument("--out", required=True)
    p = sp.add_parser("report")
    p.add_argument("out_dir")
    a = ap.parse_args()
    {"run": run_cmd, "views": views_cmd, "report": report_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()

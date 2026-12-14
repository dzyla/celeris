# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""E3, a fair initial-model comparison (records/benchmarks/initial-model-fair.md): cryoSPARC's and Celeris's
initial models of the same particles, each refined by the SAME downstream refinement (Celeris Refine3D at the tag here;
cryoSPARC homogeneous refinement in cs_homo), and each initial map scored on its own.

    python scripts/im_fair.py clone CASE                    # copy of the source project (catalog backup, job folders
                                                            # copied, data folders linked): the source is never written
    python scripts/im_fair.py im CASE SEED [--gpu 0]        # Celeris InitialModel at the tag, the source's settings, seed
    python scripts/im_fair.py csmap CASE NAME MAP.mrc       # cryoSPARC's ab initio map as a map job (the set's symmetry)
    python scripts/im_fair.py refine CASE START [--gpu 0]   # Refine3D (tag defaults + the set's symmetry) from START
                                                            # (a job label: im_s0 / cs_<name>)
    python scripts/im_fair.py score CASE [--gpu 0] [--files NAME=h1,h2 ...]   # every start and refinement vs the model
    python scripts/im_fair.py csexport CASE                 # the particles as a RELION .star + stacks for cryoSPARC

Environment: IMFAIR_ROOT (clones under IMFAIR_ROOT/<CASE>, rows.jsonl). Cases (CASES): the csbench sets (source
projects with the .star import, Class2D and InitialModel route) and the panel entries (source projects of the
panel rerun: Extract -> Class2D -> Select -> InitialModel -> Refine3D).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("IMFAIR_ROOT", "<run dir>")
SRC = os.environ.get("IMFAIR_SOURCES", "<sources>")      # folder with the source projects (csbench: lr/p, panel: projects)
REFS = os.environ.get("IMFAIR_REFS", "<refs>")           # deposited models

# particles = the job the refinements read; im = the source's InitialModel job (its settings and inputs are reused);
# symmetry = the source InitialModel's; model = the scoring model (deposited)
CASES = {
    "bgal": dict(src="csbench/bgal", particles=4, im=10, c2d=9, model="6cvm.cif", empiar="10204"),
    "t20s": dict(src="csbench/t20s", particles=4, im=10, c2d=9, model="3j9i.cif", empiar="10025"),
    "hcn1": dict(src="csbench/hcn1", particles=4, im=11, c2d=10, model="5u6o.cif", empiar="10081"),
    "10025": dict(src="panel/EMPIAR-10025", particles=6, im=8, model="panel:10025", empiar="10025"),
    "10028": dict(src="panel/EMPIAR-10028", particles=6, im=8, model="panel:10028", empiar="10028"),
    "10097": dict(src="panel/EMPIAR-10097", particles=6, im=8, model="panel:10097", empiar="10097"),
    "10216": dict(src="panel/EMPIAR-10216", particles=6, im=8, model="panel:10216", empiar="10216"),
    "10345": dict(src="panel/EMPIAR-10345", particles=6, im=8, model="panel:10345", empiar="10345"),
    "10444": dict(src="panel/EMPIAR-10444", particles=6, im=8, model="panel:10444", empiar="10444"),
    "10671": dict(src="panel/EMPIAR-10671", particles=6, im=8, model="panel:10671", empiar="10671"),
}


def log(*a):
    print(time.strftime("%F %T"), *a, flush=True)


def row(r):
    r = dict(r, t=time.strftime("%F %T"))
    with open(os.path.join(ROOT, "rows.jsonl"), "a") as f:
        f.write(json.dumps(r, default=str) + "\n")
    log("ROW", json.dumps(r, default=str))


def sym_of(case):
    """The set's symmetry: the source InitialModel's (the user's stated value in the source project)."""
    return _job_params(proot(case), CASES[case]["im"])[1]["sym"]


def proot(case):
    return os.path.join(ROOT, case)


def clone(a):
    c = CASES[a.case]
    src = os.path.join(SRC, c["src"])
    dst = proot(a.case)
    if os.path.exists(os.path.join(dst, "project.db")):
        log("exists", dst)
        return
    os.makedirs(os.path.join(dst, "jobs"))
    os.makedirs(os.path.join(dst, "data"))
    s, d = sqlite3.connect(f"file:{src}/project.db?mode=ro", uri=True), sqlite3.connect(f"{dst}/project.db")
    with d:
        s.backup(d)
    s.close()
    # jobs still running / queued in the source are not ours: marked cancelled in the copy
    with d:
        d.execute("UPDATE jobs SET status='cancelled' WHERE status IN ('running','queued','waiting')")
    d.close()
    for f in os.listdir(src):
        p = os.path.join(src, f)
        if os.path.isfile(p) and not f.startswith(("project.db", ".catalog")):
            shutil.copy2(p, dst)
    need = {int(c["particles"]), int(c["im"])}           # the lineage the new jobs read: copied; other jobs: links
    for j in sorted(os.listdir(os.path.join(src, "jobs"))):
        sp = os.path.join(src, "jobs", j)
        if j[:3].isdigit() and int(j[:3]) <= max(need):
            shutil.copytree(sp, os.path.join(dst, "jobs", j), symlinks=True)
        else:
            os.symlink(os.path.realpath(sp), os.path.join(dst, "jobs", j))
    for x in sorted(os.listdir(os.path.join(src, "data"))):
        os.symlink(os.path.realpath(os.path.join(src, "data", x)), os.path.join(dst, "data", x))
    row(dict(case=a.case, step="clone", source=c["src"]))


def _job_params(prj, jid):
    con = sqlite3.connect(f"file:{prj}/project.db?mode=ro", uri=True)
    r = con.execute("SELECT type, params, inputs FROM jobs WHERE id=?", (jid,)).fetchone()
    con.close()
    return r[0], json.loads(r[1] or "{}"), json.loads(r[2] or "[]")


def _find(prj, label):
    for _, r in prj.jobs().iterrows():
        if r.get("label") == label and r.get("status") == "finished":
            return prj.job(int(r["id"]))
    return None


def im(a):
    import celeris as cel
    c = CASES[a.case]
    prj = cel.open(proot(a.case))
    label = f"{'imd' if a.defaults else 'im'}_s{a.seed}"
    if _find(prj, label):
        log("done already", label)
        return
    typ, params, inputs = _job_params(proot(a.case), c["im"])
    keep = {k: v for k, v in params.items() if k not in ("gpus", "seed", "version")}
    from celeris import jobs as J
    fields = set(J.InitialModelSettings.__dataclass_fields__)
    dropped = sorted(set(keep) - fields)
    keep = {k: v for k, v in keep.items() if k in fields}
    src_in = int(inputs[0])
    if c.get("c2d"):          # the source's Class2D tables are purged: Class2D again at the tag, its settings (once)
        c2 = _find(prj, "c2d_tag")
        if c2 is None:
            _, p2, i2 = _job_params(proot(a.case), c["c2d"])
            f2 = set(J.Class2DSettings.__dataclass_fields__)
            k2 = {k: v for k, v in p2.items() if k in f2 and k not in ("gpus", "version")}
            t2 = time.time()
            c2 = prj.run("Class2D", particles=int(i2[0]), gpus=str(a.gpu), label="c2d_tag", log=False, **k2)
            row(dict(case=a.case, step="class2d", job=c2.id, status=c2.status, wall_s=round(time.time() - t2, 1),
                     source_job=c["c2d"]))
        src_in = c2.id
    t0 = time.time()
    if a.defaults:            # the tag's defaults: only the symmetry, the input and the seed are set
        keep = dict(sym=keep["sym"])
    r = prj.run("InitialModel", class2d=src_in, seed=int(a.seed), gpus=str(a.gpu), label=label, log=False,
                **keep)
    sm = r.summary or {}
    row(dict(case=a.case, step="im", seed=a.seed, job=r.id, status=r.status, wall_s=round(time.time() - t0, 1),
             seconds=sm.get("seconds"), resolution_a=sm.get("resolution_a"), source_job=c["im"],
             settings=keep, defaults=bool(a.defaults),
             settings_dropped=dropped, host=os.uname().nodename))


def csmap(a):
    import celeris as cel
    c = CASES[a.case]
    prj = cel.open(proot(a.case))
    label = f"cs_{a.name}"
    if _find(prj, label):
        log("done already", label)
        return
    # the map's own symmetry: cryoSPARC's ab initio ran in C1 (panel: its default; csbench: as recorded per job), so
    # Refine3D puts it into the set's symmetry frame as it does for any C1 start
    r = prj.run("ImportMap", path=os.path.abspath(a.map), sym=a.map_sym, label=label, log=False)
    row(dict(case=a.case, step="csmap", name=a.name, job=r.id, status=r.status))


def refine(a):
    import celeris as cel
    c = CASES[a.case]
    prj = cel.open(proot(a.case))
    start = _find(prj, a.start)
    if start is None:
        raise SystemExit(f"no finished start {a.start}")
    label = f"ref_{a.start}"
    if _find(prj, label):
        log("done already", label)
        return
    t0 = time.time()
    r = prj.run("Refine3D", particles=int(c["particles"]), reference=start.id, sym=sym_of(a.case), gpus=str(a.gpu),
                label=label, log=False)
    sm = r.summary or {}
    row(dict(case=a.case, step="refine", start=a.start, job=r.id, status=r.status, wall_s=round(time.time() - t0, 1),
             seconds=sm.get("seconds"), resolution_a=sm.get("resolution_a"),
             resolution_interp_a=sm.get("resolution_interp_a"), particles=sm.get("particles"),
             host=os.uname().nodename))


def _model(c):
    if c["model"].startswith("panel:"):
        pj = json.load(open(os.path.join(REFS, "panel.json")))
        e = [x for x in pj["entries"] if str(x.get("id")) == c["model"].split(":")[1]][0]
        return e["scoring_model"]["path"]
    return os.path.join(REFS, c["model"])


def score(a):
    import celeris as cel
    sys.path.insert(0, HERE)
    import e2e_bench
    c = CASES[a.case]
    prj = cel.open(proot(a.case))
    jobs = []
    for _, r in prj.jobs().iterrows():
        lab = str(r.get("label") or "")
        if r.get("status") == "finished" and (lab.startswith(("im_s", "imd_s", "cs_", "ref_"))):
            jobs.append(int(r["id"]))
    files = []
    for _, r in prj.jobs().iterrows():           # map jobs without halves (cryoSPARC starts): the map as both halves
        lab = str(r.get("label") or "")
        if r.get("status") == "finished" and lab.startswith("cs_"):
            j = prj.job(int(r["id"]))
            try:
                j.half_maps()
            except Exception:                                  # noqa: BLE001
                import glob
                m = sorted(glob.glob(os.path.join(j.path, "**", "*map.mrc"), recursive=True))
                jobs.remove(int(r["id"]))
                if m:
                    files.append(f"{lab}={m[0]},{m[0]}")
    files += a.files or []
    hp = os.path.join(proot(a.case), "cs_homo.jsonl")      # cryoSPARC homogeneous refinements of this case's starts
    if os.path.exists(hp):
        seen = {}
        for l in open(hp):
            r = json.loads(l)
            seen[r["name"]] = f"{r['name']}={r['h1']},{r['h2']}"
        files += list(seen.values())
    out = os.path.join(proot(a.case), "e3_score.json")
    res = e2e_bench.score(dict(model=_model(c), bands=[[12, 8], [8, 5], [5, 4], [4, 3.5]]), proot(a.case), jobs,
                          files, out, hold=False)
    labels = {int(r["id"]): r.get("label") for _, r in prj.jobs().iterrows()}
    for rr in res["rows"]:
        rr["label"] = labels.get(rr.get("job")) or rr.get("name")
    json.dump(res, open(out, "w"), indent=1, default=float)
    row(dict(case=a.case, step="score", rows=[{k: v for k, v in rr.items() if k in (
        "label", "job", "resolution_a", "mm_fsc05_a", "hand_mirrored", "cc_mask", "mm_12_8", "mm_8_5", "mm_5_4")}
        for rr in res["rows"]]))


def csexport(a):
    """The refinements' particles for cryoSPARC: a RELION .star (CTF, no poses) with the images copied once into
    float32 stacks of this folder (white protein, as written by the source Extract), names relative to cs/stacks/;
    the starts (Celeris InitialModel maps, cryoSPARC's map) copied beside them. Same rows as Refine3D reads."""
    import glob
    import numpy as np
    import celeris as cel
    from celeris.export import relion_export_blocks
    from celeris.star import write_star
    sys.path.insert(0, HERE)
    from heldout_refine import _restack, _degenerate
    c = CASES[a.case]
    prj = cel.open(proot(a.case))
    st = prj.store
    b, notes = relion_export_blocks(st, st.job(int(c["particles"])))
    p = b["particles"]
    p = p.drop(columns=[x for x in p.columns if x.startswith(("rlnAngle", "rlnOrigin")) or x in (
        "rlnClassNumber", "rlnRandomSubset")])

    def absolute(name):
        k, f = name.split("@", 1)
        return f"{k}@{f if os.path.isabs(f) else os.path.normpath(os.path.join(st.root, f))}"
    p["rlnImageName"] = [absolute(x) for x in p["rlnImageName"]]
    out = os.path.join(proot(a.case), "cs")
    apix = float(b["optics"]["rlnImagePixelSize"].iloc[0])
    sign = None
    if any("dark protein" in n for n in notes):
        sign = -np.ones(len(p), np.float32)
    if any(not n.split("@", 1)[1].endswith((".mrcs", ".mrc")) for n in p["rlnImageName"]):
        # compact stacks (int8 / zstd): Celeris's ExportParticles writes them as MRC (float32), then the same copy
        ex = _find(prj, "cs_export") or prj.run("ExportParticles", particles=int(c["particles"]), format="relion",
                                                 stacks="copy", precision="float32", label="cs_export", log=False)
        stars = sorted(glob.glob(os.path.join(ex.path, "**", "*.star"), recursive=True))
        from celeris.star import read_star
        eb = read_star(stars[0])
        ep = eb["particles"]
        base = os.path.dirname(stars[0])
        ep["rlnImageName"] = [f"{n.split('@', 1)[0]}@{os.path.normpath(os.path.join(base, n.split('@', 1)[1]))}"
                              for n in ep["rlnImageName"]]
        if len(ep) != len(p):
            raise SystemExit(f"export holds {len(ep)} rows, the particle job {len(p)}")
        p["rlnImageName"] = list(ep["rlnImageName"])
        notes = notes + [f"images through ExportParticles {ex.name} (compact source stacks)"]
    bad = _degenerate(list(p["rlnImageName"]))
    if bad:
        p = p.drop(index=bad).reset_index(drop=True)
    q = p.copy()
    q["rlnImageName"] = [f"{n.split('@', 1)[0]}@{os.path.basename(n.split('@', 1)[1])}" for n in q["rlnImageName"]]
    b["particles"] = q
    write_star(os.path.join(out, "particles_cs.star"), b)
    maps = {}
    for _, r in prj.jobs().iterrows():
        lab = str(r.get("label") or "")
        if r.get("status") == "finished" and (lab.startswith(("im_s", "imd_s")) or lab == "cs_c1"):
            j = prj.job(int(r["id"]))
            m = sorted(glob.glob(os.path.join(j.path, "maps", "*map.mrc")))
            m = [x for x in m if "half" not in x] or m
            if m:
                dst = os.path.join(out, f"start_{lab}.mrc")
                shutil.copy(m[0], dst)
                maps[lab] = dict(file=os.path.basename(dst), apix=float(cel.read_mrc(m[0])[1]))
    json.dump(dict(case=a.case, sym=sym_of(a.case), particles=len(q), apix=apix, notes=notes, degenerate_removed=len(bad),
                   maps=maps), open(os.path.join(out, "cs_inputs.json"), "w"), indent=1)
    row(dict(case=a.case, step="csexport", particles=len(q), degenerate_removed=len(bad), maps=sorted(maps), notes=notes))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["clone", "im", "csmap", "refine", "score", "csexport"])
    ap.add_argument("case")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("arg2", nargs="?")
    ap.add_argument("--gpu", default="auto")   # auto: the GPU the cluster gave the job
    ap.add_argument("--files", nargs="*")
    ap.add_argument("--map-sym", default="C1", help="csmap: the symmetry the map was made in")
    ap.add_argument("--defaults", action="store_true", help="im: the tag's InitialModel defaults (sym only)")
    a = ap.parse_args()
    if a.cmd == "im":
        a.seed = int(a.arg)
    elif a.cmd == "csmap":
        a.name, a.map = a.arg, a.arg2
    elif a.cmd == "refine":
        a.start = a.arg
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()

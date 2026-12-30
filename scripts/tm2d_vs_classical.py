# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Template route (TemplateMatch) against the classical route (Pick -> 2D -> ab initio) from the same movies to a final
map, timed on one GPU (records/benchmarks/tm2d-vs-classical.md). The chains themselves are scripts/e2e_bench.py
(arms "default" = classical and "tm" = template route, the config's curate / extract_2d / class2d / extract_full keys
fixing the route); this script adds what the comparison needs around them.

    # the pre-registered omit region: 12 contiguous residues of the template model by the record's rule
    python scripts/tm2d_vs_classical.py omit-select MODEL.pdb [--window 12]
    # the template model: protein only (no ligands, ions, waters), the omit residues removed in every chain
    python scripts/tm2d_vs_classical.py template-model MODEL.pdb OUT.pdb --omit 705-716
    # the omit sphere (x, y, z, r; A from the model's centre = the template map's centre) around those residues
    python scripts/tm2d_vs_classical.py omit-sphere MODEL.pdb --omit 705-716 --chain A [--pad 0.2]
    # the timed run: waits for --not-before and a clean host, then runs the command (e2e_bench.py run ...) while a
    #   sampler writes the host's load every --every s (other processes' CPU, other GPU processes, memory, disk)
    python scripts/tm2d_vs_classical.py timed --samples S.jsonl --status STATUS.txt --not-before 22:30 \
        --gpu-uuid GPU-... --root PROJECT [--max-other-cores 2] -- python scripts/e2e_bench.py run ...
    # per-residue Q-scores of the evaluation model docked into each map (the omit residues, a ligand, all protein)
    python scripts/tm2d_vs_classical.py omit-score --root PROJECT --jobs 12 20 --model MODEL_E.pdb --omit 705-716 \
        --ligand PTQ --out omit.json [--map NAME=half1.mrc,half2.mrc]
    # TemplateMatch on phase-randomised copies of N micrographs (and on the same micrographs as they are), with the
    #   template job's own template and settings: picks on noise
    python scripts/tm2d_vs_classical.py nulls --root PROJECT --tm-job 9 --n 30 --out-dir DIR --gpu 0
    # the record: e2e result + scores + omit scores + samples + nulls -> one JSON (paths removed) and the tables
    python scripts/tm2d_vs_classical.py record --e2e RESULT.json --omit omit.json --samples S.jsonl \
        --nulls DIR --case K1 --out records/data/tm2d-vs-classical.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

# stages of e2e_bench.py's result, by arm (the template-bias Reconstruct is a control, not part of the route)
SHARED = ("import", "motion", "curate")
ARM_C = ("pick", "extract", "class2d", "select_auto", "initialmodel_auto", "reextract_auto", "refine3d_auto",
         "ctfrefine_auto_2", "refine3d_auto_3")
ARM_T = ("tm_pick", "tm_extract", "tm_refine3d", "ctfrefine_tm_2", "refine3d_tm_3")
CONTROLS = ("tm_reconstruct",)
GPU_OTHER_MIB = 1024.0            # another process with at least this much GPU memory is other work on the GPU


def _range(spec: str) -> tuple[int, int]:
    a, b = spec.split("-")
    return int(a), int(b)


# ------------------------------------------------------------------------------------------------ models
def omit_select(a):
    """Windows of `window` contiguous residues of chain A whose mean C-alpha neighbour count (10 A, all chains) is in
    the lowest quarter of the chain's residues, with no atom within 8 A of another chain's protein atom and every
    C-alpha >= 12 A from a ligand or ion: the one with the lowest mean B-factor (an ordered surface segment, away
    from interfaces and the ligand site)."""
    import gemmi
    import numpy as np
    st = gemmi.read_structure(a.model)
    m = st[0]
    ns = gemmi.NeighborSearch(m, st.cell, 6).populate()
    prot = lambda r: r.het_flag != "H"                                       # noqa: E731
    allca = np.array([r["CA"][0].pos.tolist() for ch in m for r in ch if prot(r) and r.find_atom("CA", "*")])
    het = np.array([at.pos.tolist() for ch in m for r in ch if r.het_flag == "H" and r.name not in ("HOH", "WAT")
                    for at in r])
    ch0 = m[a.chain]
    rows = []
    for r in ch0:
        if not prot(r) or not r.find_atom("CA", "*"):
            continue
        ca = np.array(r["CA"][0].pos.tolist())
        nb = int((np.linalg.norm(allca - ca, axis=1) < 10).sum())
        iface = any(mk.to_cra(m).chain.name != a.chain and mk.to_cra(m).residue.het_flag != "H"
                    for at in r for mk in ns.find_atoms(at.pos, "\0", radius=8))
        dl = float(np.min(np.linalg.norm(het - ca, axis=1))) if len(het) else 1e9
        rows.append((r.seqid.num, r.name, nb, iface, dl, float(np.mean([at.b_iso for at in r]))))
    q25 = float(np.percentile([x[2] for x in rows], 25))
    best = []
    w = a.window
    for i in range(len(rows) - w + 1):
        s = rows[i:i + w]
        if s[-1][0] - s[0][0] != w - 1:
            continue
        if np.mean([x[2] for x in s]) <= q25 and not any(x[3] for x in s) and all(x[4] >= 12 for x in s):
            best.append(dict(first=s[0][0], last=s[-1][0], mean_b=round(float(np.mean([x[5] for x in s])), 1),
                             mean_neighbours=round(float(np.mean([x[2] for x in s])), 1),
                             residues="".join(gemmi.find_tabulated_residue(x[1]).one_letter_code.upper() for x in s)))
    best.sort(key=lambda d: d["mean_b"])
    out = dict(rule=omit_select.__doc__.split("\n")[0], neighbour_q25=q25, model_mean_b=round(float(np.mean(
        [x[5] for x in rows])), 1), windows=len(best), chosen=best[0] if best else None, next=best[1:5])
    print(json.dumps(out, indent=1))


def template_model(a):
    """Protein only (ligands, ions, waters removed), the omit residues removed from every chain."""
    import gemmi
    lo, hi = _range(a.omit)
    st = gemmi.read_structure(a.model)
    st.remove_ligands_and_waters()
    st.remove_empty_chains()
    n = 0
    for ch in st[0]:
        for i in range(len(ch) - 1, -1, -1):
            if lo <= ch[i].seqid.num <= hi:
                del ch[i]
                n += 1
    st.setup_entities()
    st.write_pdb(a.out)
    print(json.dumps(dict(removed_residues=n, chains=[c.name for c in st[0]], out=os.path.basename(a.out))))


def omit_sphere(a):
    """(x, y, z, r) of a sphere holding the omit residues of one chain: centre their centroid relative to the centre of
    all protein atoms (the symmetric model's centre: the template map's centre), r the farthest atom + pad x r."""
    import gemmi
    import numpy as np
    lo, hi = _range(a.omit)
    st = gemmi.read_structure(a.model)
    m = st[0]
    prot = np.array([at.pos.tolist() for ch in m for r in ch if r.het_flag != "H" for at in r])
    seg = np.array([at.pos.tolist() for r in m[a.chain] if lo <= r.seqid.num <= hi for at in r])
    c = seg.mean(0)
    r = float(np.linalg.norm(seg - c, axis=1).max())
    x, y, z = (c - prot.mean(0)).tolist()
    print(json.dumps(dict(omit_sphere=[round(x, 2), round(y, 2), round(z, 2), round(np.ceil(r * (1 + a.pad)), 1)],
                          farthest_atom_a=round(r, 2))))


# ------------------------------------------------------------------------------------------------ timed run
def _proc_table():
    """{pid: (ppid, cpu ticks, cmdline, uid)} of every process."""
    out = {}
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            with open(f"/proc/{d}/stat") as f:
                st = f.read()
            rest = st[st.rfind(")") + 2:].split()
            ppid, ticks = int(rest[1]), int(rest[11]) + int(rest[12])
            with open(f"/proc/{d}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")[:300]
            uid = os.stat(f"/proc/{d}").st_uid
            out[int(d)] = (ppid, ticks, cmd, uid)
        except (OSError, ValueError, IndexError):
            continue
    return out


def _ours(tab, root_pid, marks):
    """Pids of root_pid's descendants and of processes whose command line names one of marks (the project: the
    queue's job processes), with their descendants."""
    kids = {}
    for p, (pp, *_r) in tab.items():
        kids.setdefault(pp, []).append(p)
    seeds = {root_pid, os.getpid()} | {p for p, v in tab.items() if any(m in v[2] for m in marks)}
    out, todo = set(), list(seeds)
    while todo:
        p = todo.pop()
        if p in out:
            continue
        out.add(p)
        todo += kids.get(p, [])
    return out


def _gpu_state(uuid):
    q = subprocess.run(["nvidia-smi", f"--id={uuid}", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,"
                        "clocks.sm,power.draw", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,"
                           "nounits"], capture_output=True, text=True)
    util = [x.strip() for x in q.stdout.strip().split(",")] if q.stdout.strip() else []
    procs = []
    for line in apps.stdout.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        if len(f) == 3 and f[0] == uuid:
            procs.append((int(f[1]), float(f[2]) if f[2].replace(".", "").isdigit() else 0.0))
    return util, procs


def _meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0]) / 1048576
    return d


def _disk_busy():
    """{device: ms spent doing I/O} (to compute utilisation between samples)."""
    import re
    out = {}
    with open("/proc/diskstats") as f:
        for line in f:
            p = line.split()
            if len(p) > 13 and re.fullmatch(r"nvme\d+n\d+|sd[a-z]+", p[2]):
                out[p[2]] = int(p[12])
    return out


class Sampler:
    def __init__(self, uuid, root_pid, marks):
        self.uuid, self.root_pid, self.marks = uuid, root_pid, marks
        self.tck = os.sysconf("SC_CLK_TCK")
        self.prev = None

    def sample(self):
        t = time.time()
        tab = _proc_table()
        disk = _disk_busy()
        mine = _ours(tab, self.root_pid, self.marks)
        row = dict(t=round(t, 1), load1=os.getloadavg()[0])
        if self.prev is not None:
            t0, tab0, disk0 = self.prev
            dtt = max(t - t0, 1e-3)
            other, own, top = 0.0, 0.0, {}
            for p, v in tab.items():
                if p in tab0:
                    c = max(v[1] - tab0[p][1], 0) / self.tck / dtt
                    if p in mine:
                        own += c
                    else:
                        other += c
                        if c > 0.2:
                            top[p] = (round(c, 2), v[2][:80], v[3])
            row.update(other_cores=round(other, 2), own_cores=round(own, 2),
                       other_top=sorted(top.values(), key=lambda x: -x[0])[:5],
                       disk_util={k: round(min(1.0, (disk[k] - disk0.get(k, disk[k])) / 1000 / dtt), 3)
                                  for k in disk})
        util, procs = _gpu_state(self.uuid)
        # another process holding >= 1 GB of the GPU is other work (the ledger's foreign_min_gb); the desktop's own
        # small GPU clients (remote desktop, settings: tens to hundreds of MiB) are listed apart
        row.update(gpu=util, gpu_other=[(p, m) for p, m in procs if p not in mine and m >= GPU_OTHER_MIB],
                   gpu_other_small=[(p, m) for p, m in procs if p not in mine and m < GPU_OTHER_MIB],
                   gpu_own_mib=round(sum(m for p, m in procs if p in mine), 0))
        mi = _meminfo()
        row.update(mem_avail_gb=round(mi.get("MemAvailable", 0), 1))
        self.prev = (t, tab, disk)
        return row


def _clean(rows, max_other):
    rs = [r for r in rows if "other_cores" in r]
    return bool(rs) and all(r["other_cores"] <= max_other for r in rs) and not any(r["gpu_other"] for r in rs)


def timed(a):
    """Wait for --not-before and a clean host (other processes <= --max-other-cores for a minute, no other process
    on the GPU), then run the command, sampling every --every s until it ends."""
    marks = [os.path.abspath(a.root)]

    def status(msg):
        with open(a.status, "a") as f:
            f.write(f"{dt.datetime.now():%F %T} {msg}\n")
        print(msg, flush=True)

    if a.not_before:
        hh, mm = (int(x) for x in a.not_before.split(":"))
        now = dt.datetime.now()
        start = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if a.day:
            start = start.replace(day=int(a.day))
        if start > now:
            status(f"waiting until {start:%F %H:%M}")
            time.sleep((start - now).total_seconds())
    s = Sampler(a.gpu_uuid, os.getpid(), marks)
    status("checking the host is clean" if not a.no_gate else "no clean-host gate (--no-gate: an untimed run)")
    while not a.no_gate:
        s.prev = None
        rows = []
        for _ in range(7):
            rows.append(s.sample())
            time.sleep(10)
        if _clean(rows, a.max_other_cores):
            break
        last = rows[-1]
        status(f"not clean: other cores {last.get('other_cores')}, top {last.get('other_top')}, "
               f"other GPU processes {last.get('gpu_other')}; checking again in 5 min")
        time.sleep(300)
    status("clean: starting " + " ".join(a.command))
    with open(a.samples, "a") as f:
        f.write(json.dumps(dict(start=time.time(), cmd=a.command, host=os.uname().nodename, cpu=_cpu_model(),
                                gpu=_gpu_name(a.gpu_uuid), disks=_disks(a.root))) + "\n")
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    p = subprocess.Popen(cmd)
    s = Sampler(a.gpu_uuid, p.pid, marks)
    with open(a.samples, "a") as f:
        while p.poll() is None:
            f.write(json.dumps(s.sample()) + "\n")
            f.flush()
            time.sleep(a.every)
    status(f"command ended: exit code {p.returncode}")
    rc = p.returncode
    if a.check_e2e:
        bad = e2e_problems(a.check_e2e)
        if bad:
            status("FAILED: " + "; ".join(bad))
            rc = rc or 3
    sys.exit(rc)


def e2e_problems(path) -> list:
    """What makes an e2e_bench.py result unusable: no file, a failed stage, an arm without its final map."""
    if not os.path.exists(path):
        return [f"no result file {os.path.basename(path)}"]
    with open(path) as f:
        res = json.load(f)
    bad = [f"{i['stage']}: {i['what'][:200]}" for i in res.get("interventions", []) if i.get("kind") == "failure"]
    br = res.get("branches") or {}
    for arm in res.get("arms") or []:
        key = "auto" if arm == "default" else arm
        if not (br.get(key) or {}).get("final"):
            bad.append(f"arm {arm}: no final map")
    return bad


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            name = next(line.split(":", 1)[1].strip() for line in f if line.startswith("model name"))
        return dict(model=name, threads=os.cpu_count())
    except (OSError, StopIteration):
        return {}


def _gpu_name(uuid):
    q = subprocess.run(["nvidia-smi", f"--id={uuid}", "--query-gpu=name,driver_version,memory.total,power.limit",
                        "--format=csv,noheader"], capture_output=True, text=True)
    return q.stdout.strip()


def _disks(root):
    """The file system and device of the project (and so of its movies, micrographs and stacks)."""
    q = subprocess.run(["df", "--output=source,fstype,size", root], capture_output=True, text=True)
    return q.stdout.strip().splitlines()[-1] if q.stdout.strip() else ""


# ------------------------------------------------------------------------------------------------ omit score
def omit_score(a):
    """Per-residue Q-scores (modelval.validate) of the evaluation model docked into each map (the half maps'
    average; denmod_eval.dock, both hands): the omit residues of every chain, the ligand, and all protein residues."""
    import numpy as np
    import celeris as cel
    from celeris import gpu, modelval
    from denmod_eval import dock
    from celeris.cli import _hold_gpus
    held = _hold_gpus(list(range(max(1, gpu.count()))), 1)
    if held:
        gpu.set_device(gpu.device(held[0]))
    lo, hi = _range(a.omit)
    model = modelval.read_model(a.model)
    model = modelval.subset(model, ~np.isin(model.resname.astype(str), ("HOH", "WAT", "DOD")))
    prj = cel.open(a.root)
    items = []
    for jid in a.jobs:
        j = prj.job(int(jid))
        h1, h2, apix = j.half_maps()
        items.append((dict(job=j.id, name=j.name, type=j.type), h1, h2, apix))
    for spec in a.map or []:
        name, paths = spec.split("=", 1)
        p = paths.split(",")
        h1, apix = cel.read_mrc(p[0])
        h2 = cel.read_mrc(p[1])[0] if len(p) > 1 else h1
        items.append((dict(job=None, name=name), h1, h2, apix))
    rows = []
    for head, h1, h2, apix in items:
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        avg = 0.5 * (h1 + h2)
        notes = []
        md = dock(model, avg, float(apix), None, log=lambda *x: notes.append(" ".join(str(y) for y in x)))
        r = modelval.validate(avg, md, float(apix), h1, h2, q=True, log=lambda *x: None)
        ids, qr = r["q_residue"]
        ids = np.asarray(ids).astype(str)
        parts = np.array([i.split(":") for i in ids])
        num = parts[:, 1].astype(int)
        name = parts[:, 2]
        is_prot = ~np.isin(name, (a.ligand, "MG", "NA", "HOH"))
        om = is_prot & (num >= lo) & (num <= hi)
        lig = name == a.ligand
        q_all = float(np.nanmean(qr[is_prot]))
        row = dict(head, apix=round(float(apix), 4), hand_mirrored="flipped True" in " ".join(notes),
                   q_protein=round(q_all, 4), q_omit=round(float(np.nanmean(qr[om])), 4),
                   q_omit_per_chain={c: round(float(np.nanmean(qr[om & (parts[:, 0] == c)])), 4)
                                     for c in sorted(set(parts[om, 0]))},
                   q_ligand=round(float(np.nanmean(qr[lig])), 4) if lig.any() else None,
                   q_ligand_per_copy={c: round(float(np.nanmean(qr[lig & (parts[:, 0] == c)])), 4)
                                      for c in sorted(set(parts[lig, 0]))},
                   omit_residues=int(om.sum()), mm_fsc05_masked_a=r["summary"].get("map_model_masked_0.5_a"))
        row["omit_ratio"] = round(row["q_omit"] / q_all, 4) if q_all else None
        row["ligand_ratio"] = round(row["q_ligand"] / q_all, 4) if row["q_ligand"] is not None and q_all else None
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        json.dump(dict(model=os.path.basename(a.model), omit=a.omit, ligand=a.ligand, rows=rows), f, indent=1)
    if not rows or any(r["omit_residues"] == 0 for r in rows):
        sys.exit("omit-score: no map scored, or a map without the omit residues")


# ------------------------------------------------------------------------------------------------ null images
def nulls(a):
    """tm2d_audit.py run on --n micrographs of the TemplateMatch job (evenly spaced in movie order), phase-randomised
    (seed 0) and as they are, with that job's template file and settings."""
    import celeris as cel
    prj = cel.open(a.root)
    tm = prj.job(int(a.tm_job))
    s = tm.settings
    mjob = prj.job(int(tm.params["micrographs"]))
    while mjob.type != "MotionCtf":
        mjob = prj.job(int(mjob.params["micrographs"]))
    mics = mjob.micrographs()
    mics = mics.sort_values("movie_id").reset_index(drop=True)
    step = max(1, len(mics) // a.n)
    pick = mics.iloc[::step].head(a.n)
    keep = ("sym", "res_a", "angle_step", "psi_step", "defocus_range_a", "defocus_step_a", "mode", "diameter_a",
            "omit_sphere", "false_positives", "min_dist_frac", "stage_cuts", "near_misses", "bfactor")
    meta = dict(mics=[dict(stem=str(r.stem), movie_id=int(r.movie_id), path=os.path.join(prj.root, r.path),
                           apix=float(r.apix), du=float(r.defocus_u), dv=float(r.defocus_v),
                           angle=float(r.defocus_angle)) for r in pick.itertuples()],
                optics=dict(voltage_kv=float(mjob.params.get("kv") or 300), cs_mm=float(mjob.params.get("cs_mm") or 2.7),
                            q0=float(mjob.params.get("amp_contrast") or 0.1)),
                template=s["template_file"], template_apix=None,
                settings_audit={k: (list(s[k]) if isinstance(s[k], (list, tuple)) else s[k]) for k in keep if k in s})
    os.makedirs(a.out_dir, exist_ok=True)
    mp = os.path.join(a.out_dir, "meta.json")
    with open(mp, "w") as f:
        json.dump(meta, f, indent=1)
    audit = os.path.join(HERE, "tm2d_audit.py")
    hold = [sys.executable, os.path.join(HERE, "tm2d_showcase.py"), "gpu-hold", str(a.gpu), "tm2dvc-nulls", "--"]
    for name, extra in (("real", []), ("null_phase_s0", ["--null", "phase", "--seed", "0"])):
        cmd = hold + [sys.executable, audit, "run", mp, os.path.join(a.out_dir, name)] + extra
        print(" ".join(cmd), flush=True)
        with open(os.path.join(a.out_dir, name + ".log"), "a") as f:
            rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=False).returncode
        got = len(glob.glob(os.path.join(a.out_dir, name, "*.npz")))
        if rc or got < len(meta["mics"]):
            sys.exit(f"nulls: {name} ended with exit code {rc}, {got} of {len(meta['mics'])} micrographs searched "
                     f"(log {name}.log)")


def _null_counts(d):
    import numpy as np
    out = {}
    for name in ("real", "null_phase_s0"):
        rows = []
        for fn in sorted(glob.glob(os.path.join(d, name, "*.npz"))):
            z = np.load(fn)
            rows.append(dict(picks=int((z["z"] >= z["thr"]).sum()), threshold=round(float(z["thr"]), 3),
                             z_max=round(float(z["z"].max()), 2) if len(z["z"]) else None))
        if rows:
            pk = [r["picks"] for r in rows]
            out[name] = dict(micrographs=len(rows), picks=int(sum(pk)), per_micrograph_mean=round(float(np.mean(pk)), 3),
                             per_micrograph_max=int(max(pk)), threshold_median=float(np.median([r["threshold"]
                                                                                                 for r in rows])),
                             z_max=max((r["z_max"] or 0) for r in rows))
    return out


# ------------------------------------------------------------------------------------------------ record
def _stage_table(res, samples):
    by = {s["stage"]: s for s in res.get("stages", [])}
    meta = next((r for r in samples if "start" in r), {})
    srows = [r for r in samples if "load1" in r]

    def load(rec):
        p = rec.get("_run") or {}
        t0, t1 = p.get("run_started"), p.get("run_finished")
        rs = [r for r in srows if t0 and t1 and t0 <= r["t"] <= t1 and "other_cores" in r]
        bracket = False
        if not rs and t0 and t1:                    # a job shorter than the sampling step: the samples either side
            before = [r for r in srows if r["t"] < t0 and "other_cores" in r][-1:]
            after = [r for r in srows if r["t"] > t1 and "other_cores" in r][:1]
            rs, bracket = before + after, True
        if not rs:
            return None
        return dict(samples=len(rs), other_cores_mean=round(sum(r["other_cores"] for r in rs) / len(rs), 2),
                    other_cores_max=max(r["other_cores"] for r in rs),
                    gpu_other_seen=any(r["gpu_other"] for r in rs),
                    load1_mean=round(sum(r["load1"] for r in rs) / len(rs), 1),
                    mem_avail_min_gb=min(r["mem_avail_gb"] for r in rs),
                    clean=all(r["other_cores"] <= 2.0 for r in rs) and not any(r["gpu_other"] for r in rs),
                    from_neighbouring_samples=bracket)

    def arm(names):
        rows = []
        for n in names:
            rec = by.get(n)
            if rec is None:
                rows.append(dict(stage=n, missing=True))
                continue
            rows.append(dict(stage=n, job=rec["job"], type=rec["type"], status=rec["status"], seconds=rec["seconds"],
                             queue_wait_s=rec.get("queue_wait_s"), gpus=rec.get("gpus"), gpu_hours=rec.get("gpu_hours"),
                             numbers=rec.get("numbers"), host_load=load(rec)))
        sec = sum(r.get("seconds") or 0 for r in rows)
        gh = sum(r.get("gpu_hours") or 0 for r in rows)
        return dict(stages=rows, seconds=round(sec, 1), gpu_hours=round(gh, 4),
                    clean=all((r.get("host_load") or {}).get("clean", False) for r in rows if not r.get("missing")))
    return dict(hardware=dict(cpu=meta.get("cpu"), gpu=meta.get("gpu"), disk=meta.get("disks")),
                shared=arm(SHARED), arm_C=arm(ARM_C), arm_T=arm(ARM_T), controls=arm(CONTROLS))


def record(a):
    from public_record import public_arguments, leftovers
    import celeris as cel
    with open(a.e2e) as f:
        res = json.load(f)
    samples = []
    if a.samples and os.path.exists(a.samples):
        with open(a.samples) as f:
            samples = [json.loads(line) for line in f if line.strip()]
    if a.root:                                              # each stage's run start / end from its job (host load)
        prj = cel.open(a.root)
        for s in res.get("stages", []):
            try:
                p = prj.job(int(s["job"])).params
                s["_run"] = dict(run_started=p.get("run_started"), run_finished=p.get("run_finished"))
            except Exception:                               # noqa: BLE001
                pass
    tab = _stage_table(res, samples)
    om = json.load(open(a.omit)) if a.omit and os.path.exists(a.omit) else None
    finals = {}
    for k, b in (res.get("branches") or {}).items():
        finals[k] = dict(final=b.get("final"), jobs=b.get("jobs"), omit_check=b.get("omit_check"))
    out = dict(arguments=public_arguments(dict(e2e=a.e2e, root=a.root or "", template_prep_s=a.template_prep_s),
                                          case=a.case),
               commit=a.commit or (res.get("env") or {}).get("commit"),
               env={k: v for k, v in (res.get("env") or {}).items() if k not in ("code", "host", "gpus_on_host",
                                                                                 "queue_gpus")},
               timing=tab, branches=finals, scores=_public_scores(res.get("scores")), omit=om,
               nulls=_null_counts(a.nulls) if a.nulls else None,
               interventions=[dict(stage=i["stage"], kind=i["kind"], what=i["what"]) for i in res.get("interventions", [])],
               notes=[_no_names(n) for n in res.get("notes") or []], template=_public_template(res.get("template")))
    out["summary"] = _summary(out, a)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1, default=str)
    left = leftovers(out)
    if left:
        print("path-like values left (look at them):", left[:20])
    print(json.dumps(out["summary"], indent=1))
    bad = e2e_problems(a.e2e)
    sm = out["summary"]
    bad += [f"{k} missing" for k in ("final_job_C", "final_job_T", "mm_fsc05_a_C", "mm_fsc05_a_T", "omit_ratio_C",
                                     "omit_ratio_T") if sm.get(k) is None]
    if a.nulls and not (out.get("nulls") or {}).get("null_phase_s0"):
        bad.append("no null-image results")
    if bad:
        print("RECORD INCOMPLETE: " + "; ".join(bad))
        sys.exit(3)


def _no_names(text):
    """Movie / micrograph file names out of a note (they name the data set)."""
    import re
    return re.sub(r"\b[A-Za-z]+_\d[\w.-]*_(Fractions|Data)[\w.-]*", "<micrograph>", str(text))


def _public_scores(sc):
    if not sc:
        return sc
    return dict(sc, model=os.path.basename(str(sc.get("model") or "")) or None)


def _public_template(t):
    if not t:
        return None
    return {k: v for k, v in t.items() if k not in ("file",)}


def _summary(out, a):
    """The pre-registered measures in one place (records/benchmarks/tm2d-vs-classical.md, Reading rule)."""
    t = out["timing"]
    sh, c, tt = t["shared"]["seconds"], t["arm_C"]["seconds"], t["arm_T"]["seconds"] + float(a.template_prep_s or 0)
    rows = {r.get("job"): r for r in ((out.get("scores") or {}).get("rows") or [])}
    om = {r.get("job"): r for r in ((out.get("omit") or {}).get("rows") or [])}
    fin = {k: v.get("final") for k, v in out["branches"].items()}
    jc, jt = fin.get("auto"), fin.get("tm")
    s = dict(total_C_s=round(sh + c, 1), total_T_s=round(sh + tt, 1), shared_s=sh,
             after_shared_C_s=c, after_shared_T_s=round(tt, 1),
             ratio_total_C_over_T=round((sh + c) / (sh + tt), 3) if sh + tt else None,
             ratio_after_shared_C_over_T=round(c / tt, 3) if tt else None,
             gpu_hours_C=round(t["shared"]["gpu_hours"] + t["arm_C"]["gpu_hours"], 4),
             gpu_hours_T=round(t["shared"]["gpu_hours"] + t["arm_T"]["gpu_hours"], 4),
             clean=dict(shared=t["shared"]["clean"], C=t["arm_C"]["clean"], T=t["arm_T"]["clean"]))
    for k, j in (("C", jc), ("T", jt)):
        r, o = rows.get(j) or {}, om.get(j) or {}
        s[f"final_job_{k}"] = j
        s[f"mm_fsc05_a_{k}"] = r.get("mm_fsc05_a")
        s[f"omit_ratio_{k}"] = o.get("omit_ratio")
        s[f"ligand_ratio_{k}"] = o.get("ligand_ratio")
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("omit-select")
    o.add_argument("model")
    o.add_argument("--chain", default="A")
    o.add_argument("--window", type=int, default=12)
    t = sub.add_parser("template-model")
    t.add_argument("model")
    t.add_argument("out")
    t.add_argument("--omit", required=True)
    s = sub.add_parser("omit-sphere")
    s.add_argument("model")
    s.add_argument("--omit", required=True)
    s.add_argument("--chain", default="A")
    s.add_argument("--pad", type=float, default=0.0)
    r = sub.add_parser("timed")
    r.add_argument("--samples", required=True)
    r.add_argument("--status", required=True)
    r.add_argument("--not-before", default="")
    r.add_argument("--day", default="")
    r.add_argument("--gpu-uuid", required=True)
    r.add_argument("--root", required=True)
    r.add_argument("--max-other-cores", type=float, default=2.0)
    r.add_argument("--every", type=float, default=10.0)
    r.add_argument("--no-gate", action="store_true", help="start at once whatever the load (untimed dry runs)")
    r.add_argument("--check-e2e", default="", help="the e2e_bench.py result: exit non-zero if a stage failed or an "
                   "arm has no final map")
    r.add_argument("command", nargs=argparse.REMAINDER)
    q = sub.add_parser("omit-score")
    q.add_argument("--root", required=True)
    q.add_argument("--jobs", nargs="+", type=int, required=True)
    q.add_argument("--map", nargs="*", default=[])
    q.add_argument("--model", required=True)
    q.add_argument("--omit", required=True)
    q.add_argument("--ligand", default="")
    q.add_argument("--out", required=True)
    n = sub.add_parser("nulls")
    n.add_argument("--root", required=True)
    n.add_argument("--tm-job", type=int, required=True)
    n.add_argument("--n", type=int, default=30)
    n.add_argument("--out-dir", required=True)
    n.add_argument("--gpu", type=int, default=0)
    c = sub.add_parser("record")
    c.add_argument("--e2e", required=True)
    c.add_argument("--root", default="")
    c.add_argument("--omit", default="")
    c.add_argument("--samples", default="")
    c.add_argument("--nulls", default="")
    c.add_argument("--case", required=True)
    c.add_argument("--commit", default="")
    c.add_argument("--template-prep-s", type=float, default=0.0)
    c.add_argument("--out", required=True)
    a = p.parse_args(argv)
    {"omit-select": omit_select, "template-model": template_model, "omit-sphere": omit_sphere, "timed": timed,
     "omit-score": omit_score, "nulls": nulls, "record": record}[a.cmd](a)


if __name__ == "__main__":
    main()

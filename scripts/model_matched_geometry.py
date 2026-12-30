# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""E4: RefineModel against phenix.real_space_refine at matched geometry, and both programs from a predicted model, on the
19 entries of model-benchmark-2026-11 (protocol and results: records/benchmarks/e4-matched-geometry.md;
pre-registration records/data/e4-matched-geometry-prereg.json; record
records/data/e4-matched-geometry.json).

    python scripts/model_matched_geometry.py celeris  --list L.json --data DATA --out OUT --starts half1_af --weights 0,30 ID ...
    python scripts/modelrefine_heldout.py phenix --list L.json --data DATA --out OUT --nproc 8 CASE ...    # tag phenix
    python scripts/modelrefine_heldout.py score  --list L.json --data DATA --out OUT TAG/CASE ...
    python scripts/model_matched_geometry.py pred_inputs  --list L.json --data DATA --out OUT ID ...     # chain, sequence,
                                                                                                          # prediction + PAE
    python scripts/model_matched_geometry.py pred_celeris --list L.json --data DATA --out OUT ID ...     # ModelFromSequence
                                                                                                          # (+ FitModel) + RefineModel
    python scripts/model_matched_geometry.py pred_phenix  --list L.json --data DATA --out OUT --nproc 8 ID ...
    python scripts/model_matched_geometry.py pred_score   --list L.json --data DATA --out OUT TAG/ID ...
    python scripts/model_matched_geometry.py analyze --list L.json --out OUT --ids IDS.json --record R.json \
        --bench-record B.json [--markdown M.md]          # B: model-benchmark-2026-11's record (half-map hand)

Celeris runs are RefineModel jobs through the project queue (api.Project.run: own process, GPU from the machine's ledger;
the GPU the harness may use is the one in its CUDA_VISIBLE_DEVICES), one project per entry (OUT/projects/<id>), with the
job's settings at their defaults but `map_weight`: 0 = the default weight trials (tag cw0), else that fixed map weight at
every blur level (tag cw<w>). Their models go where modelrefine_heldout.py's scorer reads them (OUT/<tag>/<case>.pdb).
IDS.json maps each PDB id to an anonymous case ID (kept privately); the record names entries only by case ID.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import modelrefine_benchmark as bm  # noqa: E402
import modelrefine_heldout as hm  # noqa: E402

SEED = 20261130
BOOT = 10000
TOL_BOND, TOL_ANGLE, TOL_RAMA = 0.001, 0.10, 0.10      # matching: bonds / angles / Rama outliers above Phenix's
ENTRY_TIE = 0.005              # per-entry verdict band of the primary metric (free FSC; CC_mask on the full-map arm)
PRED_TIE = 0.02                # per-entry band of the predicted arm's primary metric (fraction within 3 A)
PRED_COVER = 0.5               # the prediction must cover this fraction of the deposited chain's modelled residues
PRED_TIMEOUT_S = 6 * 3600


def mirrored_halves(path: str) -> set:
    """Entries whose deposited half maps are of the other hand than the full map: their halves' mean correlates better
    with the map mirrored than as given (model-benchmark-2026-11's record at `path`, descriptive.half_maps_vs_map_cc;
    the record is not part of a release, so it is an argument, --bench-record)."""
    v = json.load(open(path))["descriptive"]["half_maps_vs_map_cc"]["values"]
    return {k for k, x in v.items() if x["mirrored"] > x["as_is"]}


def tag_of(w: float) -> str:
    return "cw0" if not w else f"cw{w:g}"


def _entry(L, pid):
    return next(e for e in L["entries"] if e["pdb"] == pid)


def _pdir(a, pid):
    return os.path.abspath(f"{a.projects or a.out + '/projects'}/{pid}")


def _open(a, pid):
    import celeris as cel
    return cel.open(_pdir(a, pid), create=True)


def _jobs(a, pid) -> dict:
    p = f"{_pdir(a, pid)}/e4_jobs.json"
    return json.load(open(p)) if os.path.exists(p) else {}


def _note_job(a, pid, key, jid):
    d = _jobs(a, pid)
    d[key] = jid
    json.dump(d, open(f"{_pdir(a, pid)}/e4_jobs.json", "w"), indent=1)


def _import(a, L, pid) -> int:
    """The entry's ImportMap job (made once): the deposited map with its half maps, point group and resolution."""
    e = _entry(L, pid)
    prj = _open(a, pid)
    jid = _jobs(a, pid).get("map")
    if jid is not None:
        return jid
    d = os.path.abspath(a.data)
    j = prj.run("ImportMap", settings=dict(path=f"{d}/emd_{e['emd']}.map", half1=f"{d}/emd_{e['emd']}_half_map_1.map",
                                            half2=f"{d}/emd_{e['emd']}_half_map_2.map", sym=e.get("sym") or "C1",
                                            resolution_a=float(e["res"]), link=True), label="map", log=False)
    _note_job(a, pid, "map", j.id)
    return j.id


def _run(prj, a, pid, key, jtype, inputs, settings):
    """A job through the project's queue, made once per key; (JobResult, error or None)."""
    from celeris import api
    jid = _jobs(a, pid).get(key)
    if jid is not None:
        r = prj.job(jid)
        if r.status == "finished":
            return r, None
        if r.status == "failed" and not a.force:
            return r, (r.log(tail=3) or "failed")
    try:
        r = prj.run(jtype, inputs=inputs, settings=settings, label=key, log=False, timeout=a.timeout or None,
                     gpus=os.environ.get("CELERIS_RM_GPUS") or None)
        _note_job(a, pid, key, r.id)
        return r, None
    except (api.JobFailed, Exception) as ex:                # noqa: BLE001 - a failure is a result
        last = prj.jobs()
        jid = int(last["id"].max()) if len(last) else None
        if jid is not None:
            _note_job(a, pid, key, jid)
        return (prj.job(jid) if jid is not None else None), f"{type(ex).__name__}: {ex}"[:600]


SUMMARY_KEYS = ("cc_mask", "q_mean", "work_minus_free_mean", "morph", "map_weight", "self_restrained", "rama_outliers_pct",
                "rotamer_outliers_pct", "clashscore", "atoms", "residues", "b_bound", "b_spread", "refine_seconds", "seconds")


def celeris(a):
    """RefineModel per entry x start x weight; the model and a run record where the scorer reads them."""
    L = bm.load_list(a)
    weights = [float(w) for w in a.weights.split(",")]
    for pid in a.cases:
        e = _entry(L, pid)
        mid = _import(a, L, pid)
        prj = _open(a, pid)
        for st in a.starts.split(","):
            for w in weights:
                tag, case = tag_of(w) + a.tag_suffix, f"{pid}_{st}"
                os.makedirs(f"{a.out}/{tag}", exist_ok=True)
                rec_p = f"{a.out}/{tag}/{case}.json"
                if os.path.exists(rec_p) and not a.force:
                    continue
                src = os.path.abspath(f"{a.out}/starts/{pid}_{st.replace('half1_', '')}.pdb")
                info = dict(case=case, start=st, map_weight_setting=w)
                if not os.path.exists(src):
                    info["error"] = "no start file"
                    json.dump(info, open(rec_p, "w"), indent=1)
                    continue
                t0 = time.time()
                r, err = _run(prj, a, pid, f"{tag}_{st}", "RefineModel", dict(map=mid),
                              dict(model=src, use_half=1 if st.startswith("half1_") else 0, resolution_a=float(e["res"]),
                                   map_weight=w, **json.loads(a.settings or "{}")))
                info["wall_seconds"] = round(time.time() - t0, 1)
                if err or r is None or r.status != "finished":
                    info.update(error=err or f"status {getattr(r, 'status', None)}", rc=1)
                else:
                    s = r.summary or {}
                    shutil.copy(r.file("fitted.pdb"), f"{a.out}/{tag}/{case}.pdb")
                    info.update(rc=0, seconds=s.get("seconds") or info["wall_seconds"], job=r.id,
                                warnings=s.get("warnings") or [], summary={k: s.get(k) for k in SUMMARY_KEYS if k in s},
                                gpu=_gpu_name(r))
                json.dump(info, open(rec_p, "w"), indent=1, default=str)
                print(tag, case, info.get("error") or f"{info.get('seconds')} s", flush=True)


def _gpu_name(r):
    try:
        txt = r.log(tail=400) or ""
    except Exception:                                       # noqa: BLE001
        return None
    m = re.findall(r"(NVIDIA [^,\n\)]+|RTX [^,\n\)]+)", txt)
    return m[0].strip() if m else None


def _cpu_children():
    import resource
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def phenix(a):
    """phenix.real_space_refine at its defaults (resolution = the entry's, nproc = --nproc) on the start file, as
    modelrefine_heldout.phenix, also recording its CPU time (user + system of the child processes) and the machine's load
    average before and after (a shared workstation); tag phenix."""
    L = bm.load_list(a)
    vp = bm.install(L)
    tag = a.tag or "phenix"
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    for case in a.cases:
        e = hm._entry(L, case)
        src = os.path.abspath(vp.start_of(a, case))
        mp = os.path.abspath(hm._map_path(a, e, case))
        d = os.path.abspath(f"{a.out}/{tag}/work_{case}")
        if os.path.exists(f"{a.out}/{tag}/{case}.json") and not a.force:
            continue
        os.makedirs(d, exist_ok=True)
        info = dict(case=case, cmd=f"phenix.real_space_refine <model> <map> resolution={e['res']} nproc={a.nproc} "
                                   f"output.prefix={case}", nproc=a.nproc, host_cpus=os.cpu_count(), load_before=os.getloadavg())
        if not os.path.exists(src):
            info.update(rc=None, error="no start file")
        else:
            t0, c0 = time.perf_counter(), _cpu_children()
            rc = hm.pcall(f"phenix.real_space_refine {src} {mp} resolution={e['res']} nproc={a.nproc} output.prefix={case}",
                          d, "rsr.log", hm.PHENIX_TIMEOUT_S)
            info.update(rc=rc, seconds=round(time.perf_counter() - t0, 1), cpu_seconds=round(_cpu_children() - c0, 1),
                        load_after=os.getloadavg())
            outs = sorted(f for f in os.listdir(d) if "real_space_refined" in f and f.endswith((".pdb", ".cif")))
            pdbs = [f for f in outs if f.endswith(".pdb")] or outs
            if rc == 0 and pdbs:
                ext = pdbs[-1].rsplit(".", 1)[1]
                shutil.copy(f"{d}/{pdbs[-1]}", f"{a.out}/{tag}/{case}.{ext}")
                info["model"] = f"{case}.{ext}"
            else:
                info["error"] = hm._phenix_error(f"{d}/rsr.log", rc)
        with open(f"{a.out}/{tag}/{case}.json", "w") as f:
            json.dump(info, f, indent=1)
        print(case, json.dumps(info), flush=True)


# ------------------------------------------------------------------------------------------------- predicted-model arm
def _deposited(a, pid):
    vp = bm.install(bm.load_list(a))
    return hm.first_conformer(vp.deposited(a.data, pid))


def _chain_seq(m, ch):
    """One-letter sequence and CA coordinates of a protein chain's residues (in file order)."""
    from celeris import modelgeom as mg
    sel = np.flatnonzero((m.chain.astype(str) == ch) & (m.name.astype(str) == "CA"))
    names = [mg.AA_EXTRA.get(str(m.resname[i]).upper(), str(m.resname[i]).upper()) for i in sel]
    keep = [k for k, x in enumerate(names) if x in mg.ONE]
    seq = "".join(mg.ONE[names[k]] for k in keep)
    return seq, m.xyz[sel[keep]].astype(np.float64)


def _fasta(path) -> dict:
    out, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:]
            out[name] = ""
        elif name is not None:
            out[name] += line
    return out


def pred_inputs(a):
    """Per entry: the protein entity (one UniProt accession, an AlphaFold DB model in the benchmark's data) with the most
    residues modelled in its first deposited chain; its sequence, the prediction (pLDDT in B) and its PAE (fetched from
    the AlphaFold DB when missing); none when the prediction covers < PRED_COVER of that chain."""
    from celeris import modelval as mv
    from celeris import seqfind
    L = bm.load_list(a)
    od = f"{a.out}/pred/inputs"
    os.makedirs(od, exist_ok=True)
    for pid in a.cases:
        e = _entry(L, pid)
        dep = _deposited(a, pid)
        fa = _fasta(f"{a.data}/{pid}.fasta")
        best = None
        for ent in e.get("entities", []):
            if ent.get("type") != "Protein" or len(ent.get("uniprot") or []) != 1:
                continue
            acc = ent["uniprot"][0]
            af = f"{a.data}/AF_{acc}.pdb"
            if not os.path.exists(af):
                continue
            ch = ent["chains"][0]
            dseq, _ = _chain_seq(dep, ch)
            if best is None or len(dseq) > best[3]:
                best = (ent, acc, af, len(dseq), ch, dseq)
        info = dict(entry=pid)
        if best is None:
            info["error"] = "no protein entity with one accession and an AlphaFold DB model"
            json.dump(info, open(f"{od}/{pid}.json", "w"), indent=1)
            print(pid, info["error"], flush=True)
            continue
        ent, acc, af, n, ch, dseq = best
        m = mv.read_model(af)
        aseq, _ = _chain_seq(m, str(m.chain[0]))
        al = seqfind.align(dseq, aseq)
        cover = float(al["aligned"]) / max(1, len(dseq))
        seq = next((s for k, s in fa.items() if k.split("|")[0].strip().upper() == ent["entity"].upper()), None)
        info.update(entity=ent["entity"], chain=ch, chains=ent["chains"], accession=acc, deposited_residues=n,
                    prediction_residues=len(aseq), cover=round(cover, 3), identity=round(float(al["identity"]), 3),
                    sequence_length=len(seq or ""))
        if cover < PRED_COVER or not seq:
            info["error"] = f"prediction covers {cover:.2f} of the deposited chain" if seq else "no sequence"
        else:
            shutil.copy(af, f"{od}/{pid}_af.pdb")
            pae = f"{od}/{pid}_af_pae.json"
            if not os.path.exists(pae):             # Celeris's own AlphaFold DB client (its generic User-Agent)
                got = seqfind.afdb_files(acc, f"{a.out}/pred/afdb")
                if not got.get("pae"):
                    raise SystemExit(f"{pid}: the AlphaFold DB has no PAE for {acc}")
                info["afdb_version"] = got["record"].get("latestVersion")
                shutil.copy(got["pae"], pae)
            with open(f"{od}/{pid}.fa", "w") as f:              # both programs' input: the prediction's own sequence
                f.write(f">{ent['entity']}\n{aseq}\n")             # (dock_and_rebuild refuses one that differs)
            with open(f"{od}/{pid}_entity.fa", "w") as f:       # the deposited entity's sequence: scoring only
                f.write(f">{ent['entity']}\n{seq}\n")
            info["pae"] = True
        json.dump(info, open(f"{od}/{pid}.json", "w"), indent=1)
        print(pid, json.dumps(info), flush=True)


def _inputs(a, pid):
    p = f"{a.out}/pred/inputs/{pid}.json"
    return json.load(open(p)) if os.path.exists(p) else dict(error="no inputs")


def pred_celeris(a):
    """Celeris from the prediction: ModelFromSequence (the entity's sequence, copies = its deposited copies, the prediction and its PAE as the
    component's structure, no search) then RefineModel on its model (tag pred_mfs, primary); FitModel (the prediction,
    copies 1) then RefineModel (tag pred_fit, secondary). Every setting else at its default; the full map."""
    L = bm.load_list(a)
    for pid in a.cases:
        e = _entry(L, pid)
        inp = _inputs(a, pid)
        for tag in ("pred_mfs", "pred_fit"):
            os.makedirs(f"{a.out}/{tag}", exist_ok=True)
            rec_p = f"{a.out}/{tag}/{pid}.json"
            if os.path.exists(rec_p) and not a.force:
                continue
            info = dict(entry=pid, route=tag)
            if inp.get("error"):
                info["error"] = inp["error"]
                json.dump(info, open(rec_p, "w"), indent=1)
                continue
            mid = _import(a, L, pid)
            prj = _open(a, pid)
            pd = f"{_pdir(a, pid)}/prediction"
            os.makedirs(pd, exist_ok=True)
            model = os.path.abspath(f"{pd}/prediction.pdb")
            shutil.copy(f"{a.out}/pred/inputs/{pid}_af.pdb", model)
            shutil.copy(f"{a.out}/pred/inputs/{pid}_af_pae.json", f"{pd}/prediction_pae.json")
            name = re.sub(r"\W", "_", inp["entity"])
            seq = open(f"{a.out}/pred/inputs/{pid}.fa").read().split("\n", 1)[1].replace("\n", "")
            t0 = time.time()
            if tag == "pred_mfs":
                r1, err = _run(prj, a, pid, "pred_mfs_place", "ModelFromSequence", dict(map=mid),
                               dict(fasta=f">{name} copies={len(inp['chains'])}\n{seq}\n", structures=f"{name}={model}",
                                    find=False, refine=False))
            else:
                r1, err = _run(prj, a, pid, "pred_fit_place", "FitModel", dict(map=mid), dict(model=model, copies="1"))
            s1 = (r1.summary or {}) if r1 is not None else {}
            info["place"] = dict(job=getattr(r1, "id", None), status=getattr(r1, "status", None), error=err,
                                 seconds=s1.get("seconds"), wall_seconds=round(time.time() - t0, 1),
                                 summary={k: s1.get(k) for k in ("placed", "fragments", "cc", "cc_mask", "confidence",
                                                                  "hand_flipped", "sym", "warnings") if k in s1})
            if err or r1 is None or r1.status != "finished":
                info.update(error=f"placement: {err or getattr(r1, 'status', None)}", rc=1)
                json.dump(info, open(rec_p, "w"), indent=1, default=str)
                print(tag, pid, info["error"], flush=True)
                continue
            for f in ("fitted.cif", "fitted.pdb"):
                if os.path.exists(r1.file(f) or ""):
                    shutil.copy(r1.file(f), f"{a.out}/{tag}/{pid}_placed.{f.rsplit('.', 1)[1]}")
            t1 = time.time()
            r2, err = _run(prj, a, pid, f"{tag}_refine", "RefineModel", dict(map=mid, model_job=r1.id),
                           dict(resolution_a=float(e["res"])))
            s2 = (r2.summary or {}) if r2 is not None else {}
            info["refine"] = dict(job=getattr(r2, "id", None), status=getattr(r2, "status", None), error=err,
                                  seconds=s2.get("seconds"), wall_seconds=round(time.time() - t1, 1),
                                  summary={k: s2.get(k) for k in SUMMARY_KEYS if k in s2}, warnings=s2.get("warnings") or [])
            if err or r2 is None or r2.status != "finished":
                info.update(error=f"refinement: {err or getattr(r2, 'status', None)}", rc=1)
            else:
                shutil.copy(r2.file("fitted.pdb"), f"{a.out}/{tag}/{pid}.pdb")
                info.update(rc=0, seconds=round(float(s1.get("seconds") or info["place"]["wall_seconds"])
                                                + float(s2.get("seconds") or info["refine"]["wall_seconds"]), 1),
                            gpu=_gpu_name(r2))
            json.dump(info, open(rec_p, "w"), indent=1, default=str)
            print(tag, pid, info.get("error") or f"{info.get('seconds')} s", flush=True)


def pred_phenix(a):
    """Phenix from the prediction: phenix.process_predicted_model (pLDDT in B, the PAE), then phenix.dock_and_rebuild
    (the full map, the entity's sequence, the processed model) at its defaults with nproc = --nproc; tag pred_phenix."""
    L = bm.load_list(a)
    tag = a.tag or "pred_phenix"
    os.makedirs(f"{a.out}/{tag}", exist_ok=True)
    for pid in a.cases:
        e = _entry(L, pid)
        inp = _inputs(a, pid)
        rec_p = f"{a.out}/{tag}/{pid}.json"
        if os.path.exists(rec_p) and not a.force:
            continue
        info = dict(entry=pid, nproc=a.nproc, host_cpus=os.cpu_count())
        if inp.get("error"):
            info["error"] = inp["error"]
            json.dump(info, open(rec_p, "w"), indent=1)
            continue
        d = os.path.abspath(f"{a.out}/{tag}/work_{pid}")
        os.makedirs(d, exist_ok=True)
        src = os.path.abspath(f"{a.out}/pred/inputs")
        mp = os.path.abspath(f"{a.data}/emd_{e['emd']}.map")
        shutil.copy(f"{src}/{pid}_af.pdb", f"{d}/prediction.pdb")
        shutil.copy(f"{src}/{pid}_af_pae.json", f"{d}/prediction_pae.json")
        shutil.copy(f"{src}/{pid}.fa", f"{d}/sequence.fa")
        t0, c0 = time.perf_counter(), _cpu_children()
        info["load_before"] = os.getloadavg()
        rc1 = hm.pcall("phenix.process_predicted_model prediction.pdb pae_file=prediction_pae.json b_value_field_is=plddt "
                       "processed_model_prefix=processed", d, "ppm.log", PRED_TIMEOUT_S)
        info["ppm"] = dict(rc=rc1, seconds=round(time.perf_counter() - t0, 1),
                           cmd="phenix.process_predicted_model <prediction> pae_file=<pae> b_value_field_is=plddt "
                               "processed_model_prefix=processed")
        proc = sorted(f for f in os.listdir(d) if f.startswith("processed") and f.endswith((".pdb", ".cif")))
        info["ppm"]["files"] = proc
        if rc1 == 0 and proc and proc[0] != "processed.pdb":
            shutil.copy(f"{d}/{proc[0]}", f"{d}/processed.pdb")
        if rc1 != 0 or not os.path.exists(f"{d}/processed.pdb"):
            info.update(error="process_predicted_model: " + hm._phenix_error(f"{d}/ppm.log", rc1), rc=rc1)
            json.dump(info, open(rec_p, "w"), indent=1)
            print(pid, info["error"], flush=True)
            continue
        t1 = time.perf_counter()
        cmd = (f"phenix.dock_and_rebuild full_map={mp} processed_model_file=processed.pdb predicted_model=prediction.pdb "
               f"pae_file=prediction_pae.json seq_file=sequence.fa crystal_info.resolution={e['res']} control.nproc={a.nproc}")
        rc2 = hm.pcall(cmd, d, "dar.log", PRED_TIMEOUT_S - (time.perf_counter() - t0))
        info["dock_and_rebuild"] = dict(rc=rc2, seconds=round(time.perf_counter() - t1, 1),
                                        cmd=f"phenix.dock_and_rebuild full_map=<map> processed_model_file=<processed> "
                                            f"predicted_model=<prediction> pae_file=<pae> seq_file=<sequence> "
                                            f"crystal_info.resolution={e['res']} control.nproc={a.nproc}")
        info["seconds"] = round(time.perf_counter() - t0, 1)
        info["cpu_seconds"] = round(_cpu_children() - c0, 1)
        info["load_after"] = os.getloadavg()
        out = _dar_model(d)
        if rc2 == 0 and out:
            ext = out.rsplit(".", 1)[1]
            shutil.copy(out, f"{a.out}/{tag}/{pid}.{ext}")
            info.update(rc=0, model=os.path.basename(out))
        else:
            info.update(error="dock_and_rebuild: " + hm._phenix_error(f"{d}/dar.log", rc2), rc=rc2 or 1)
        json.dump(info, open(rec_p, "w"), indent=1)
        print(pid, info.get("error") or f"{info['seconds']} s", flush=True)


def _pred_phenix_run(out, pid):
    """The Phenix predicted-route run used: the first attempt, or the retry (pred_phenix_r2) when the first was killed
    or crashed (amendment 2). (tag, record) or (None, {})."""
    first = f"{out}/pred_phenix/{pid}.json"
    r1 = json.load(open(first)) if os.path.exists(first) else {}
    p2 = f"{out}/pred_phenix_r2/{pid}.json"
    if r1.get("error") and os.path.exists(p2):
        return "pred_phenix_r2", json.load(open(p2))
    return ("pred_phenix", r1) if r1 else (None, {})


def pred_rsr(a):
    """Post hoc (amendment 2): phenix.real_space_refine at its defaults on the dock_and_rebuild model (the attempt used)
    against the full map; tag pred_phenix_rsr."""
    L = bm.load_list(a)
    os.makedirs(f"{a.out}/pred_phenix_rsr", exist_ok=True)
    for pid in a.cases:
        e = _entry(L, pid)
        rec_p = f"{a.out}/pred_phenix_rsr/{pid}.json"
        if os.path.exists(rec_p) and not a.force:
            continue
        tag, run = _pred_phenix_run(a.out, pid)
        src = next((p for p in (f"{a.out}/{tag}/{pid}.pdb", f"{a.out}/{tag}/{pid}.cif") if tag and os.path.exists(p)), None)
        info = dict(entry=pid, from_tag=tag, nproc=a.nproc)
        if src is None:
            info["error"] = "no dock_and_rebuild model"
        else:
            d = os.path.abspath(f"{a.out}/pred_phenix_rsr/work_{pid}")
            os.makedirs(d, exist_ok=True)
            mp = os.path.abspath(f"{a.data}/emd_{e['emd']}.map")
            t0, c0 = time.perf_counter(), _cpu_children()
            rc = hm.pcall(f"phenix.real_space_refine {os.path.abspath(src)} {mp} resolution={e['res']} nproc={a.nproc} "
                          f"output.prefix={pid}", d, "rsr.log", hm.PHENIX_TIMEOUT_S)
            info.update(rc=rc, seconds=round(time.perf_counter() - t0, 1), cpu_seconds=round(_cpu_children() - c0, 1))
            outs = sorted(f for f in os.listdir(d) if "real_space_refined" in f and f.endswith(".pdb"))
            if rc == 0 and outs:
                shutil.copy(f"{d}/{outs[-1]}", f"{a.out}/pred_phenix_rsr/{pid}.pdb")
            else:
                info["error"] = hm._phenix_error(f"{d}/rsr.log", rc)
        json.dump(info, open(rec_p, "w"), indent=1)
        print(pid, json.dumps(info), flush=True)


def _dar_model(d):
    """dock_and_rebuild's final model: the file its log names last as the final / rebuilt model, else the newest
    model file it wrote."""
    log = f"{d}/dar.log"
    txt = open(log, errors="replace").read() if os.path.exists(log) else ""
    for pat in (r"[Ff]inal model[^\n]*?(\S+\.(?:pdb|cif))", r"[Rr]ebuilt model[^\n]*?(\S+\.(?:pdb|cif))",
                r"[Ww]riting[^\n]*?(\S+\.(?:pdb|cif))"):
        hits = [h for h in re.findall(pat, txt) if os.path.exists(os.path.join(d, h)) or os.path.exists(h)]
        if hits:
            h = hits[-1]
            return h if os.path.isabs(h) else os.path.join(d, h)
    cands = []
    for root, _dirs, files in os.walk(d):
        for f in files:
            if f.endswith((".pdb", ".cif")) and f not in ("prediction.pdb", "processed.pdb"):
                cands.append(os.path.join(root, f))
    return max(cands, key=os.path.getmtime) if cands else None


def pred_accuracy(model, dep, chains, seq):
    """The model's protein residues against the deposited copies of the entity (`chains`), each matched to the entity
    sequence by alignment (seqfind.align); the copy with most residues within 3 A. Fractions are of that deposited
    chain's modelled residues; d = CA distance in the map frame (no superposition)."""
    from celeris import seqfind
    pos_m = {}
    for ch in sorted(set(model.chain.astype(str))):
        s, ca = _chain_seq(model, ch)
        if len(s) < 3:
            continue
        al = seqfind.align(s, seq)
        for i, j in zip(al["qi"], al["ti"]):
            pos_m.setdefault(int(j), []).append(ca[int(i)])
    best = None
    for ch in chains:
        s, ca = _chain_seq(dep, ch)
        if len(s) < 3:
            continue
        al = seqfind.align(s, seq)
        d = np.full(len(s), np.inf)
        for i, j in zip(al["qi"], al["ti"]):
            if int(j) in pos_m:
                d[int(i)] = min(float(np.linalg.norm(x - ca[int(i)])) for x in pos_m[int(j)])
        w3 = int((d <= 3.0).sum())
        if best is None or w3 > best[0]:
            best = (w3, ch, d)
    if best is None:
        return dict(error="no deposited chain")
    w3, ch, d = best
    n = len(d)
    fin = d[np.isfinite(d)]
    return dict(deposited_chain=ch, deposited_residues=n, built_matched=int(np.isfinite(d).sum()),
                model_residues=int(sum(len(v) for v in pos_m.values())),
                within_3=round(w3 / n, 4), within_1=round(float((d <= 1.0).sum()) / n, 4),
                within_2=round(float((d <= 2.0).sum()) / n, 4),
                rmsd_within_3=round(float(np.sqrt((d[d <= 3.0] ** 2).mean())), 3) if w3 else None,
                median_error=round(float(np.median(fin)), 3) if len(fin) else None)


def pred_score(a):
    """TAG/ID: phenix.molprobity, phenix.map_correlations and the cctbx Q-score against the full map, and the accuracy
    against the deposited copies of the entity."""
    from celeris import modelval as mv
    L = bm.load_list(a)
    os.makedirs(f"{a.out}/pred_scores", exist_ok=True)
    qpy = os.path.abspath(f"{a.out}/pred_scores/qscore_cctbx.py")
    open(qpy, "w").write(hm.QSCORE_PY)
    for item in a.cases:
        tag, pid = item.split("/", 1)
        sp = f"{a.out}/pred_scores/{tag}__{pid}.json"
        if os.path.exists(sp) and not a.force:
            continue
        e = _entry(L, pid)
        inp = _inputs(a, pid)
        path = next((os.path.abspath(p) for p in (f"{a.out}/{tag}/{pid}.pdb", f"{a.out}/{tag}/{pid}.cif")
                     if os.path.exists(p)), None)
        s = dict(tag=tag, entry=pid)
        if path is None:
            s["error"] = "no model"
            json.dump(s, open(sp, "w"), indent=1)
            continue
        d = os.path.abspath(f"{a.out}/pred_scores/work_{tag}__{pid}")
        os.makedirs(d, exist_ok=True)
        full = os.path.abspath(f"{a.data}/emd_{e['emd']}.map")
        t0 = time.perf_counter()
        s["mp_rc"] = hm.pcall(f"phenix.molprobity {path} keep_hydrogens=False outliers_only=True output.prefix=mp coot=False "
                              "probe_dots=False", d, "mp.log")
        txt = "".join(open(f"{d}/{f}", errors="replace").read() for f in ("mp.out", "mp.log") if os.path.exists(f"{d}/{f}"))
        s.update(hm.parse_molprobity(txt))
        s.update(hm._map_cc(path, full, e["res"], d, "full"))
        rc = hm.pcall(f"phenix.python {qpy} {path} {full} {d}/q_full.json {a.nproc}", d, "q_full.log")
        if os.path.exists(f"{d}/q_full.json"):
            s.update({f"{k}_full": v for k, v in json.load(open(f"{d}/q_full.json")).items() if k != "n"})
        s["q_rc_full"] = rc
        try:
            md = mv.read_model(path)
            md = mv.subset(md, ~np.isin(md.element.astype(str), ("H", "D")))
            seq = open(f"{a.out}/pred/inputs/{pid}_entity.fa").read().split("\n", 1)[1].replace("\n", "")
            s.update(pred_accuracy(md, _deposited(a, pid), inp["chains"], seq))
            s["atoms"] = len(md)
        except Exception as ex:                             # noqa: BLE001
            s["acc_error"] = repr(ex)
        s["score_seconds"] = round(time.perf_counter() - t0, 1)
        json.dump(s, open(sp, "w"), indent=1)
        print(item, json.dumps(s), flush=True)


# ------------------------------------------------------------------------------------------------- analysis
def _load(out, tag, case):
    p = f"{out}/scores/{tag}__{case}.json"
    s = json.load(open(p)) if os.path.exists(p) else None
    r = f"{out}/{tag}/{case}.json"
    run = json.load(open(r)) if os.path.exists(r) else None
    if s is not None and run is not None:
        s = dict(s, seconds=run.get("seconds"), run_error=run.get("error"))
    return s, run


def matches(P, s, tb=None, ta=None, tr=None):
    """A Celeris model's MolProbity geometry matched to Phenix's: bonds <= Phenix's + tb, angles <= + ta, clashscore <=
    Phenix's, Rama outliers <= + tr percentage points."""
    tb, ta, tr = TOL_BOND if tb is None else tb, TOL_ANGLE if ta is None else ta, TOL_RAMA if tr is None else tr
    need = ("bond", "angle", "clash", "rama_out")
    if s is None or s.get("mp_rc") != 0 or any(s.get(k) is None for k in need) or any(P.get(k) is None for k in need):
        return False
    return (s["bond"] <= P["bond"] + tb + 1e-9 and s["angle"] <= P["angle"] + ta + 1e-9 and s["clash"] <= P["clash"] + 1e-9
            and s["rama_out"] <= P["rama_out"] + tr + 1e-9)


def matched_point(P, scans, **tol):
    """scans: [(scan name, [(weight, scores)])] in order of preference; the largest fixed weight (not 0, the default
    trials) of the first scan that has a matched model. (scan, weight, scores) or None."""
    for name, pts in scans:
        ok = sorted([(w, x) for w, x in pts if w and matches(P, x, **tol)], key=lambda q: -q[0])
        if ok:
            return name, ok[0][0], ok[0][1]
    return None


def boot_median(d, cl, rng):
    u = np.unique(cl)
    groups = [d[cl == c] for c in u]
    meds = np.empty(BOOT)
    for b in range(BOOT):
        pick = rng.integers(0, len(u), len(u))
        meds[b] = np.median(np.concatenate([groups[i] for i in pick]))
    return float(np.median(d)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def verdict(lo, hi):
    return "ahead" if lo > 0 else "behind" if hi < 0 else "tied (no detectable difference)"


def entry_verdict(dv, tie, higher=True):
    if dv is None:
        return None
    dv = dv if higher else -dv
    return "ahead" if dv > tie else "behind" if dv < -tie else "tied"


def class_verdict(vs):
    vs = [v for v in vs if v]
    if not vs:
        return None
    if all(v == "tied" for v in vs):
        return "tied"
    if all(v in ("ahead", "tied") for v in vs):
        return "ahead"
    if all(v in ("behind", "tied") for v in vs):
        return "behind"
    return "mixed"


METRICS = [("fsc_h2", "Free FSC (half 2)", True), ("cc_mask_h2", "Free CC_mask (half 2)", True),
           ("q_h2", "Free Q (half 2)", True), ("fsc_work_minus_free", "FSC work - free", False),
           ("cc_mask_full", "CC_mask (full map)", True), ("q_full", "Q (full map)", True),
           ("molprobity", "MolProbity score", False), ("clash", "Clashscore", False),
           ("rama_out", "Rama outliers %", False), ("rama_fav", "Rama favoured %", True),
           ("rot_out", "Rotamer outliers %", False), ("rama_z", "Rama-Z (whole)", None), ("bond", "RMS bonds (A)", None),
           ("angle", "RMS angles (deg)", None), ("ca_rmsd", "CA RMSD to deposited (A)", None),
           ("seconds", "Wall time (s)", False)]


def _paired(rows, key, rng):
    pairs = [(r["case_id"], r["celeris"].get(key), r["phenix"].get(key)) for r in rows]
    pairs = [(c, x, y) for c, x, y in pairs if x is not None and y is not None]
    if not pairs:
        return None
    cl = np.array([p[0] for p in pairs])
    d = np.array([p[1] - p[2] for p in pairs], float)
    med, lo, hi = boot_median(d, cl, rng)
    return dict(n=len(pairs), celeris=round(float(np.median([p[1] for p in pairs])), 4),
                phenix=round(float(np.median([p[2] for p in pairs])), 4), diff=round(med, 4), ci=[round(lo, 4), round(hi, 4)],
                higher=int((d > 0).sum()), lower=int((d < 0).sum()))


SCANS = (("cdl off", "nocdl", '{"cdl": false}'), ("cdl on", "", ""))     # matching order (pre-registered)


def closest_point(P, scans):
    """Post hoc, for a case with no matched model: the fixed-weight model whose geometry is nearest Phenix's - the
    smallest largest excess over the four limits in units of their tolerances (clashscore in units of 1); ties: larger
    weight. (scan, weight, scores, excess) or None."""
    best = None
    for name, pts in scans:
        for w, x in pts:
            if not w or x is None or x.get("mp_rc") != 0 or any(x.get(k) is None for k in ("bond", "angle", "clash", "rama_out")):
                continue
            ex = max(0.0, (x["bond"] - P["bond"] - TOL_BOND) / TOL_BOND, (x["angle"] - P["angle"] - TOL_ANGLE) / TOL_ANGLE,
                     x["clash"] - P["clash"], (x["rama_out"] - P["rama_out"] - TOL_RAMA) / TOL_RAMA)
            key = (round(ex, 6), -w)
            if best is None or key < best[0]:
                best = (key, name, w, x, ex)
    return None if best is None else best[1:]


def analyze(a):
    from public_record import public_arguments
    L = bm.load_list(a)
    ids = json.load(open(a.ids))
    grids = {"nocdl": [float(w) for w in a.weights_nocdl.split(",")], "": [float(w) for w in a.weights.split(",") if float(w)]}
    rng_seed = SEED
    if not a.bench_record:
        sys.exit("analyze needs --bench-record: model-benchmark-2026-11's record (descriptive.half_maps_vs_map_cc)")
    mirrored = mirrored_halves(a.bench_record)
    arms = {}
    for arm, start_of, prim in (("half", lambda e: "half1_af" if os.path.exists(f"{a.out}/starts/{e['pdb']}_af.pdb")
                                       else "half1_p1.0", "fsc_h2"),
                                ("full", lambda e: "p1.0", "cc_mask_full")):
        rows, excluded = [], []
        for e in L["entries"]:
            pid, st = e["pdb"], start_of(e)
            case = f"{pid}_{st}"
            P, prun = _load(a.out, "phenix", case)
            base = dict(case_id=ids[pid], category=e["category"], bin=e["bin"], res=e["res"], start=st)
            if arm == "half" and pid in mirrored:
                excluded.append(dict(base, reason="deposited half maps of the other hand (excluded in advance)"))
                continue
            if P is None or P.get("mp_rc") != 0 or (prun or {}).get("error"):
                excluded.append(dict(base, reason="Phenix: " + str((prun or {}).get("error") or "not scored")))
                continue
            scans = [(name, [(w, _load(a.out, tag_of(w) + suf, case)[0]) for w in grids[suf]]) for name, suf, _ in SCANS]
            cw0 = _load(a.out, "cw0", case)[0]
            row = dict(base, phenix={k: P.get(k) for k, _, _ in METRICS} | dict(cpu_seconds=(prun or {}).get("cpu_seconds")),
                       default={k: (cw0 or {}).get(k) for k, _, _ in METRICS},
                       curves={name: [dict(weight=w, **{k: (x or {}).get(k) for k, _, _ in METRICS}) for w, x in pts]
                               for name, pts in scans},
                       scan_seconds={name: round(sum(float((x or {}).get("seconds") or 0) for w, x in pts), 1)
                                     for name, pts in scans})
            for lab, tol in (("strict", {}), ("loose", dict(tb=2 * TOL_BOND, ta=2 * TOL_ANGLE, tr=2 * TOL_RAMA))):
                m = matched_point(P, scans, **tol)
                c = {k: (m[2] if m else {}).get(k) for k, _, _ in METRICS}
                dv = None if (m is None or c.get(prim) is None or P.get(prim) is None) else c[prim] - P[prim]
                row[lab] = dict(scan=m[0] if m else None, weight=m[1] if m else None, celeris=c,
                                primary_diff=None if dv is None else round(dv, 4), entry_verdict=entry_verdict(dv, ENTRY_TIE))
            if not row["strict"]["scan"]:
                cp = closest_point(P, scans)
                c = {k: (cp[2] if cp else {}).get(k) for k, _, _ in METRICS}
                dv = None if (cp is None or c.get(prim) is None or P.get(prim) is None) else c[prim] - P[prim]
                row["closest"] = dict(scan=cp[0] if cp else None, weight=cp[1] if cp else None,
                                      excess=round(cp[3], 2) if cp else None, celeris=c,
                                      primary_diff=None if dv is None else round(dv, 4))
            rows.append(row)
        res = {}
        for label, sel in (("matched", [dict(r, celeris=r["strict"]["celeris"]) for r in rows if r["strict"]["scan"]]),
                           ("matched, tolerances doubled (sensitivity)",
                            [dict(r, celeris=r["loose"]["celeris"]) for r in rows if r["loose"]["scan"]]),
                           ("matched, or the closest geometry when none matches (post hoc)",
                            [dict(r, celeris=(r["strict"] if r["strict"]["scan"] else r.get("closest", {})).get("celeris", {}))
                             for r in rows]),
                           ("default (trials, cdl on; geometry not matched)", [dict(r, celeris=r["default"]) for r in rows])):
            rng = np.random.default_rng(rng_seed)
            res[label] = {k: _paired(sel, k, rng) for k, _, _ in METRICS}
            pp = res[label].get(prim)
            res[label]["verdict"] = verdict(*pp["ci"]) if pp else None
            res[label]["entries"] = len(sel)
        n_match = sum(1 for r in rows if r["strict"]["scan"])
        if rows and n_match < (2 / 3) * len(rows):
            res["matched"]["verdict"] = f"not decided: {len(rows) - n_match} of {len(rows)} entries unmatched (more than a third)"
        by_class = {}
        for r in rows:
            if r["strict"]["scan"]:
                by_class.setdefault(r["category"], []).append(r["strict"])
        arms[arm] = dict(primary_metric=prim, rows=rows, excluded=excluded, summary=res, matched=n_match,
                         by_class={c: dict(n=len(v), median_diff=round(float(np.median([x["primary_diff"] for x in v
                                                                                       if x["primary_diff"] is not None])), 4)
                                           if any(x["primary_diff"] is not None for x in v) else None,
                                           verdicts=[x["entry_verdict"] for x in v],
                                           verdict=class_verdict([x["entry_verdict"] for x in v]))
                                   for c, v in sorted(by_class.items())})
    # predicted-model arm
    prow = []
    for e in L["entries"]:
        pid = e["pdb"]
        inp = _inputs(a, pid)
        r = dict(case_id=ids[pid], category=e["category"], bin=e["bin"], res=e["res"],
                 input={k: inp.get(k) for k in ("cover", "identity", "deposited_residues", "prediction_residues", "error")})
        for tag in ("pred_mfs", "pred_fit", "pred_phenix", "pred_phenix_rsr"):
            src_tag = (_pred_phenix_run(a.out, pid)[0] or tag) if tag == "pred_phenix" else tag
            sp = f"{a.out}/pred_scores/{src_tag}__{pid}.json"
            rp = f"{a.out}/{src_tag}/{pid}.json"
            s = json.load(open(sp)) if os.path.exists(sp) else {}
            run = json.load(open(rp)) if os.path.exists(rp) else {}
            r[tag] = dict({k: s.get(k) for k in ("within_3", "within_1", "within_2", "rmsd_within_3", "median_error",
                                                 "built_matched", "model_residues", "deposited_residues", "cc_mask_full",
                                                 "q_full", "molprobity", "clash", "rama_out", "rama_fav", "rot_out", "bond",
                                                 "angle")},
                          seconds=run.get("seconds"), cpu_seconds=run.get("cpu_seconds"), ran=bool(run), source=src_tag,
                          first_attempt_error=(json.load(open(f"{a.out}/pred_phenix/{pid}.json")).get("error")
                                               if tag == "pred_phenix" and src_tag != tag else None),
                          error=run.get("error") or s.get("error"))
        prow.append(r)
    pres = {}
    for ctag in ("pred_mfs", "pred_fit"):
        sel = [dict(case_id=r["case_id"], celeris=r[ctag], phenix=r["pred_phenix"]) for r in prow
               if not r["input"].get("error") and r[ctag]["ran"] and r["pred_phenix"]["ran"]]
        rng = np.random.default_rng(rng_seed)
        keys = ("within_3", "within_1", "rmsd_within_3", "cc_mask_full", "q_full", "molprobity", "clash", "rama_out",
                "seconds")
        out = {}
        for k in keys:
            fill = [dict(s, celeris=dict(s["celeris"]), phenix=dict(s["phenix"])) for s in sel]
            if k in ("within_3", "within_1"):     # a route that ran and failed built nothing right: 0
                for s in fill:
                    for side in ("celeris", "phenix"):
                        if s[side].get(k) is None:
                            s[side][k] = 0.0
            out[k] = _paired(fill, k, rng)
        p = out["within_3"]
        out["verdict"] = verdict(*p["ci"]) if p else None
        pres[ctag] = out
    rec = dict(record="e4-matched-geometry", date=time.strftime("%Y-%m-%d"), arguments=public_arguments(a), seed=SEED,
               boot=BOOT, tolerances=dict(bond=TOL_BOND, angle=TOL_ANGLE, rama_out=TOL_RAMA, entry_tie=ENTRY_TIE,
                                          pred_tie=PRED_TIE), grids={k or "cdl on": v for k, v in grids.items()}, arms=arms, predicted=dict(rows=prow, summary=pres))
    json.dump(rec, open(a.record, "w"), indent=1, default=float)
    print(json.dumps({k: {kk: vv.get("verdict") for kk, vv in v["summary"].items() if isinstance(vv, dict)} for k, v in arms.items()},
                     indent=1))
    print(json.dumps({k: v.get("verdict") for k, v in pres.items()}))
    if a.markdown:
        open(a.markdown, "w").write(markdown(rec))


def _f(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def markdown(rec) -> str:
    """The record's tables (Markdown) for the results page."""
    lab = {k: t for k, t, _ in METRICS}
    out = []
    for arm, A in rec["arms"].items():
        out.append(f"### {'Half map 1 (primary start)' if arm == 'half' else 'Full map (p1.0)'}: primary metric "
                   f"{lab.get(A['primary_metric'])}, {A['matched']} of {len(A['rows'])} cases matched\n")
        for label, S in A["summary"].items():
            out.append(f"**{label}** ({S.get('entries')} cases): verdict {S.get('verdict')}\n")
            out.append("| Metric | Cases | Median Celeris | Median Phenix | Median difference (C - P) | 95 % CI | C higher / lower |")
            out.append("|---|---|---|---|---|---|---|")
            for k, t, _ in METRICS:
                x = S.get(k)
                if x:
                    nd = 4 if k in ("bond",) else 3 if k not in ("seconds", "clash") else 1
                    out.append(f"| {t} | {x['n']} | {_f(x['celeris'], nd)} | {_f(x['phenix'], nd)} | {_f(x['diff'], nd)} | "
                               f"{_f(x['ci'][0], nd)} to {_f(x['ci'][1], nd)} | {x['higher']} / {x['lower']} |")
            out.append("")
        out.append("| Case | Class | Bin | Res (A) | Matched scan / weight | Bonds C / P | Angles C / P | Clash C / P | "
                   "Rama out C / P | Primary C / P | Diff | Entry | Default diff |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        k = A["primary_metric"]
        for r in sorted(A["rows"], key=lambda r: r["case_id"]):
            m, c, P, D = r["strict"], r["strict"]["celeris"], r["phenix"], r["default"]
            dd = None if D.get(k) is None or P.get(k) is None else D[k] - P[k]
            if not m["scan"] and r.get("closest"):
                m = dict(r["closest"], scan=f"unmatched; closest {r['closest']['scan']} (excess {r['closest']['excess']})",
                         entry_verdict="-")
                c = m["celeris"]
            out.append(f"| {r['case_id']} | {r['category']} | {r['bin']} | {r['res']} | {m['scan'] or 'unmatched'} / "
                       f"{_f(m['weight'], 1)} | {_f(c.get('bond'), 4)} / {_f(P.get('bond'), 4)} | {_f(c.get('angle'), 2)} / "
                       f"{_f(P.get('angle'), 2)} | {_f(c.get('clash'), 1)} / {_f(P.get('clash'), 1)} | {_f(c.get('rama_out'), 2)} / "
                       f"{_f(P.get('rama_out'), 2)} | {_f(c.get(k))} / {_f(P.get(k))} | {_f(m['primary_diff'])} | "
                       f"{m['entry_verdict'] or '-'} | {_f(dd)} |")
        out.append("")
        out.append("| Class | Matched cases | Median difference | Entries | Class verdict |")
        out.append("|---|---|---|---|---|")
        for c, v in A["by_class"].items():
            out.append(f"| {c} | {v['n']} | {_f(v['median_diff'])} | {', '.join(x or '-' for x in v['verdicts'])} | {v['verdict']} |")
        if A["excluded"]:
            out.append("\nExcluded: " + "; ".join(f"{x['case_id']} ({x['category']}, {x['start']}): {x['reason']}"
                                                   for x in A["excluded"]))
        out.append("")
    P = rec["predicted"]
    out.append("### From a predicted model\n")
    for ctag, S in P["summary"].items():
        out.append(f"**{ctag}** vs Phenix: verdict {S.get('verdict')}\n")
        out.append("| Metric | Entries | Median Celeris | Median Phenix | Median difference | 95 % CI | C higher / lower |")
        out.append("|---|---|---|---|---|---|---|")
        for k, x in S.items():
            if isinstance(x, dict):
                out.append(f"| {k} | {x['n']} | {_f(x['celeris'])} | {_f(x['phenix'])} | {_f(x['diff'])} | {_f(x['ci'][0])} to "
                           f"{_f(x['ci'][1])} | {x['higher']} / {x['lower']} |")
        out.append("")
    out.append("| Case | Class | Res (A) | Within 3 A: MFS / Fit / Phenix | Within 1 A | CC_mask (Phenix + RSR last) | MolProbity "
               "(idem) | Seconds | Errors |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(P["rows"], key=lambda r: r["case_id"]):
        if r["input"].get("error"):
            out.append(f"| {r['case_id']} | {r['category']} | {r['res']} | no run: {r['input']['error']} | | | | | |")
            continue
        g = lambda k, nd=3, ts=("pred_mfs", "pred_fit", "pred_phenix"): " / ".join(_f(r[t].get(k), nd) for t in ts)  # noqa: E731
        g4 = ("pred_mfs", "pred_fit", "pred_phenix", "pred_phenix_rsr")
        errs = "; ".join(f"{t}: {r[t]['error']}"[:120] for t in ("pred_mfs", "pred_fit", "pred_phenix") if r[t].get("error"))
        out.append(f"| {r['case_id']} | {r['category']} | {r['res']} | {g('within_3')} | {g('within_1')} | {g('cc_mask_full', 3, g4)} | "
                   f"{g('molprobity', 2, g4)} | {g('seconds', 0)} | {errs or '-'} |")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("celeris", "phenix", "pred_inputs", "pred_celeris", "pred_phenix", "pred_rsr", "pred_score",
                                   "analyze"))
    p.add_argument("--list", required=True)
    p.add_argument("--data", default="")
    p.add_argument("--out", default="")
    p.add_argument("--starts", default="half1_af,half1_p1.0,p1.0")
    p.add_argument("--weights", default="0,2.5,3.5,5,7,10,14", help="map weights, cdl on (0: the default trials)")
    p.add_argument("--weights-nocdl", dest="weights_nocdl", default="1.8,2.5,3.5,5,7,10", help="analyze: map weights, cdl off")
    p.add_argument("--tag", default="")
    p.add_argument("--tag-suffix", dest="tag_suffix", default="")
    p.add_argument("--settings", default="", help="celeris: further RefineModel settings (JSON), with --tag-suffix")
    p.add_argument("--nproc", type=int, default=8)
    p.add_argument("--timeout", type=float, default=4 * 3600)
    p.add_argument("--projects", default="", help="where the entries' projects are (default OUT/projects)")
    p.add_argument("--ids", default="")
    p.add_argument("--record", default="")
    p.add_argument("--markdown", default="")
    p.add_argument("--bench-record", dest="bench_record", default="",
                   help="analyze: model-benchmark-2026-11's record (which entries' half maps are of the other hand)")
    p.add_argument("--force", action="store_true")
    p.add_argument("cases", nargs="*")
    a = p.parse_args()
    globals()[a.cmd](a)


if __name__ == "__main__":
    main()

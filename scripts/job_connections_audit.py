# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every connection between job types, checked on a synthetic project (tests/fidelity_project.py build_all: one
finished job of every registered type and the variants whose holdings differ). For each consumer type, each of its
inputs and each producer job:

    listed     the dashboard's chooser offers it: cards (/api/project/candidates, jobinputs.candidates) for particles /
               map / mask / list inputs and plain job inputs of particles or classes; a select of the finished jobs of
               the input's types otherwise (dash.js jobForm opt / posesOptions)
    made       jobs.new_job takes it (the other inputs at a working default), else the refusal or the crash
    resolves   the job made reads what was chosen: a particles input stores the producer's images job and, unless
               poses were given, its poses job; a poses input the producer; a map input a map file of the producer;
               a mask input a mask file of it; a refinement input (CtfRefine / Polish ...) the producer or the
               refinement behind it
    suggested  jobinputs.suggest_next of the producer proposes this consumer with the producer in this input

and the verdict of the cell:

    ok              listed, made, resolves
    refused         not listed, refused with a reason in words
    refused-terse   not listed, refused by a list of job types or "holds no X" only
    listed-refused  the chooser offers it, new_job refuses it (what the form shows is not what runs)
    made-unlisted   new_job takes it, the chooser does not offer it
    wrong           made, but it reads something else than was chosen
    crash           new_job raised something other than ValueError

`expected` (what the job holds against what the input takes - jobinputs.KIND_HOLDS and the input's require; a plain
job input: its declared types) marks the cells where a refusal may be a hole (a valid connection refused) and where
an acceptance may be one (an invalid connection taken). tests/test_job_connections.py fixes every cell's verdict in
tests/data/job-connections.csv, so a new job type or a changed list of types cannot reopen a hole unnoticed.

    python scripts/job_connections_audit.py [--out tests/data/job-connections] [--md REPORT.md] [--only TYPE ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
sys.path.insert(0, os.path.join(HERE, ".."))

# required inputs of a consumer: the producer used while another input is varied (J keys of build_all); the others
# by kind (DEFAULT_BY_KIND) or the first job of the input's types that makes
DEFAULTS = {("Class3D", "poses"): "Refine3D", ("Subtract", "mask"): "MaskCreate", ("LocalRefine", "mask"): "MaskCreate",
            ("MultiBody", "poses"): "Refine3D", ("Select", "source"): "Class2D", ("InitialModel", "class2d"): "Class2D",
            ("ModelMorph", "frames"): "Modes3D", ("StatePathway", "latent"): "Modes3D",
            ("TomoExtract", "picks"): "TomoPick", ("TomoRefine3D", "stacks"): "TomoExtract",
            ("TomoReconstructParticle", "stacks"): "TomoExtract", ("TomoCtfRefine", "stacks"): "TomoRefine3D",
            ("TomoPolish", "stacks"): "TomoRefine3D", ("TomoClass3D", "stacks"): "TomoRefine3D",
            ("SymExpand", "poses"): "Refine3D", ("SubParticles", "poses"): "Refine3D", ("Modes3D", "poses"): "Refine3D",
            ("PlaceMolecules", "particles"): "Refine3D",
            ("HeteroRefine", "references"): "Refine3D", ("DensityModify", "maps"): "Refine3D",
            ("BestMicrographs", "particles"): "Refine3D", ("RefineChain", "refine"): "Refine3D",
            ("Sieve", "refine"): "Refine3D", ("Polish", "refine"): "Refine3D", ("CtfRefine", "refine"): "Refine3D",
            ("Sharpen", "refine"): "Refine3D", ("AttributeGains", "refine"): "Refine3D:chain"}
DEFAULT_BY_KIND = {"particles": "Refine3D", "poses": "Refine3D", "map": "Refine3D", "mask": "MaskCreate"}
# settings a consumer needs to be made at all (an operation, a model, a symmetry ...)
SETTINGS = {
    "VolumeTools": dict(operation="flip_hand"), "ModelValidate": dict(model="6CVM"), "FitModel": dict(model="6CVM"),
    "RefineModel": dict(model="6CVM", resolution_a=4.0), "ModelMap": dict(model="6CVM", resolution_a=8.0),
    "Interfaces": dict(model="6CVM"), "UnexplainedDensity": dict(model="6CVM"), "ModelMorph": dict(model="6CVM"),
    "ModelFromSequence": dict(fasta=">a\n" + "MKV" * 30, find=False), "LigandReport": dict(model="6CVM"), "LigandRestraints": dict(compounds="LIG1 CCO"),
    "Structor": dict(sequences="none"),
    "MotionCtf": dict(apix=1.0, dose_total=40.0), "Pick": dict(diameter_a=40.0), "DeepPick": dict(diameter_a=40.0), "FilamentNet": dict(filament_width_a=60.0),
    "TemplateMatch": dict(diameter_a=40.0), "MultiBody": dict(body_masks="MASK,MASK"),
    "SymExpand": dict(sym="C2"), "SubParticles": dict(vectors="10, 0, 0", group="C2"),
}
# settings for one varied input (the operation that reads it)
SETTINGS_IN = {("VolumeTools", "reference"): dict(operation="align"),
               ("VolumeTools", "maps"): dict(operation="align"),
               ("VolumeTools", "locals"): dict(operation="composite"),
               # a model job is the model: a model file beside it is refused (unexplained.BOTH_MODELS)
               ("UnexplainedDensity", "model_job"): dict(model="")}
# other inputs given with one varied input (the job they go with: the map an operation works on)
EXTRA_IN = {("VolumeTools", "locals"): {"map": "Refine3D"}, ("VolumeTools", "reference"): {"map": "Refine3D"},
            ("VolumeTools", "maps"): {"map": "Refine3D"}}
TERSE = (re.compile(r"must be a [\w/]+ job, not"), re.compile(r"^[\w ]*: \S+ holds no [\w /]+ \(\w+\)$"),
         re.compile(r"cannot take the poses of \S+ \(\w+: [\w/]+ jobs\)$"))
# a proposal refused for a value only the user can give (a model, a mask, a particle diameter): not a hole
NEEDS_USER = re.compile(r"is required|give the model|needs the particle diameter|needs a reference map|"
                        r"no protein component|Particles input|"
                        r"needs filaments you trust|template matching needs a reference map|set the filament width|"
                        r"polishing needs a high-resolution map|no class to use \(none holds|choose local_res_mask|"
                        r"has no resolution - give|is not known: enter the map's resolution|\(no default: |"
                        r"holds no aligned shifts")   # (the last: picks catalog rows the synthetic project lacks)
# a connection left out on purpose with its reason (jobinputs.REFUSED / REFUSED_POSES, tomography's TOMO_PORT)
ON_PURPOSE = re.compile(r" cannot take \S+ as \w+: | cannot take the poses of \S+: |needs a port of its image model|"
                        r"holds no tomography particles")
# a refusal asking for one class of a job with classes (the chooser opens its class cards)
CLASS_ASK = re.compile(r"has classes|choose the class|class maps: add the class|choose them \(classes")
FIELDS = ("consumer", "input", "kind", "producer", "expected", "listed", "made", "resolves", "suggested", "verdict",
          "message")


def _reg():
    from celeris import jobinputs as ji
    return ji._reg()


def by_cards(i, reg) -> bool:
    """inputs.js chosenByCards: particles / map / mask, list inputs, and plain job inputs of particles or classes."""
    from celeris import jobinputs as ji
    if i.kind in ("particles", "map", "mask") or i.many:
        return True
    if i.kind != "job":
        return False
    hs = [set(ji.type_holds(t, reg)) for t in i.types]
    return not any("picks" in h for h in hs) and any(h & {"images", "classes"} for h in hs)


TOMO = ("TomoExtract", "TomoRefine3D", "TomoReconstructParticle", "TomoClass3D")


def expected(prj, i, job, reg, spec_type="") -> bool:
    """What the job holds against what the input takes (a plain job input: its declared types)."""
    from celeris import jobinputs as ji
    if job.type == "RefitCtf":                         # stored as a MotionCtf job (refit_from): holds / is taken as one
        from dataclasses import replace
        job = replace(job, type="MotionCtf")
    if getattr(i, "any_particles", False):            # a job input taking any particles job (InitialModel's class2d):
        from dataclasses import replace as _replace    # what a particles input takes
        i = _replace(i, kind="particles")
    chk = getattr(ji, "STATE_CHECKS", {}).get((spec_type, i.name))   # (absent before the audit: a baseline run)
    if chk is not None and job.type in i.types and chk(prj, job):
        return False                                   # this job's own state (no filaments, a clusters ModeMaps ...)
    if i.kind == "job":                                # (and what it requires: an ImportMap holds a model only
        return job.type in i.types and set(i.require) <= ji.holds(prj, job, reg)   # when given a PDB entry)
    if i.exact:                                        # its declared types, each job holding the kind its type may
        want = set(ji.KIND_HOLDS.get(i.kind, ()))
        th = set(ji.type_holds(job.type, reg))
        return job.type in i.types and (not (th & want) or bool(ji.holds(prj, job, reg) & want)
                                        or i.kind == "particles" and job.type in TOMO)
    if job.type in i.also and ji.refinement_behind(prj, job, reg) is not None:
        return True
    from celeris.tomo_class2d import TOMO_PARTICLE_JOBS
    if i.kind == "particles" and job.type in TOMO_PARTICLE_JOBS and job.type in i.types:
        return True
    if i.kind == "poses" and job.type in TOMO[1:] and job.type in i.types:
        return True                                    # tilt-stack particles at their refined poses (Modes3D)
    h = ji.holds(prj, job, reg)
    if i.kind == "particles" and "classes2d" in h and job.type in i.types:
        return True                                    # a 2D classification named among the types (its particles)
    want = ji.KIND_HOLDS.get(i.kind, ())
    return bool(h & set(want)) and set(i.require) <= h and job.type not in i.exclude



def _second(i, v):
    """The second of two required inputs: a decoy where the input takes one (HeteroRefine refuses one map given twice),
    else the same job again."""
    return "decoy" if "decoy" in (getattr(i, "special", None) or ()) else v

class Audit:
    def __init__(self, P, log=print):
        from celeris import jobs
        self.P, self.prj, self.J = P, P["prj"], P["J"]
        self.reg = _reg()
        self.log = log
        self.jobs = jobs
        self.base = {}
        self._cand = {}
        self.top = int(self.prj.jobs()["id"].max())

    # -- making and forgetting jobs
    def _forget_new(self):
        """Remove every job made after the synthetic project (catalog rows and folders): the next case starts from
        the same project."""
        import sqlite3
        rows = self.prj.jobs()
        new = rows[rows["id"] > self.top]
        if not len(new):
            return
        for r in new.itertuples():
            j = self.prj.job(int(r.id))
            for p in (j.path, j.data_path):
                shutil.rmtree(p, ignore_errors=True)
        with self.prj._db() as c:
            for t in ("jobs", "micrographs", "picks", "chunks"):
                try:
                    c.execute(f"DELETE FROM {t} WHERE {'id' if t == 'jobs' else 'job_id'} > ?", (self.top,))
                except sqlite3.OperationalError:
                    pass
            try:
                c.execute("DELETE FROM maps WHERE job_id > ?", (self.top,))
            except sqlite3.OperationalError:
                pass

    def make(self, typ, inputs, settings=None):
        """(outcome, message, job params): outcome made / refused / crash."""
        try:
            j = self.jobs.new_job(self.prj, typ, inputs, dict(settings or {}))
            out = ("made", "", dict(j.params), j)
        except ValueError as e:
            out = ("refused", str(e).replace("\n", " "), None, None)
        except Exception as e:                       # noqa: BLE001 - a crash is a verdict here
            out = ("crash", f"{type(e).__name__}: {e}".replace("\n", " "), None, None)
        return out

    def settings_for(self, typ, name=""):
        s = dict(SETTINGS.get(typ, {}), **SETTINGS_IN.get((typ, name), {}))
        if "body_masks" in s:
            s["body_masks"] = s["body_masks"].replace("MASK", str(self.J["MaskCreate"].id))
        return s

    def baseline(self, typ):
        """A working set of the required inputs of a consumer (each required input's default), or the failure."""
        if typ in self.base:
            return self.base[typ]
        sp = self.reg[typ]
        ins = {}
        for i in sp.inputs:
            if i.optional:
                continue
            k = DEFAULTS.get((typ, i.name))
            if k is None and i.kind in DEFAULT_BY_KIND and self.J.get(DEFAULT_BY_KIND[i.kind]) is not None \
                    and self.J[DEFAULT_BY_KIND[i.kind]].type in i.types:
                k = DEFAULT_BY_KIND[i.kind]
            if k is None:
                k = next((x for x, j in self.J.items() if j.type in i.types and ":" not in x), None)
            if k is None:
                continue
            v = self.J[k].id
            ins[i.name] = [v, _second(i, v)] if i.many and (i.min_count or 0) >= 2 else [v] if i.many else v
        out = self.make(typ, ins, self.settings_for(typ, i.name))
        self._forget_new()
        self.base[typ] = (ins, out[0], out[1])
        return self.base[typ]

    def J_holds(self, job):
        from celeris import jobinputs as ji
        return ji.holds(self.prj, job, self.reg)

    # -- the chooser
    def listed(self, typ, i, job) -> bool:
        """The chooser: cards from /api/project/candidates, and the selects of poses / plain job inputs pruned to
        the same list (inputs.js pruneSelects): jobinputs.candidates for every input."""
        from celeris import jobinputs as ji
        key = (typ, i.name)
        if key not in self._cand:
            self._cand[key] = {c["id"] for c in ji.candidates(self.prj, typ, i.name)}
        return job.id in self._cand[key]

    # -- what the job made reads
    def resolves(self, typ, i, job, params) -> str:
        from celeris import jobinputs as ji
        prj, reg = self.prj, self.reg
        v = params.get(i.name)
        if getattr(i, "any_particles", False):         # stored as the job chosen (an import: the extraction it made;
            want = job.id                              # a Select of 2D classes: its Class2D, select = it)
            if job.type == "ImportParticles":
                want = ji.images_of(prj, job, reg).id
            if job.type == "Select" and params.get("select") == job.id:
                want = int(params.get(i.name))
            return "yes" if v is not None and int(ji.parse_ref(v)[0]) == want else f"stored {v} instead of {want}"
        if i.kind == "particles" and not i.require and not i.many:
            if v is not None and int(ji.parse_ref(v)[0]) == job.id and "classes2d" in self.J_holds(job):
                return "yes"                           # a 2D classification taken as itself (export, per-class shares)
            try:
                r = ji.resolve_particles(prj, job.id, reg)
            except ValueError as e:
                return f"no particles: {e}"
            if v is not None and int(ji.parse_ref(v)[0]) != r["images"].id:
                return f"images {v} instead of {r['images'].id}"
            pin = next((x for x in self.reg[typ].inputs if x.kind == "poses"), None)
            if pin is not None and r["poses"] is not None:
                q = params.get(pin.name)
                if q in (None, "", 0):
                    return f"poses of {r['poses'].name} lost"
                if int(ji.parse_ref(q)[0]) != r["poses"].id:
                    return f"poses {q} instead of {r['poses'].id}"
            return "yes"
        if i.kind == "poses":
            return "yes" if v is not None and int(ji.parse_ref(v)[0]) == job.id else f"poses {v} instead of {job.id}"
        if i.kind == "map":
            vals = v if isinstance(v, list) else params.get(i.name) if i.setting else v
            if i.many and not vals:
                vals = params.get(i.name) or []
            ref = (vals[0] if isinstance(vals, list) and vals else vals)
            if ref in (None, "", 0):
                return "no map stored"
            jr, k = ji.parse_ref(ref)
            p = ji.map_paths(prj.job(jr), k, prj).get("map")
            return "yes" if p and os.path.exists(p) else "no map file"
        if i.kind == "mask":
            return "yes" if any(job.find(n) for n in ji.MASK_FILES) else "no mask file"
        return "yes"

    # -- one cell
    def cell(self, typ, i, key, sug):
        from celeris import jobinputs as ji
        job = self.J[key]
        sp = self.reg[typ]
        base, ok, _ = self.baseline(typ)
        ins = {k: v for k, v in base.items() if k != i.name}
        if i.kind == "particles":                      # the particles' own poses (choosing particles clears the
            for x in sp.inputs:                        # poses select: "from the particles job", inputs.js)
                if x.kind == "poses":
                    ins.pop(x.name, None)
        v = job.id
        if i.many:
            v = [v, _second(i, v)] if (i.min_count or 0) >= 2 else [v]
        ins[i.name] = v
        for n, k in EXTRA_IN.get((typ, i.name), {}).items():
            ins.setdefault(n, self.J[k].id)
        exp = expected(self.prj, i, job, self.reg, typ)
        lst = self.listed(typ, i, job)
        made, msg, params, _ = self.make(typ, ins, self.settings_for(typ, i.name))
        self._forget_new()
        if made == "refused" and CLASS_ASK.search(msg):    # a job with classes: the chooser opens its class cards;
            c1 = f"{job.id}:1"                                # class 1 chosen
            ins1 = dict(ins, **{i.name: ([c1, f"{job.id}:2"] if (i.min_count or 0) >= 2 else [c1]) if i.many else c1})
            m1, msg1, p1, _ = self.make(typ, ins1, self.settings_for(typ, i.name))
            self._forget_new()
            if m1 == "made":
                made, params, msg = "made+class", p1, ""
            elif m1 == "refused" and not ON_PURPOSE.search(msg):   # (a reason given for the whole job stays)
                msg = msg1
        if made == "refused" and (exp or lst):        # with the consumer's other inputs given too (a reference map
            more = dict(ins)                           # for poses without one, the consensus poses of an extraction)
            for x in sp.inputs:
                if x.kind == "poses" and x.name not in more and "poses" not in self.J_holds(job) \
                        and i.kind == "particles":     # particles without poses: the poses chosen beside them
                    more[x.name] = base.get(x.name) or self.J["Refine3D"].id
                    continue
                if x.optional and x.name not in more and x.kind not in ("poses", "helix") and x.name != i.name:
                    k = DEFAULTS.get((typ, x.name)) or DEFAULT_BY_KIND.get(x.kind)
                    if k and self.J[k].type in x.types:
                        more[x.name] = [self.J[k].id] if x.many else self.J[k].id
            if more != ins:
                m2, msg2, p2, _ = self.make(typ, more, self.settings_for(typ, i.name))
                self._forget_new()
                if m2 == "made":
                    made, params, msg = "made+inputs", p2, msg
        res = self.resolves(typ, i, job, params) if made.startswith("made") else ""
        if made == "crash":
            verdict = "crash"
        elif made.startswith("made") and res != "yes":
            verdict = "wrong"
        elif made.startswith("made"):
            verdict = "ok" if lst else "made-unlisted"
        elif ON_PURPOSE.search(msg):                   # left out on purpose, the reason said (REFUSED, a port)
            verdict = "refused-reason"
        elif NEEDS_USER.search(msg):                   # refused for a setting the user gives, not the connection
            verdict = "needs-setting"
        elif lst:
            verdict = "listed-refused"
        else:
            verdict = "refused-terse" if any(p.search(msg) for p in TERSE) else "refused"
        return dict(consumer=typ, input=i.name, kind=i.kind, producer=key, expected=int(exp), listed=int(lst),
                    made=made, resolves=res, suggested=int((typ, i.name, job.id) in sug), verdict=verdict,
                    message=msg[:400], baseline=ok)

    def suggestions(self):
        """(consumer, input, producer id) of every suggest_next proposal, and the proposals new_job refuses."""
        from celeris import jobinputs as ji
        pairs, bad = set(), []
        for key, j in self.J.items():
            try:
                ss = ji.suggest_next(self.prj, j.id)
            except Exception as e:                     # noqa: BLE001
                bad.append(dict(producer=key, consumer="", inputs="", outcome="crash", message=f"suggest_next: {e}"))
                continue
            for s in ss:
                for n, v in (s.get("inputs") or {}).items():
                    for r in (v if isinstance(v, list) else [v]):
                        try:
                            pairs.add((s["type"], n, int(ji.parse_ref(r)[0])))
                        except (TypeError, ValueError):
                            pass
                if s["type"] == "workflow":            # a named workflow on its slots: what apply would make
                    from celeris import jobworkflows
                    try:
                        p = jobworkflows.plan(self.prj, s["workflow"], dict(s.get("inputs") or {}),
                                              dict(s.get("settings") or {}))
                        made, msg = ("made", "") if p["ok"] else ("refused", "; ".join(map(str, p["errors"])))
                    except Exception as e:             # noqa: BLE001
                        made, msg = "crash", f"{type(e).__name__}: {e}"
                    if made != "made" and not NEEDS_USER.search(msg):     # (as a job row: a setting the user gives)
                        bad.append(dict(producer=key, consumer=f"workflow {s['workflow']}",
                                        inputs=json.dumps(s.get("inputs")), outcome=made, message=msg[:300]))
                    continue
                made, msg, _, _ = self.make(s["type"], dict(s.get("inputs") or {}), dict(s.get("settings") or {}))
                self._forget_new()
                if made != "made" and not NEEDS_USER.search(msg):
                    bad.append(dict(producer=key, consumer=s["type"], inputs=json.dumps(s.get("inputs")),
                                    outcome=made, message=msg[:300]))
        return pairs, bad

    def run(self, only=()):
        sug, bad = self.suggestions()
        rows = []
        for typ, sp in self.reg.items():
            if only and typ not in only:
                continue
            for i in sp.inputs:
                for key in self.J:
                    rows.append(self.cell(typ, i, key, sug))
        return rows, bad


def hole(r) -> str:
    """The class of a hole (docs/job-inputs.md "Connection audit"), or "" for a cell that is not one."""
    e, v = r["expected"] in (1, "1", True), r["verdict"]
    if v == "crash":
        return "crash"
    if v == "wrong":
        return "wrong"
    if v in ("listed-refused", "made-unlisted"):
        return "iv"
    if e and v in ("refused", "refused-terse"):
        return "i"
    if not e and v == "ok":
        return "ii"
    if v == "refused-terse":
        return "iii"
    return ""


def build(root):
    import fidelity_project as fp
    return fp.build_all(root)


def write(rows, bad, out, md_path=""):
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    from collections import Counter
    cnt = Counter(r["verdict"] for r in rows)
    holes = Counter(hole(r) for r in rows if hole(r))
    md = ["# Job connections", "",
          "Generated by `scripts/job_connections_audit.py` on the synthetic project of `tests/fidelity_project.py`"
          " (`build_all`); the rules are in docs/job-inputs.md, \"Connection audit\". One row per consumer input and"
          " producer job; `tests/data/job-connections.csv` has every cell, the message included.", "",
          "| verdict | cells |", "|---|---:|"] + [f"| {k} | {n} |" for k, n in sorted(cnt.items())] + [
          "", "| hole class | cells |", "|---|---:|"] + [f"| {k} | {n} |" for k, n in sorted(holes.items())] + [""]
    md += ["## Cells that are not plain (ok, or refused for a producer that holds nothing the input takes)", "",
           "| consumer | input | producer | listed | made | verdict | hole | message |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        h = hole(r)
        if r["verdict"] == "ok" or (r["verdict"] in ("refused",) and not h):
            continue
        if r["verdict"] == "refused-terse" and not h:
            continue
        md.append(f"| {r['consumer']} | {r['input']} | {r['producer']} | {r['listed']} | {r['made']} | {r['verdict']} | "
                  f"{h} | {r['message'][:160].replace('|', '/')} |")
    md += ["", "## Suggestions that cannot be made as proposed", "", "| producer | consumer | inputs | outcome | message |",
           "|---|---|---|---|---|"] + [f"| {b['producer']} | {b['consumer']} | {b['inputs']} | {b['outcome']} | "
                                     f"{b['message'][:160].replace('|', '/')} |" for b in bad]
    md += ["", "## Accepted connections (ok) per consumer input", ""]
    from collections import defaultdict
    acc = defaultdict(list)
    for r in rows:
        if r["verdict"] == "ok":
            acc[(r["consumer"], r["input"])].append(r["producer"])
    for (c, i), ps in acc.items():
        md.append(f"- {c}.{i}: {', '.join(ps)}")
    if not md_path:
        return
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "..", "tests", "data", "job-connections"))   # + .csv
    ap.add_argument("--md", default="", help="also write a readable report (counts, holes, accepted producers) to this file")
    ap.add_argument("--only", nargs="*", default=())
    ap.add_argument("--root", default="")
    a = ap.parse_args()
    os.environ.setdefault("CELERIS_DEVICE", "cpu")
    t0 = time.time()
    root = a.root or tempfile.mkdtemp(prefix="jobconn_")
    P = build(os.path.join(root, "prj"))
    rows, bad = Audit(P).run(a.only)
    write(rows, bad, a.out, a.md)
    from collections import Counter
    print(Counter(r["verdict"] for r in rows), Counter(hole(r) for r in rows if hole(r)),
          f"{len(bad)} suggestions refused", f"{time.time() - t0:.0f} s")
    if not a.root:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()

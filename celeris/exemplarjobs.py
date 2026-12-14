# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Jobs started from Exemplar (the model editor, web/exemplar.js Jobs tab) on the model as edited now: each is an
ordinary job of the queue (provenance, audit trail, its own page), and its result comes back into the editor as a layer
or a proposal to accept into the working model.

    kind         job type             the result in the editor
    unexplained  UnexplainedDensity   its blobs (Go to, the list) and its z map as the difference-map mesh layer
    refine       RefineModel          the refined model as a ghost; residues, chains or all taken into the working
                                      model as one undoable edit each (take_residues), residues edited since the launch
                                      left as they are unless chosen one by one
    validate     ModelValidate        the full report's numbers beside the editor's (all-atom clashscore, CaBLAM,
                                      EMRinger, FSC) and its residues with problems (Go to); nothing to accept
    structor     Structor             a model built from the map alone (structor.py): its stage models - the C-alpha
                                      trace, the model as built, the refined model, the pruned candidates - shown
                                      while it runs and loaded into the editor's Versions when it has finished (each
                                      shown beside the working model, coloured, or restored: one undoable edit)

The worker (modelzone.serve) runs these as ops (modelzone._handle: launch_job, launched_jobs, job_result, job_ghost,
job_take, job_state). A launch writes the edited model (modelzone written_model: its bonded disulfides as records) to
data/NNN/model_edit/launched/<kind>_K.cif with a side .json (edits, atoms, the editor job), queues the job on it with
the edit job's map (scheduler.queue_job; the dashboard's queue runs it, modelzone_api kicks it), registers the file
(integrity, role input) and enters model.job_launched in the audit trail; the link is kept in
data/NNN/model_edit/launched.json (job, kind, edits at the launch, the model file, its state: open / accepted /
rejected / dismissed). Statuses come from the page's job list (dash.js `jobs`), so following a job costs no poll here.

A model the fit placed in the mirrored map (modelval.mirrored_fit) is refused for unexplained and validate: those
read the map by its file; RefineModel goes through the edit job (model_job), which carries the mirrored frame.
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np
from . import pathmap

LINKS = "launched.json"
KINDS = {
    "unexplained": dict(type="UnexplainedDensity", name="Find unexplained density",
                        what="the map minus the edited model's map in the half maps' noise: blobs and the z map"),
    "refine": dict(type="RefineModel", name="Refine the whole model",
                   what="the edited model refined in the map as a job (rotamers, peptide flips, B); its model as a ghost to take residues, chains or all from"),
    "validate": dict(type="ModelValidate", name="Validate (full report)",
                     what="the full model-vs-map report of the edited model: FSC, CCs, Q, all-atom clashscore, CaBLAM, EMRinger, geometry"),
    "structor": dict(type="Structor", name="Build model (Structor)",
                     what="a new model built from the map alone (not from the edited model): the C-alpha trace, the model "
                          "as built and the refined model, loaded into Versions to show beside the working model or restore"),
}
# the settings the page may change per kind (everything else is set here from the edit job)
USER_SETTINGS = {
    "unexplained": {"use_halves": bool, "local_filter": bool, "z_threshold": float},
    "refine": {"rotamers": bool, "peptide_flips": bool, "adp": bool, "map_weight": float},
    "validate": {"q_scores": bool},
    "structor": {"sequences": str, "components": str, "seqfree_types": str, "resolution_a": float, "refine": bool,
                 "side_chains": bool, "gpus": str},
}
STATES = ("open", "accepted", "rejected", "dismissed")
TOP_RESIDUES = 200                    # validate: the residues with problems sent to the page (worst first)
_LOCK = threading.Lock()


def links_path(job) -> str:
    from .modelzone import edit_dir
    return os.path.join(edit_dir(job), LINKS)


def read_links(job) -> list:
    try:
        with open(links_path(job), encoding="utf-8") as f:
            d = json.load(f)
        return list(d.get("jobs") or []) if isinstance(d, dict) else []
    except (OSError, ValueError):
        return []


def _write_links(job, L: list):
    p = links_path(job)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(jobs=L), f, indent=1)
    pathmap.replace(tmp, p)


def _settings(kind: str, given: dict | None) -> dict:
    allowed, out = USER_SETTINGS[kind], {}
    for k, v in (given or {}).items():
        if k not in allowed:
            raise ValueError(f"{KINDS[kind]['name']}: {k} is not a setting the editor passes (it takes "
                             f"{', '.join(allowed)}; the job's own form has the rest)")
        t = allowed[k]
        out[k] = bool(v) if t is bool else t(v)
    return out


def _map_ref(j):
    m = (j.params or {}).get("map")
    if m in (None, "", 0):
        raise ValueError(f"{j.name} names no map job (a map file given by path): Save as job, then start the job from "
                         "the saved job's page")
    return m


def _edit_settings(j):
    """The edit job's settings object (RefineModel / FitModel / ModelFromSequence), for cls, use_half, cdl, b_max."""
    from .jobspec import settings_of
    from . import modelrefine as mr
    if j.type == "RefineModel":
        return settings_of(j, mr.RefineModelSettings)
    if j.type == "FitModel":
        from .modelfit import FitModelSettings
        return settings_of(j, FitModelSettings)
    if j.type == "Structor":
        from .structor import StructorSettings
        return settings_of(j, StructorSettings)
    from .seqmodel import ModelFromSequenceSettings
    return settings_of(j, ModelFromSequenceSettings)


def mirrored_fit_of(project, j):
    """The fit that placed the edit job's model in the mirrored map, as RefineModel's _setup finds it for a refinement
    of this model: modelval.mirrored_fit of the job, and for a RefineModel that names a model file and a model_job (a
    refinement launched from here: its file is in the model_job's frame) of that model_job - mirrored_fit stops at a
    model file, while _setup follows model_job regardless."""
    from . import modelval as mv
    for _ in range(12):
        fit = mv.mirrored_fit(project, j)
        if fit is not None or j is None:
            return fit
        nxt = (j.params or {}).get("model_job") if j.type == "RefineModel" else None
        if nxt in (None, "", 0):
            return None
        j = project.job(nxt)
    return None


def plan(project, j, eng, kind: str, path_rel: str, given: dict | None = None) -> tuple:
    """(job type, inputs, settings) of a launch of `kind` on the model file path_rel (project-relative)."""
    from . import modelrefine as mr
    from . import modelval as mv
    if kind not in KINDS:
        raise ValueError(f"no job kind {kind!r}: {', '.join(KINDS)}")
    user = _settings(kind, given)
    s = _edit_settings(j)
    cls = int(getattr(s, "cls", 0) or 0)
    res = float(eng.res)
    use_half = int(getattr(s, "use_half", 0) or 0) if j.type == "RefineModel" else 0
    mp = str(getattr(s, "map_path", "") or "")
    mref = (j.params or {}).get("map") if kind == "structor" and mp else _map_ref(j)
    fit = mirrored_fit_of(project, j)
    if kind == "structor":
        if fit is not None:
            raise ValueError(f"{j.name}'s model sits in the mirrored map (the fit chose the other hand): Structor builds "
                             "in the map as it is - flip the map's hand (Volume tools) and build there")
        user.pop("gpus", None)
        sett = dict(cls=cls, resolution_a=res)
        sett.update(user)                          # (the dialog's resolution over the editor's)
        if mp:                                     # (the edit job's map file comes before its map input, as in the fit)
            sett["map_path"] = mp
        return "Structor", ({} if mp else {"map": mref}), sett
    if kind in ("unexplained", "validate") and fit is not None:
        raise ValueError(f"{j.name}'s model sits in the mirrored map (the fit chose the other hand): "
                         f"{KINDS[kind]['name']} reads the map file as it is - Save as job and refine it first, or "
                         "start Refine the whole model")
    if kind == "unexplained":
        if use_half:
            raise ValueError(f"{j.name} refined against half map {use_half} alone: the difference map uses both halves, "
                             f"half map {3 - use_half} (its FSC_free test) among them")
        sett = dict(model=path_rel, resolution_a=res, cls=cls, **user)
        return "UnexplainedDensity", {"map": mref}, sett
    if kind == "validate":
        sett = dict(model=path_rel, resolution_a=res, cls=cls, work_half=use_half,
                    origin_a=[float(v) for v in np.asarray(eng.origin, np.float64)], **user)
        return "ModelValidate", {"map": mref, "compare": j.id}, sett
    sett = dict(model=path_rel, resolution_a=res, cls=cls, use_half=use_half, morph="off", build_side_chains=False,
                truncate="off", cdl=bool(getattr(s, "cdl", False)), b_max=float(getattr(s, "b_max", mr.B_MAX)), **user)
    from . import ligandcif                    # (the session's ligand dictionaries: the refinement restrains with them)
    lig = ligandcif.session_paths(eng)
    if lig:
        sett["ligand_restraints"] = ", ".join(lig)
    # model_job: the job whose chain RefineModel's _setup follows to a mirrored fit (the edit job, unless that chain stops
    # at its model file - then the fit itself), so the edited model is refined in the frame it sits in
    frame = j if mv.mirrored_fit(project, j) is fit else fit
    return "RefineModel", {"map": mref, "model_job": frame.id}, sett


def launch(project, j, eng, kind: str, given: dict | None = None, label: str = "") -> dict:
    """The model as edited now written beside the edits and a job of `kind` queued on it (module docstring). Returns
    the link entry (job name, id, type, kind, edits, model, time, state)."""
    from . import audit, integrity
    from . import modelval as mv
    from .modelzone import edit_dir, export_stem
    from .scheduler import queue_job
    if kind not in KINDS:
        raise ValueError(f"no job kind {kind!r}: {', '.join(KINDS)}")
    if eng.pending is not None or eng.live is not None or getattr(eng, "build_open", None) is not None:
        raise ValueError("accept or reject the open edit first: the job takes the model as accepted")
    d = os.path.join(edit_dir(j), "launched")
    os.makedirs(d, exist_ok=True)
    k = 1 + sum(1 for f in os.listdir(d) if f.startswith(f"{kind}_") and f.endswith(".cif"))
    path = os.path.join(d, f"{kind}_{k}.cif")
    rel = project.rel(path)
    typ, inputs, sett = plan(project, j, eng, kind, rel, given)      # (refused before any file is written)
    edits = int(eng.edit_count())
    if kind == "structor":                     # (built from the map: the edited model is not its input)
        g = str((given or {}).get("gpus") or "").strip()
        nj = queue_job(project, typ, inputs, sett, label or f"structor_of{int(j.id):03d}", params={"gpus": g} if g else None)
        audit.record(project, "model.job_launched", nj, source=j.name, kind=kind, type=typ, edits=edits)
        entry = dict(job=nj.name, id=int(nj.id), type=typ, kind=kind, edits=edits, model=None,
                     time=round(time.time(), 1), state="open")
        with _LOCK:
            L = read_links(j)
            L.append(entry)
            _write_links(j, L)
        return entry
    model = eng.written_model()
    mv.write_cif(path, model, name=f"{j.name} edited ({edits} edits)")
    with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(source=j.name, kind=kind, type=typ, edits=edits, atoms=int(eng.T.n), stem=export_stem(j, eng),
                       time=time.time()), f)
    nj = queue_job(project, typ, inputs, sett, label or f"{kind}_of{int(j.id):03d}_{edits}edits")
    integrity.register(project, [path], nj, "input", "edited model")
    audit.record(project, "model.job_launched", nj, source=j.name, kind=kind, type=typ, edits=edits, model=rel,
                 sha256=integrity.sha256_file(path))
    entry = dict(job=nj.name, id=int(nj.id), type=typ, kind=kind, edits=edits, model=rel, time=round(time.time(), 1),
                 state="open")
    with _LOCK:
        L = read_links(j)
        L.append(entry)
        _write_links(j, L)
    return entry


def _entry(j, launched) -> dict:
    for e in read_links(j):
        if str(e.get("job")) == str(launched) or str(e.get("id")) == str(launched).lstrip("0") or \
                str(e.get("id")).zfill(3) == str(launched)[:3]:
            return e
    raise ValueError(f"{launched} was not started from this editor")


def set_state(j, launched, state: str) -> dict:
    if state not in STATES:
        raise ValueError(f"state {state!r}: {', '.join(STATES)}")
    with _LOCK:
        L = read_links(j)
        e = _entry(j, launched)
        for x in L:
            if x.get("job") == e["job"]:
                x["state"] = state
                x["state_time"] = round(time.time(), 1)
                e = x
        _write_links(j, L)
    return e


def _finished(project, e):
    nj = project.job(e["id"])
    if nj.status != "finished":
        raise ValueError(f"{nj.name} is {nj.status}: its result comes when it has finished")
    return nj


def result(project, j, eng, launched) -> dict:
    """What a finished launched job brings back (module docstring), in the editor's frame (voxels of its map)."""
    e = _entry(j, launched)
    nj = _finished(project, e)
    S = project.summary_of(nj) or {}
    out = dict(entry=e, job=nj.name, kind=e["kind"], type=nj.type, edits_at_launch=e.get("edits"),
               edits_now=int(eng.edit_count()), seconds=S.get("seconds"), warnings=list(S.get("warnings") or [])[:8])
    if e["kind"] == "unexplained":
        out.update(_blobs(project, nj, eng))
    elif e["kind"] == "refine":
        out["numbers"] = _numbers(S, S.get("input") or {})
        out["improvement"] = S.get("improvement")
    elif e["kind"] == "validate":
        out.update(_validation(project, nj, eng, S))
    elif e["kind"] == "structor":
        out["numbers"] = {k: S.get(k) for k in ("residues_built", "chains", "sequence_coverage", "residues_guessed",
                                                "cc_mask", "q_mean", "mode") if S.get(k) is not None}
    return out


def _half_tested(d: dict) -> bool:
    """Whether an UnexplainedDensity job tested its blobs on half maps: its stats' half_test, else (jobs made before
    it) half-map scales or a blob's cv z. The difference's source is no sign of it: use_halves off differences the map
    and still tests the halves."""
    st = d.get("stats") or {}
    if "half_test" in st:
        return bool(st["half_test"])
    return bool(st.get("half_scale_bands")) or any(b.get("cv_z1") is not None for b in d.get("blobs") or [])


def _blobs(project, nj, eng) -> dict:
    """An UnexplainedDensity job's blobs as the editor's op difference gives its own (modelzone.DIFF_KEYS; centroid /
    site in the editor's voxels, from the blobs' coordinates in A) and its z map as the layer's file."""
    from .modelzone import DIFF_BLOBS, DIFF_KEYS
    p = nj.find("blobs.json")
    if not p:
        raise ValueError(f"{nj.name} has no blobs.json")
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    o, a = np.asarray(eng.origin, np.float64), float(eng.apix)
    B = list(d.get("blobs") or [])
    B.sort(key=lambda b: (b.get("rank") is None, -(b.get("integrated_z") or 0)))      # (reproducible counted first)
    rows = []
    for b in B[:DIFF_BLOBS]:
        r = {k: b.get(k) for k in DIFF_KEYS}
        if b.get("centroid") is not None:
            c = np.asarray(b["centroid"], np.float64)
            r["centroid_vox"] = [round(float(v), 2) for v in (c - o) / a]
            if b.get("site_vox") is not None and b.get("centroid_vox") is not None:     # (site = centroid + its offset)
                off = np.asarray(b["site_vox"], np.float64) - np.asarray(b["centroid_vox"], np.float64)
                r["site_vox"] = [round(float(v), 2) for v in (c - o) / a + off]
        rows.append(r)
    zp = nj.find("difference_z.mrc")
    st = d.get("stats") or {}
    return dict(blobs=rows, n_blobs=len(B), counted=int(sum(1 for b in B if b.get("counted"))),
                halves=_half_tested(d),
                z_map=project.rel(zp) if zp else None, z_rev=int(os.path.getmtime(zp) * 1000) if zp else 0,
                resolution_a=st.get("resolution_a"), from_job=nj.name)


NUMBER_KEYS = (("q_mean", "Q", 3, 1), ("cc_mask", "CC_mask", 3, 1), ("rama_outliers_pct", "Rama outliers %", 2, -1),
               ("rotamer_outliers_pct", "Rotamer outliers %", 2, -1), ("clash_score", "Clashscore", 2, -1),
               ("bond_rmsd", "Bonds rmsd", 4, -1), ("angle_rmsd", "Angles rmsd", 2, -1))


def _numbers(S: dict, before: dict) -> list:
    heavy = S.get("clash_kind") != "all-atom"      # (a quick or older report: heavy-atom contacts, never called a clashscore)
    return [dict(key=k, label="Heavy-atom contacts / 1000" if k == "clash_score" and heavy else lab, digits=dg, dir=dr,
                 before=before.get(k), after=S.get(k)) for k, lab, dg, dr in NUMBER_KEYS
            if S.get(k) is not None or before.get(k) is not None]


VALIDATE_KEYS = ("q_mean", "q_expected", "cc_mask", "cc_volume", "map_model_masked_0.5_a", "map_model_masked_0.143_a",
                 "rama_favoured_pct", "rama_outliers_pct", "rotamer_outliers_pct", "clash_score",
                 "cablam_outliers_pct", "cablam_ca_outliers_pct", "emringer_score", "bond_rmsd", "angle_rmsd",
                 "cbeta_outliers", "cis_peptides", "twisted_peptides")


def _validation(project, nj, eng, S: dict) -> dict:
    """A ModelValidate job's key numbers and its residues with problems (modelgeom.residue_problems on its report's
    table), each with the editor's residue index (by chain:number; -1 when the editor has no such residue now)."""
    from . import modelgeom as mg
    from .modeltools import residue_keys
    numbers = {k: S.get(k) for k in VALIDATE_KEYS if S.get(k) is not None}
    cv, ck = mg.clash_number(S)                # clash_score: MolProbity's clashscore; heavy-atom contacts under their own name
    numbers.pop("clash_score", None)
    if cv is not None:
        numbers["clash_score" if ck == "all-atom" else "heavy_contacts"] = cv
    p = nj.find("report.json")
    items = []
    if p:
        with open(p, encoding="utf-8") as f:
            t = (json.load(f).get("residues")) or {}
        n = len(t.get("key") or [])
        idx = {":".join(x.strip() for x in str(k).split(":", 1)): i for i, k in enumerate(residue_keys(eng.model).tolist())}
        qe = S.get("q_expected")
        for i in range(n):
            f_ = mg.residue_problems(t, i, qe)
            if not f_:
                continue
            ch, num = str(t["chain"][i]), str(t["num"][i]).strip()
            w = sum(mg.problem_weight(k, v) for k, v in f_.items() if k not in mg.MINOR_KINDS)
            items.append(dict(key=str(t["key"][i]), residue=idx.get(f"{ch}:{num}", -1), weight=int(w),
                              problems=[dict(kind=k, text=v) for k, v in f_.items()]))
        items.sort(key=lambda x: -x["weight"])
    return dict(numbers=numbers, residues=items[:TOP_RESIDUES], n_residues=len(items))


def _job_model(project, nj):
    from . import modelval as mv
    p = mv.model_file(nj)
    if not p:
        raise ValueError(f"{nj.name} holds no atomic model")
    return mv.read_model(p)


def _edited_since(project, eng, e, job_model=None) -> list:
    """The residues (editor indices) whose atoms moved since the launch (the launch's model file against now) to
    somewhere other than the job's own model puts them (job_model: a residue taken from the job is not an edit of the
    user's: a later Take all / chain takes the rest)."""
    from . import modelval as mv
    from .modelzone import atom_keys
    p = os.path.join(project.root, e["model"])
    if not os.path.exists(p):
        return []
    keys = atom_keys(eng.model).tolist()
    x = np.asarray(eng.x, np.float64)

    def differs(m):
        kv = {k: i for i, k in enumerate(atom_keys(m).tolist())}
        idx = np.asarray([kv.get(k, -1) for k in keys], np.int64)
        out = idx < 0                                # (an atom that model has not: added since)
        ok = ~out
        out[ok] = np.abs(np.asarray(m.xyz, np.float64)[idx[ok]] - x[ok]).max(1) > 1e-3
        return out
    moved = differs(mv.read_model(p))
    if job_model is not None:
        moved &= differs(job_model)
    return sorted({int(r) for r in np.asarray(eng.T.atom_res)[moved]})


def ghost(project, j, eng, launched, moved_a: float = 0.5) -> dict:
    """A launched job's model under the present trace (modelzone ghost_of: xyz per trace atom, residues that differ by
    more than moved_a) and the residues edited since the launch."""
    e = _entry(j, launched)
    nj = _finished(project, e)
    m = _job_model(project, nj)
    g = eng.ghost_of(m, moved_a)
    g["edited_since"] = _edited_since(project, eng, e, m)
    g["job"] = nj.name
    return g


def take(project, j, eng, launched, residues=None, chains=None, every: bool = False, include_edited: bool = False) -> dict:
    """Residues of a launched job's model taken into the working model as one edit (modelzone.take_residues): the
    residues given, every residue of the chains given, or (every) the whole model; the residues edited since the launch
    are left out unless include_edited (the page passes it for residues chosen one by one)."""
    from .modelzone import take_residues
    e = _entry(j, launched)
    nj = _finished(project, e)
    m = _job_model(project, nj)
    if every:
        rr = list(range(eng.nres))
    elif chains:
        from .modeltools import residue_keys
        want = {str(c) for c in chains}
        ch = [k.split(":", 1)[0] for k in residue_keys(eng.model).tolist()]
        rr = [r for r in range(eng.nres) if ch[r] in want]
    else:
        rr = [int(r) for r in (residues or [])]
    skipped = []
    if not include_edited:
        ed = set(_edited_since(project, eng, e, m))
        skipped = [r for r in rr if r in ed]
        rr = [r for r in rr if r not in ed]
    if not rr:
        raise ValueError("nothing to take: every residue chosen was edited since the job started"
                         if skipped else "no residues chosen")
    scope = "all" if every else (f"chain{'s' if len(chains) > 1 else ''} {', '.join(chains)}" if chains else None)
    out = take_residues(eng, m, rr, lambda n: f"take {scope or str(n) + ' residue' + ('s' if n != 1 else '')} from {nj.name}",
                        none=f"none of these residues has the same atoms in {nj.name}")
    out["skipped_edited"] = skipped
    return out


# ------------------------------------------------------------------------------------------------- Structor's stages
STAGE_COLOURS = dict(trace="#f5c242", built="#c792ea", refined="#7ee08a", pruned="#9a9a9a")   # the page's defaults
CA_ONLY_RESTORE = False               # a C-alpha trace as the working model: the editor's restraints need a backbone


def structor_job_of(project, j, launched=None):
    """The Structor build behind `launched` (a launched job of this editor), else the edit job itself when it is one
    (a Structor job, or a Model from sequence job with source structor)."""
    if launched not in (None, ""):
        return project.job(_entry(j, launched)["id"])
    if j.type == "Structor" or (j.params or {}).get("source") == "structor":
        return j
    raise ValueError(f"{j.name} is not a Structor build: start one with Build model (Structor)")


def _stages_file(nj) -> dict:
    from .structor import STAGES_FILE
    p = nj.find(STAGES_FILE)
    if not p:
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


GHOST_MAX_ATOMS = 120000     # (trace_dict's limit for bonds: a larger model is drawn by its C-alphas)


def _ghost_trace(m, eng) -> dict:
    """trace_dict of a model for a ghost: its C-alphas alone when it has more atoms than trace_dict draws bonds for."""
    from . import modelval as mv
    if len(m) > GHOST_MAX_ATOMS:
        m = mv.subset(m, np.flatnonzero(np.char.strip(np.asarray(m.name).astype(str)) == "CA"))
    return mv.trace_dict(m, float(eng.apix), np.asarray(eng.origin, np.float64), "", max_atoms=GHOST_MAX_ATOMS)


def _ghost_of_file(project, eng, path: str) -> dict:
    """A model file as a ghost in the editor's voxels: {xyz (flat), pairs (flat bond indices), atoms, residues}."""
    from . import modelval as mv
    m = mv.read_model(path)
    t = _ghost_trace(m, eng)
    return dict(xyz=t["xyz"], pairs=t["bonds"], atoms=int(t.get("n_atoms") or len(t["xyz"]) // 3),
                residues=int(len((t.get("residues") or {}).get("key") or [])))


def _progress_of(nj) -> dict:
    try:
        with open(os.path.join(nj.path, "progress.json"), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    lab = dict((k, l) for k, l, *_ in d.get("stages") or [])
    keys = [x[0] for x in d.get("stages") or []]
    st = d.get("stage")
    return dict(stage=st, label=lab.get(st, st), step=(keys.index(st) + 1) if st in keys else None, of=len(keys),
                left_s=d.get("left_s"))


def structor_stages(project, j, eng, launched=None, ghosts=False) -> dict:
    """A Structor build as it goes: status, progress, the stage models written so far (with the version each was
    loaded as), and the last refinement level's C-alphas (live, as a ghost in the editor's voxels); ghosts: each
    stage model as a ghost too."""
    from .structor import LIVE_FILE, STAGE_LABELS
    nj = structor_job_of(project, j, launched)
    d = _stages_file(nj)
    loaded = {(v.get("source"), v.get("stage")): v["id"] for v in _versions(eng) if v.get("stage")}
    stages = []
    for x in d.get("stages") or []:
        k = x.get("key")
        row = dict(key=k, label=x.get("label") or STAGE_LABELS.get(k, k), file=x.get("file"), atoms=x.get("atoms"),
                   residues=x.get("residues"), chains=x.get("chains"), colour=STAGE_COLOURS.get(k),
                   version=loaded.get((nj.name, k)))
        if ghosts and x.get("file"):
            p = os.path.join(project.root, x["file"])
            if os.path.exists(p):
                row["ghost"] = _ghost_of_file(project, eng, p)
        stages.append(row)
    live = None
    lp = nj.find(LIVE_FILE) if nj.status == "running" else None
    if lp:
        try:
            with open(lp, encoding="utf-8") as f:
                L = json.load(f)
            P = (np.asarray(L["xyz"], np.float64).reshape(-1, 3) - np.asarray(eng.origin, np.float64)[None]) / float(eng.apix)
            ch = L.get("chain") or []
            pairs = [i for k in range(len(P) - 1) if k + 1 < len(ch) and ch[k] == ch[k + 1]
                     and np.linalg.norm(P[k + 1] - P[k]) * float(eng.apix) < 4.5 for i in (k, k + 1)]
            live = dict(n=L.get("n"), label=L.get("label"), xyz=np.round(P, 2).ravel().tolist(), pairs=pairs)
        except (OSError, ValueError, KeyError):
            live = None
    S = project.summary_of(nj) if nj.status == "finished" else {}
    return dict(job=nj.name, id=int(nj.id), status=nj.status, mode=d.get("mode") or S.get("mode"),
                weights=d.get("weights"), progress=_progress_of(nj) if nj.status == "running" else {},
                stages=stages, live=live, done=bool(d.get("done")),
                numbers={k: S.get(k) for k in ("residues_built", "chains", "sequence_coverage", "residues_guessed",
                                               "residues_pruned", "cc_mask", "q_mean") if S.get(k) is not None},
                hand=S.get("hand"), mirrored=bool(S.get("hand_flipped")),
                warnings=list(S.get("warnings") or [])[:8])


def _versions(eng) -> list:
    from .modelzone import list_versions
    return list_versions(eng)


def load_structor_stages(project, j, eng, launched=None) -> dict:
    """A finished Structor build's stage models put into the editor's Versions (the working model is not changed):
    each its own version (source = the build's job, stage), once."""
    from . import modelval as mv
    from .modelzone import _vdir, _write_index, list_versions, save_model
    from .structor import STAGE_LABELS
    nj = structor_job_of(project, j, launched)
    if nj.status != "finished":
        raise ValueError(f"{nj.name} is {nj.status}: its models come when it has finished")
    d = _stages_file(nj)
    S = project.summary_of(nj) or {}
    if S.get("hand_flipped") and nj.id != j.id:
        raise ValueError(f"{nj.name} built in the map's mirror image (the map has the other hand: "
                         f"{S.get('hand_why') or 'its helices are left-handed'}): its models do not sit in this "
                         f"editor's map - open {nj.name} itself to edit them in that map")
    added = []
    with _LOCK:
        L = list_versions(eng)
        have = {(v.get("source"), v.get("stage")) for v in L}
        for x in d.get("stages") or []:
            k = x.get("key")
            if (nj.name, k) in have or not x.get("file"):
                continue
            p = os.path.join(project.root, x["file"])
            if not os.path.exists(p):
                continue
            m = mv.read_model(p)
            vid = 1 + max([v["id"] for v in L] or [0])
            fn = f"v{vid}.npz"
            save_model(os.path.join(_vdir(eng), fn), m)
            ca_only = bool(len(m)) and set(np.asarray(m.name).astype(str).tolist()) <= {"CA"}
            stats = dict(cc_mask=S.get("cc_mask"), q=S.get("q_mean")) if k == "refined" else None
            v = dict(id=vid, name=f"{nj.name}: {STAGE_LABELS.get(k, k)}", time=time.time(), edits=eng.edit_count(),
                     atoms=int(len(m)), auto=False, file=fn, stats=stats, last="", source=nj.name, stage=k,
                     ca_only=ca_only, colour=STAGE_COLOURS.get(k), mode=d.get("mode") or S.get("mode"))
            L.append(v)
            added.append(v)
        if added:
            _write_index(eng, L)
    return dict(added=added, versions=list_versions(eng), job=nj.name)


def autoload_own_stages(project, j, eng) -> list:
    """An editor opened on a Structor build itself: its stage models in Versions from the start (once)."""
    if not (j.type == "Structor" or (j.params or {}).get("source") == "structor") or j.status != "finished":
        return []
    if not _stages_file(j):
        return []
    try:
        return load_structor_stages(project, j, eng)["added"]
    except (OSError, ValueError) as e:
        eng.log(f"[zone] Structor's stage models: {e}")
        return []


def version_ghost(project, eng, vid: int) -> dict:
    """A version's model as a ghost (show / hide beside the working model, coloured on the page)."""
    from .modelzone import _vdir, load_model
    from . import modelval as mv
    v = next((x for x in _versions(eng) if x["id"] == int(vid)), None)
    if v is None:
        raise ValueError(f"no version {vid}")
    p = os.path.join(_vdir(eng), v["file"])
    if not os.path.exists(p):
        raise ValueError(f"version {vid}'s file is missing")
    m = load_model(p)
    t = _ghost_trace(m, eng)
    return dict(id=int(vid), name=v["name"], xyz=t["xyz"], pairs=t["bonds"], colour=v.get("colour"),
                atoms=int(len(m)), ca_only=bool(v.get("ca_only")))


def structor_options(project, j, eng) -> dict:
    """What the Build model (Structor) dialog shows: the sample's protein components with a sequence (name, chains,
    copies, length), the editor's map resolution, whether the weights are installed (else downloaded at the start)."""
    from . import structor as so
    try:
        _, _, comps = so.sample_sequences(project)
    except (OSError, ValueError):
        comps = []
    try:
        so.weights_path(download=False)
        have = True
    except ValueError:
        have = False
    mirrored = mirrored_fit_of(project, j) is not None
    return dict(components=comps, resolution_a=float(eng.res), weights_installed=have, weights=so.WEIGHTS["name"],
                trained_on=so.WEIGHTS["trained_on"], mirrored=mirrored, map=(j.params or {}).get("map"))

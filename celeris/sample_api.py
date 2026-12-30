# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the project's sample (sample.py; web/samplepick.js: Project > Sample, the header chip's drawer,
the job forms' "from sample" pickers):

    GET  /api/project/sample?since=REV&collection=1   {rev, sample, derived, choices, options[, collection]} - or {rev,
                                                       unchanged: true} when REV is current (project.json unchanged)
    POST /api/project/sample          {sample}: save the whole record -> the same payload
    POST /api/project/sample/fetch    {pdb?, emdb?, uniprot?, alphafold?, sample?, apply?}: public records (RCSB, EMDB,
                                      UniProt, AlphaFold DB) merged into `sample` (the form's unsaved values; default
                                      the saved record) -> {sample, filled, errors, info, derived, choices}; saved only
                                      with apply. The only endpoint here that goes to the network, and only on a click
    POST /api/project/sample/measure  {job (a map job, "job:class"), model (PDB / AlphaFold id or a project file)} -> sizes
                                      (longest_a, diameter_a, extents_a, source)
    POST /api/project/sample/level    {job, cls?, volume_a3 | component?, lowpass_a?}: MaskCreate's threshold enclosing
                                      that volume (default: the whole sample's) on that map
    POST /api/project/sample/fasta    {text, sample?, replace?, copies?, apply?}: a FASTA file's entries as components
                                      (sample.add_fasta) -> {sample, added, updated, derived, choices}; saved with apply
    POST /api/project/sample/structures {component, sample?, email?, pdb?, apply?}: predicted / deposited structures for
                                      one component's sequence (seqfind.search_component: the AlphaFold DB, the RCSB
                                      sequence search, EBI BLAST with an e-mail) -> {sample, component, hits, errors,
                                      steps}; a network call, only on its click

Every path starts with /api/project, so webapp's which_project middleware guards it (the request's project) like the others.
"""
from __future__ import annotations


def router(project_of):
    from fastapi import APIRouter, Body, HTTPException

    from . import sample as sm
    from .figjson import _clean

    r = APIRouter()

    def bad(fn):
        try:
            return fn()
        except (ValueError, KeyError, TypeError, OSError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    def payload(prj, s=None, collection=False):
        s = sm.read(prj) if s is None else s
        out = dict(rev=sm.rev(prj), sample=s, derived=sm.derived(s), choices=sm.choices(s), empty=sm.is_empty(s),
                   options=dict(particle_types=[list(x) for x in sm.PARTICLE_TYPES], kinds=list(sm.KINDS),
                                ligand_kinds=list(sm.LIGAND_KINDS)))
        if collection:
            out["collection"] = sm.collection(prj)
        return _clean(out)

    @r.get("/api/project/sample")
    def sample_get(since: str = "", collection: int = 0):
        prj = project_of()
        rv = sm.rev(prj)
        if since and since == rv and not collection:
            return dict(rev=rv, unchanged=True)
        return payload(prj, collection=bool(collection))

    @r.post("/api/project/sample")
    def sample_post(body: dict = Body(...)):
        prj = project_of()
        s = bad(lambda: sm.save(prj, body.get("sample") or {}))
        return payload(prj, s)

    @r.post("/api/project/sample/fetch")
    def sample_fetch(body: dict = Body(...)):
        prj = project_of()
        out = bad(lambda: sm.fetch(prj, pdb=body.get("pdb") or (), uniprot=body.get("uniprot") or (),
                                   emdb=body.get("emdb") or (), alphafold=body.get("alphafold") or (),
                                   apply=bool(body.get("apply")),
                                   base=sm.normalize(body["sample"]) if body.get("sample") else None))
        out["choices"] = sm.choices(out["sample"])
        if body.get("apply"):
            out["rev"] = sm.rev(prj)
        return _clean(out)

    @r.post("/api/project/sample/measure")
    def sample_measure(body: dict = Body(...)):
        prj = project_of()
        if body.get("model"):
            from .modelval import is_alphafold_id, is_pdb_id, model_source
            spec = str(body["model"]).strip()
            if not (is_pdb_id(spec) or is_alphafold_id(spec)):
                # a file: the project's only (a read any user of the project may ask; the page sends ids)
                from .filesend import project_file
                spec = project_file(prj.root, spec)[1]

            def model():
                return sm.measure_model(model_source(prj, spec, log=lambda *a: None))
            return _clean(bad(model))
        if body.get("job"):
            s = sm.read(prj)
            d = sm.derived(s)
            return _clean(bad(lambda: sm.measure_map(prj, str(body["job"]), d["mass_da"], int(body.get("cls") or 0),
                                                     volume_a3=d["volume_a3"])))
        raise HTTPException(400, "give a map job or a model to measure")

    @r.post("/api/project/sample/level")
    def sample_level(body: dict = Body(...)):
        prj = project_of()
        s = sm.read(prj)

        def level():
            v = float(body.get("volume_a3") or 0)
            if not v:
                c = sm.component_of(s, body.get("component") or "")
                d = sm.derived(s)
                v = d["volume_a3"] if c is None else next(
                    x["volume_a3"] for x, cc in zip(d["components"], s["components"]) if cc is c)
            if not v:
                raise ValueError("the sample has no mass (sequences or masses) to give a volume: Project > Sample")
            return sm.volume_level(prj, str(body["job"]), v, int(body.get("cls") or 0), float(body.get("lowpass_a") or 0))
        return _clean(bad(level))

    @r.post("/api/project/sample/fasta")
    def sample_fasta(body: dict = Body(...)):
        prj = project_of()
        out = bad(lambda: sm.add_fasta(prj, str(body.get("text") or ""), replace=bool(body.get("replace")),
                                       copies=int(body.get("copies") or 0), apply=bool(body.get("apply")),
                                       base=body.get("sample") or None))
        out["choices"] = sm.choices(out["sample"])
        if body.get("apply"):
            out["rev"] = sm.rev(prj)
        return _clean(out)

    @r.post("/api/project/sample/structures")
    def sample_structures(body: dict = Body(...)):
        from . import seqfind
        prj = project_of()
        out = bad(lambda: seqfind.search_component(prj, str(body.get("component") or ""), email=str(body.get("email") or ""),
                                                   pdb=bool(body.get("pdb")), base=body.get("sample") or None,
                                                   apply=bool(body.get("apply")), log=lambda *a: None))
        out["choices"] = sm.choices(out["sample"])
        if body.get("apply"):
            out["rev"] = sm.rev(prj)
        return _clean(out)

    return r

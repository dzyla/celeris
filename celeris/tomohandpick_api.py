# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the TomoHandPick job (tomohandpick.py), for its picking page:

    GET  /api/project/tomo/handpick/state?job=      models (no samples), the series with their model counts, seen,
                                                    own threshold and missing decisions, the threshold, the settings
                                                    and the status
    GET  /api/project/tomo/handpick/series?job=&ts= one series: its models with their samples ([x, y, z] Å, normals,
                                                    angles), the candidates and the edits
    POST /api/project/tomo/handpick/model           {job, model}: a model put (no id) or replaced (its id); returns it
                                                    with its samples, or 400 with the reason
    POST /api/project/tomo/handpick/model/delete    {job, id}
    POST /api/project/tomo/handpick/edit            {job, ts, edit {off, on, reset, add, seen}}: the series' candidate
                                                    decisions by uid (decimal strings); returns its candidates
    POST /api/project/tomo/handpick/threshold       {job, threshold, ts?, clear?}: the candidates' score threshold of a
                                                    series or of every tomogram (clear: the series' own removed)
    POST /api/project/tomo/handpick/confirm         {job}: the picks table written, the job finished
    POST /api/project/tomo/handpick/reopen          {job}: back to waiting (no job has used it yet)

A job that is not waiting refuses every change (400, "... is finished: open it again"). Torch-free, like the other
*_api modules.
"""
from __future__ import annotations


def router(project_of, kick=lambda: None, scope=None):
    """The endpoints, with project_of() giving the open project (webapp's _prj), kick() waking the queue and scope the
    open project's identity for the tasks (webapp's _OpenScope, webtasks.endpoint)."""
    from fastapi import APIRouter, Body, HTTPException

    from . import tomohandpick as th
    from . import webtasks
    from .figjson import _clean

    r = APIRouter(prefix="/api/project/tomo/handpick")

    def job_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "TomoHandPick":
            raise HTTPException(400, f"{j.name} is not a Pick by hand in tomograms job")
        return prj, j

    def call(fn):
        try:
            return _clean(fn())
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e))

    def editable(j):
        call(lambda: th.editable(j))

    @r.get("/state")
    def state(job: str):
        prj, j = job_of(job)
        out = call(lambda: th.state(prj, j))
        infos = call(lambda: th.tomo_info(prj, j.params["tomograms"]))
        counts = {}
        for m in out["models"]:
            counts[m["ts"]] = counts.get(m["ts"], 0) + 1
        sst = out.get("series") or {}
        out["series"] = [dict(name=n, index=i["index"], models=counts.get(n, 0),
                              samples=sum(m.get("n_samples", 0) for m in out["models"] if m["ts"] == n),
                              shape=i["shape"], apix=i["apix"], origin_a=i["origin_a"],
                              seen=bool((sst.get(n) or {}).get("seen")), th=(sst.get(n) or {}).get("th"),
                              missing=int((sst.get(n) or {}).get("missing") or 0))
                         for n, i in infos.items()]
        out["settings"] = {k: v for k, v in j.params.items() if k in th.TomoHandPickSettings.__dataclass_fields__}
        return _clean(out)

    @r.get("/series")
    @webtasks.endpoint(what="reading the candidates", pool="review", scope=scope)
    def series(job: str, ts: str):
        prj, j = job_of(job)
        infos = call(lambda: th.tomo_info(prj, j.params["tomograms"]))
        if ts not in infos:
            raise HTTPException(404, f"no series {ts} in {j.name}")
        st = call(lambda: th.state(prj, j, ts=ts))          # (each of this series' models sampled once, with its samples)
        models = [dict(m, samples=m.get("samples")) for m in st["models"] if m["ts"] == ts]
        cand = call(lambda: th.candidates(prj, j, ts))
        return _clean(dict(ts=ts, info=infos[ts], models=models, candidates=cand if cand["source"] else None,
                           edits=cand["edits"], threshold=st.get("threshold")))

    @r.post("/model")
    def model(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: th.put_model(prj, j, body.get("model") or {}))

    @r.post("/model/delete")
    def model_delete(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: th.delete_model(prj, j, body.get("id")))

    @r.post("/edit")
    def edit(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        editable(j)
        return call(lambda: th.set_edit(prj, j, body.get("ts"), body.get("edit") or {}))

    @r.post("/threshold")
    def threshold(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        editable(j)
        t = body.get("threshold")
        return call(lambda: th.set_threshold(prj, j, None if t in (None, "") else float(t), body.get("ts") or None,
                                             clear=bool(body.get("clear"))))

    @r.post("/confirm")
    def confirm(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        out = call(lambda: th.confirm(prj, j))
        kick()                                       # jobs queued on it (TomoExtract) can run now
        return out

    @r.post("/reopen")
    def reopen(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: dict(job=th.reopen(prj, j).name, status="waiting"))

    return r

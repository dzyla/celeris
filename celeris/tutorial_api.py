# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the tutorials (tutorial.py) and of the Learn panel (learn.py), for web/learn.js:

    GET  /api/tutorials                     the datasets, sizes, sources; what is known before anything is fetched
    POST /api/tutorials/check               {name, root, data_dir}: disk needed against free, whether the folder can be used
    POST /api/tutorials/start               {name, root, data_dir}: the user's click: makes the project, opens it, starts the download
    GET  /api/project/learn                 this project's state (on, step, tried, mode ...), the route's mode and its
                                            lessons (a tutorial's: its dataset's kind), the download
    POST /api/project/learn                 {on?, step?, tried?, folded?, mode?}: saved in the project's learn.json;
                                            mode "spa" / "sta" / "helical" / "" (not chosen) picks the route of an ordinary project
    POST /api/project/learn/stop, /resume   the tutorial's download

/api/tutorials is outside which_project's /api/project* rule on purpose: it is used with no project open or before switching to the new one.
"""
from __future__ import annotations

import os


def router(open_project):
    from fastapi import APIRouter, Body, HTTPException

    from . import tutorial as tut

    r = APIRouter(prefix="/api/tutorials")

    @r.get("")
    def datasets():
        return dict(datasets=tut.info(), default_parent=os.path.expanduser("~/celeris_tutorials"))

    @r.post("/check")
    def check(body: dict = Body(...)):
        name, root = str(body.get("name") or ""), os.path.expanduser(str(body.get("root") or "").strip())
        if not root:
            raise HTTPException(400, "choose a folder for the project")
        try:
            d = tut.space(name, os.path.abspath(root), os.path.expanduser(str(body.get("data_dir") or "")))
        except ValueError as e:
            raise HTTPException(400, str(e))
        st = tut.read_state(root)
        d["resume"] = bool(st and st.get("dataset") == name)
        d["busy"] = ""
        if os.path.exists(root) and not tut.is_empty(root) and not d["resume"]:
            d["busy"] = f"{root} is not empty: choose a new or empty folder"
        return d

    @r.post("/start")
    def start(body: dict = Body(...)):
        name, root = str(body.get("name") or ""), os.path.abspath(os.path.expanduser(str(body.get("root") or "").strip()))
        try:
            open_project(root, lambda: tut.create(name, root, str(body.get("data_dir") or "")))
            d = tut.start_download(root)
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))
        return dict(root=root, download=d)

    return r


def learn_router(project_of):
    from fastapi import APIRouter, Body, HTTPException

    from . import learn, tutorial as tut

    r = APIRouter(prefix="/api/project/learn")

    @r.get("")
    def state():
        prj = project_of()
        st = tut.read_state(prj.root)
        d = learn.load(prj.root)
        mode = learn.mode_of(st["dataset"], "") if st else (d.get("mode") if d.get("mode") in learn.MODES else "")
        out = dict(state=d, download=tut.status(prj.root) if st else None, tutorial=None, steps=[], fallback=learn.FALLBACK,
                   mode=mode, modes=list(learn.MODES))
        if st:
            out["tutorial"] = dict(chain=st.get("chain") or {}, data_dir=st.get("data_dir"), **tut.info(st["dataset"]))
        if d.get("on") or st:
            out["steps"] = learn.steps_for(st["dataset"] if st else "", mode)
        return out

    @r.post("")
    def save(body: dict = Body(...)):
        prj = project_of()
        keep = {k: body[k] for k in ("on", "step", "tried", "folded", "mode") if k in body}
        if "mode" in keep and keep["mode"] not in ("", *learn.MODES):
            raise HTTPException(400, f"mode: one of {', '.join(learn.MODES)}")
        return learn.save(prj.root, keep)

    @r.post("/stop")
    def stop():
        result = tut.stop_download(project_of().root)
        if result.get("stop_error"):
            raise HTTPException(409, result["stop_error"])
        return result

    @r.post("/resume")
    def resume():
        try:
            return tut.start_download(project_of().root)
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))

    return r

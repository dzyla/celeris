# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Pick form's templates (web/templatepick.js): which jobs can give them, and the templates themselves.

`template_jobs`: every job Pick's `templates` reads (pipeline._pick_templates) - class averages of a Class2D, a
ClassAverages or a 2D Select (its own classes: selected_classes.mrcs), the projections of a Generate projections job
(holds "templates": volproj.template_images), or the map of any job holding one (jobinputs.holds) - with what the
card shows (classes, resolution, a picture's URL kind).
`preview`: the templates as Pick makes them - a 2D job's classes (a Class2D / ClassAverages: all, a Select: its own;
1-based class numbers of the classification, the numbers `template_classes` takes) with their particles, or a map's
projections (picking.templates_from_map on the CPU at diameter / 20, as the job bins them; with classes: the class
`template_classes` names, else 1), or a Generate projections job's projections (numbered 1..n, as `template_classes`
takes them; at most MAX_PROJ_ITEMS thumbnails). Nothing is written; the dashboard keeps answers in memory.
"""
from __future__ import annotations

import numpy as np

from .gallery import _thumb
from .maputil import read_mrc
from .project import Project, class_table, has_classes

TWO_D = ("Class2D", "ClassAverages")
MAX_PROJECTIONS = 60            # projections drawn in the preview (the job may use more)
MAX_PROJ_ITEMS = 600            # thumbnails of a Generate projections job sent to the form (its page shows them all)


def _pops(project: Project, j, n: int) -> np.ndarray:
    """Particles per class (0-based index) of a Class2D or a ClassAverages job."""
    if j.type == "Class2D":
        try:
            cls = np.asarray(project.table(j, "particles").read(["cls"])["cls"]).astype(int)
            return np.bincount(cls[cls >= 0], minlength=n)[:n]
        except Exception:                                # noqa: BLE001 - no table yet: counts unknown
            return np.zeros(n, int)
    tab = {int(r["cls"]): r for r in project.summary_of(j).get("table", []) if isinstance(r, dict) and "cls" in r}
    return np.array([int(tab.get(k + 1, {}).get("particles", 0) or 0) for k in range(n)])


def _two_d(project: Project, j) -> tuple | None:
    """(the classification job, the class numbers this job offers or None for all, 'selected' / 'rejected' / '') of a
    job whose class averages Pick reads; None when it has none."""
    if j.type in TWO_D:
        return j, None, ""
    if j.type == "Select" and j.params.get("source") not in (None, ""):
        try:
            src = project.job(j.params["source"])
        except KeyError:
            return None
        if src.type != "Class2D" or j.params.get("mapscore"):
            return None
        return src, sorted(int(k) for k in j.params.get("classes") or []), \
            "rejected" if j.params.get("rejected_of") else "selected"
    return None


def template_jobs(project: Project) -> list[dict]:
    """The jobs Pick can take templates from, newest first."""
    from .jobinputs_core import one_registry
    with one_registry():                          # (holds() of every job built the registry again each time)
        return _template_jobs(project)


def _template_jobs(project: Project) -> list[dict]:
    from .jobinputs import holds
    out = []
    df = project.jobs()
    for jid in df["id"][::-1]:
        try:
            j = project.job(int(jid))
        except KeyError:
            continue
        if j.status in ("failed", "cancelled") and not j.find("classes.mrcs") and not j.find("map.mrc"):
            continue
        row = dict(id=j.id, name=j.name, type=j.type, label=j.label or "", status=j.status)
        two = _two_d(project, j)
        if two is not None:
            src, ks, sel = two
            if j.status == "finished" and not j.find("selected_classes.mrcs" if j.type == "Select" else "classes.mrcs"):
                continue
            ss = project.summary_of(src)
            n = len(ks) if ks is not None else (len(ss.get("table") or []) or ss.get("classes") or
                                                (src.params or {}).get("K") or None)
            out.append(dict(row, kind="2d", classes=n, selection=sel, source=src.name))
            continue
        hj = holds(project, j)
        if "templates" in hj:                            # Generate projections (volproj.py): its projections
            summ = project.summary_of(j) if j.status == "finished" else {}
            if j.status == "finished" and not j.find("projections.mrcs"):
                continue
            if (j.params or {}).get("ctf"):              # CTF-modulated: Pick refuses them (template_images)
                continue
            out.append(dict(row, kind="proj", projections=summ.get("projections"), sym=summ.get("sym") or
                            (j.params or {}).get("sym") or None, map=summ.get("map")))
            continue
        if "map" not in hj:
            continue
        summ = project.summary_of(j) if j.status == "finished" else {}
        ks = [int(r["cls"]) for r in class_table(summ)] if has_classes(j) else []
        out.append(dict(row, kind="map", resolution_a=summ.get("resolution_a"), sym=summ.get("sym") or
                        (j.params or {}).get("sym"), map_classes=ks))
    return out


def preview(project: Project, job: int, classes=(), n_projections: int = 40, diameter_a: float = 0) -> dict:
    """The templates of one job (see the module's docstring). classes: template_classes (a map job: the first is the
    class whose map is projected)."""
    j = project.job(int(job))
    two = _two_d(project, j)
    if two is not None:
        src, ks, sel = two
        path = j.find("selected_classes.mrcs") if j.type == "Select" else j.find("classes.mrcs")
        if not path:
            raise ValueError(f"{j.name} has no class averages yet")
        imgs, apix = read_mrc(path)
        imgs = imgs[None] if imgs.ndim == 2 else imgs
        if ks is None:
            nums = list(range(1, len(imgs) + 1))
            pops = _pops(project, src, len(imgs))
        else:
            nums = ks[:len(imgs)]
            allp = _pops(project, src, max(nums, default=0))
            pops = np.array([allp[k - 1] if k - 1 < len(allp) else 0 for k in nums])
        tot = max(int(pops.sum()), 1)
        order = np.argsort(-pops, kind="stable")
        items = [dict(cls=int(nums[i]), n=int(pops[i]), share=round(float(pops[i]) / tot, 4), img=_thumb(imgs[i], 96))
                 for i in order]
        return dict(job=j.name, kind="2d", apix=apix, box=int(imgs.shape[-1]), selection=sel, source=src.name,
                    items=items)
    from . import picking as pk
    from .jobinputs import holds, map_paths
    if "templates" in holds(project, j):                 # Generate projections: every projection a template
        from .volproj import template_images
        summ = project.summary_of(j)
        total = int(summ.get("projections") or 0)
        imgs, apix = template_images(j, tuple(range(1, min(total, MAX_PROJ_ITEMS) + 1)) if total else ())
        total = total or len(imgs)
        ang = None
        try:
            import json
            with open(j.find("projections.json"), encoding="utf-8") as f:
                ang = json.load(f).get("angles")
        except (OSError, TypeError, ValueError):
            pass
        items = [dict(cls=i + 1, n=0, share=0.0, img=_thumb(imgs[i], 80),
                      angles=ang[i] if ang and i < len(ang) else None) for i in range(min(len(imgs), MAX_PROJ_ITEMS))]
        return dict(job=j.name, kind="proj", apix=apix, box=int(imgs.shape[-1]), total=total,
                    sym=summ.get("sym"), items=items)
    cls = int(classes[0]) if classes else (1 if has_classes(j) else 0)
    mp = map_paths(j, cls, project)
    path = mp["masked"] or mp["map"]
    if path is None:
        raise ValueError(f"{j.name} has no map yet")
    vol, apix = read_mrc(path)
    n = max(1, min(int(n_projections or 40), MAX_PROJECTIONS))
    wa = float(diameter_a) / 20 if diameter_a and float(diameter_a) > 0 else None
    t, tapix = pk.templates_from_map(vol, apix, n, wa=wa, dev="cpu")
    ks = [int(r["cls"]) for r in class_table(project.summary_of(j))] if has_classes(j) else []
    return dict(job=j.name, kind="map", apix=float(tapix), box=int(t.shape[-1]), cls=mp.get("cls") or cls,
                map_classes=ks, n_projections=int(n_projections or 40), shown=n,
                items=[dict(img=_thumb(x, 96)) for x in t])

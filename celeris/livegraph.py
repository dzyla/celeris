# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The Live session as a node graph. A node is a stage of livesession.py
(its job, state and numbers are the stage row of `livesession.status`, so the graph and the cards never disagree); an
edge is the data one stage hands the next. This module only describes the graph (nodes, edges, where each node sits)
and keeps the node positions in live.json (`graph.pos`); what runs is still decided by livesession.py alone."""
from __future__ import annotations

import math

from .project import Project

NODE_W, NODE_H = 210, 96
GAP_X, GAP_Y = 70, 70
POS_LIMIT = 20000.0

# stage -> (column, row) of the default layout: the movie / particle stream on row 0, the 2D / 3D branch below it
_SPA = {"import": (0, 0), "motion": (1, 0), "micgate": (2, 0), "pick": (3, 0), "extract": (4, 0),
        "gate": (0, 1), "class2d": (1, 1), "select": (2, 1), "abinitio": (3, 1), "refine": (4, 1)}
_TEMPLATE = {"import": (0, 0), "motion": (1, 0), "micgate": (2, 0), "pick": (3, 0), "extract": (4, 0),
             "reconstruct": (3, 1), "refine": (4, 1)}
# what flows along each edge (the kind sets its colour and the label)
_EDGES = {
    "classical": (("import", "motion", "movies"), ("motion", "micgate", "micrographs"), ("micgate", "pick", "micrographs"),
                  ("pick", "extract", "picks"), ("extract", "gate", "particles"), ("gate", "class2d", "particles"),
                  ("class2d", "select", "classes"), ("select", "abinitio", "particles"), ("abinitio", "refine", "map")),
    "template": (("import", "motion", "movies"), ("motion", "micgate", "micrographs"), ("micgate", "pick", "micrographs"),
                 ("pick", "extract", "picks"), ("extract", "reconstruct", "particles"), ("reconstruct", "refine", "map")),
}


def layout(route: str) -> dict:
    """Default position (x, y) of every node of a route."""
    cells = _TEMPLATE if route == "template" else _SPA
    return {k: (c * (NODE_W + GAP_X), r * (NODE_H + GAP_Y)) for k, (c, r) in cells.items()}


def build(rows: list, route: str = "classical", pos: dict | None = None) -> dict:
    """{nodes, edges, size} of a session from the stage rows of `livesession.status` (a stage the route has no cell
    for is left out); `pos` {stage: [x, y]} are the user's positions, taking the place of the default ones."""
    route = "template" if route == "template" else "classical"
    base = layout(route)
    pos = pos or {}
    nodes = []
    for r in rows:
        k = r["stage"]
        if k not in base:
            continue
        x, y = pos.get(k) or base[k]
        nodes.append(dict(
            id=k, name=r.get("name") or k, x=x, y=y, w=NODE_W, h=NODE_H, state=r.get("state"), job=r.get("job"),
            job_type=r.get("job_type"), job_status=r.get("job_status"), done=r.get("done"), unit=r.get("unit"),
            why=r.get("why"), error=r.get("error"), stall=r.get("stall"), moved=k in pos))
    ids = {n["id"] for n in nodes}
    by = {n["id"]: n for n in nodes}
    edges = [dict(id=f"{a}>{b}", source=a, target=b, kind=kind,
                  flow=by[a]["done"] if isinstance(by[a]["done"], (int, float)) else None,
                  warn=bool(by[a]["error"] or by[a]["stall"] or by[b]["error"]))
             for a, b, kind in _EDGES[route] if a in ids and b in ids]
    return dict(nodes=nodes, edges=edges)


def clean_positions(pos) -> dict:
    """The positions a client sent, as {stage: [x, y]}: known stages only, finite numbers within the canvas."""
    from .livesession import ALL_STAGES
    out = {}
    if pos is not None and not isinstance(pos, dict):
        raise ValueError("positions are given as {stage: [x, y]}")
    for k, v in (pos or {}).items():
        if k not in ALL_STAGES:
            raise ValueError(f"no stage {k!r}")
        try:
            x, y = float(v[0]), float(v[1])
        except (TypeError, ValueError, IndexError, KeyError):
            raise ValueError(f"the position of {k} must be [x, y]") from None
        if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > POS_LIMIT or abs(y) > POS_LIMIT:
            raise ValueError(f"the position of {k} is outside the canvas")
        out[k] = [round(x, 1), round(y, 1)]
    return out


def set_positions(project: Project, pos, reset: bool = False) -> dict:
    """Keep node positions in live.json (`reset`: forget them all). Cosmetic: no tick acts on them, no job changes."""
    from . import livesession as L
    from .scheduler import HOLD
    new = {} if reset else clean_positions(pos)
    with HOLD, L._locked(project):
        d = L.load(project)
        g = dict(d.get("graph") or {})
        g["pos"] = new if reset else dict(g.get("pos") or {}, **new)
        d["graph"] = g
        L.save(project, d)
    return g["pos"]


def positions(d: dict) -> dict:
    return dict((d.get("graph") or {}).get("pos") or {})

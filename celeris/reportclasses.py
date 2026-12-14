# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Classes in the publication report (report.py, reportpdf.py, web/report.js): the 2D class averages and 3D classes of
the jobs on the route to the final results, as figures. Shown and put in the PDF / .zip only when asked (the Report
page's Classes switch; `classes=` "preview" or "high" on the downloads).

`class_jobs(project, jobs)` lists them from catalog rows and summaries (nothing read from the class files);
`classes_figure(project, job, quality)` draws one job's classes in the current plotstyle theme (the caller holds
plotstyle._lock and applied it, as report.flowchart_figure):

- 2D (Class2D): every class average with particles, largest first, from its classes.mrcs; the classes a 2D selection on
  the route kept are outlined and the others faded. preview: each class at <= 96 px; high: at its own box (<= 256 px).
- 3D (Class3D, HeteroRefine, an InitialModel with several classes): each class's map surface (gallery.map_snapshot:
  the front and tilted 60 degrees, the 3D viewer's default level, the particle frame) with its particles, share and
  resolution. preview: 150 px snapshots; high: 320 px.

`png(project, job, quality, theme)` is one figure as PNG bytes (the page's pictures); `write(project, jobs, out_dir,
quality, theme)` saves them all as report/classes/classes_NNN.png (the .zip).
"""
from __future__ import annotations

import io
import math
import os

import numpy as np

from .project import Job, Project, class_table

TYPES_2D = ("Class2D",)
TYPES_3D = ("Class3D", "HeteroRefine", "InitialModel")
QUALITY = ("preview", "high")


def _pops_2d(project: Project, j: Job, n: int) -> np.ndarray:
    """Particles per class (0-based index) of a Class2D job: its summary's table, else its particle table."""
    pops = np.zeros(n, int)
    t = (project.summary_of(j) or {}).get("table")
    if isinstance(t, list) and t:
        for r in t:
            try:
                k = int(r.get("cls")) - 1
            except (TypeError, ValueError):
                continue
            if 0 <= k < n:
                pops[k] = int(r.get("particles") or 0)
        return pops
    cls = np.asarray(project.table(j, "particles").read(["cls"])["cls"]).astype(int)
    return np.bincount(cls[(cls >= 0) & (cls < n)], minlength=n)


def class_jobs(project: Project, jobs: list[Job]) -> list[dict]:
    """The route's jobs with classes to show: {id, name, n, type, kind ("2d" / "3d"), classes (count), kept (2D: the
    class numbers a selection on the route kept, or None), by (that selection's n)}."""
    ids = {j.id for j in jobs}
    kept = {}                                     # Class2D id -> (its route selection's classes, the selection)
    for j in jobs:
        if j.type == "Select" and not (j.params or {}).get("rejected_of"):
            src = (j.params or {}).get("source")
            if src in ids and isinstance((j.params or {}).get("classes"), list):
                kept[src] = ([int(k) for k in j.params["classes"]], f"{j.id:03d}")
    out = []
    for j in jobs:
        if j.status != "finished":
            continue
        s = project.summary_of(j) or {}
        if j.type in TYPES_2D:
            n = s.get("classes")
            k, by = kept.get(j.id, (None, ""))
            out.append(dict(id=j.id, name=j.name, n=f"{j.id:03d}", type=j.type, kind="2d",
                            classes=int(n) if isinstance(n, (int, float)) else None, kept=k, by=by))
        elif j.type in TYPES_3D:
            t = class_table(s)
            if len(t) > 1:
                out.append(dict(id=j.id, name=j.name, n=f"{j.id:03d}", type=j.type, kind="3d", classes=len(t),
                                kept=None, by=""))
    return out


def _norm(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    inner = a[(yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2]
    lo, hi = np.percentile(inner if inner.size else a, [1, 99.5])
    return np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1)


def _resize(a: np.ndarray, px: int) -> np.ndarray:
    if max(a.shape) <= px:
        return a
    from PIL import Image
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((px, px), Image.BILINEAR))


def _figure_2d(project: Project, j: Job, info: dict, quality: str):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from . import plotstyle as ps
    from .maputil import read_mrc
    path = j.find("classes.mrcs")
    if not path:
        raise ValueError(f"{j.name} has no class averages (classes.mrcs)")
    imgs, apix = read_mrc(path)
    imgs = imgs[None] if imgs.ndim == 2 else imgs
    pops = _pops_2d(project, j, len(imgs))
    order = [int(k) for k in np.argsort(-pops, kind="stable") if pops[k] > 0]
    if not order:
        raise ValueError(f"{j.name} has no classes with particles")
    kept = set(info.get("kept") or [])
    px = 96 if quality == "preview" else 256
    n = len(order)
    cols = min(n, 10 if n > 40 else 8)
    rows = math.ceil(n / cols)
    T = ps.T
    w, head_h, lab_h, gap = 7.2, 0.32, 0.15, 0.04          # inches: heading band, a class's label, between cells
    cell = (w - gap * (cols - 1)) / cols
    H = head_h + rows * (lab_h + cell + gap)
    fig = plt.figure(figsize=(w, H), facecolor=T.surface)
    total = max(int(pops.sum()), 1)
    # a selection on the route: the minority side is marked (most kept: the left-out ones faded and labelled "out";
    # few kept: the kept ones outlined, the rest faded)
    sel = [k for k in order if (k + 1) in kept] if kept else []
    outline = bool(kept) and len(sel) <= n / 2
    for i, k in enumerate(order):
        r, c = divmod(i, cols)
        x0 = c * (cell + gap) / w
        y0 = 1 - (head_h + r * (lab_h + cell + gap) + lab_h + cell) / H
        ax = fig.add_axes([x0, y0, cell / w, cell / H])
        a = _resize(_norm(np.asarray(imgs[k], np.float32)), px)
        out = bool(kept) and (k + 1) not in kept
        ax.imshow(a, cmap="gray", vmin=0, vmax=1, interpolation="lanczos" if quality == "high" else "bilinear",
                  alpha=0.35 if out else 1.0)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if outline and not out:
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, lw=1.4, ec=T.accent, clip_on=False))
        fig.text(x0, y0 + (cell + 0.03) / H, f"{k + 1} · {pops[k]:,}" + ("  out" if out and not outline else ""),
                 fontsize=6.2, color=T.ink3 if out else T.ink2, va="bottom")
    head = f"{j.id:03d} 2D classes: {n} with particles, {total:,} particles, largest first"
    if kept:
        head += (f"; outlined: the {len(sel)} kept by {info.get('by')}" if outline
                 else f"; faded: the {n - len(sel)} left out by {info.get('by')}")
    fig.text(0, 1 - 0.08 / H, head, fontsize=7.5, color=T.ink, va="top")
    return fig


def _figure_3d(project: Project, j: Job, quality: str):
    import matplotlib.pyplot as plt
    from PIL import Image
    from . import plotstyle as ps
    from .gallery import map_snapshot
    from .jobinputs import map_file
    from .viewframe import frame_of
    t = sorted(class_table(project.summary_of(j) or {}), key=lambda r: -(r.get("particles") or 0))
    px = 150 if quality == "preview" else 320
    theme = ps.T.name
    shots = []
    for r in t:
        try:
            k = int(r.get("cls"))
        except (TypeError, ValueError):
            continue
        f = map_file(j, k)
        if not f or not os.path.exists(f):
            continue
        fr = frame_of(project, f)
        png, _ = map_snapshot(f, px=px, theme=theme, frame_a=None if fr is None else fr["side_a"])
        res = r.get("resolution_solvent_mask_a") or r.get("resolution_a")
        share = r.get("share")
        cap = f"class {k} · {int(r.get('particles') or 0):,}" + (f" ({100 * share:.0f} %)" if isinstance(share, (int, float)) else "") \
            + (f" · {float(res):.2f} Å" if isinstance(res, (int, float)) else "")
        shots.append((np.asarray(Image.open(io.BytesIO(png)).convert("RGB")), cap))
    if not shots:
        raise ValueError(f"{j.name} has no class maps")
    cols = min(len(shots), 3)
    rows = math.ceil(len(shots) / cols)
    h0, w0 = shots[0][0].shape[:2]
    T = ps.T
    w = 7.2
    ch = w / cols * h0 / w0
    fig = plt.figure(figsize=(w, rows * (ch + 0.22) + 0.3), facecolor=T.surface)
    H = fig.get_figheight()
    for i, (im, cap) in enumerate(shots):
        r, c = divmod(i, cols)
        top = 1 - (0.3 + r * (ch + 0.22)) / H
        ax = fig.add_axes([c / cols + 0.005, top - ch / H, 1 / cols - 0.01, ch / H])
        ax.imshow(im, interpolation="lanczos")
        ax.set_axis_off()
        fig.text(c / cols + 0.5 / cols, top - ch / H - 0.04 / H, cap, fontsize=7, color=T.ink2, ha="center", va="top")
    fig.text(0.005, 1 - 0.12 / H, f"{j.id:03d} 3D classes: {len(shots)}, largest first (front and tilted 60°)",
             fontsize=7.5, color=T.ink, va="top")
    return fig


def classes_figure(project: Project, job, quality: str = "preview"):
    """One job's classes as a figure in the current theme (see the module's docstring)."""
    j = project.job(job)
    quality = quality if quality in QUALITY else "preview"
    info = next((x for x in class_jobs(project, [j] + _selects_of(project, j)) if x["id"] == j.id), None)
    if info is None:
        raise ValueError(f"{j.name} has no classes to show")
    return _figure_2d(project, j, info, quality) if info["kind"] == "2d" else _figure_3d(project, j, quality)


def figure(project: Project, job, quality: str = "preview", route: list[Job] | None = None):
    """classes_figure, the kept classes from the selection on route (the report's jobs) when it is given."""
    j = project.job(job)
    if route is None:
        return classes_figure(project, j, quality)
    info = next((x for x in class_jobs(project, route) if x["id"] == j.id), None)
    if info is None:
        raise ValueError(f"{j.name} has no classes to show on this route")
    return _figure_2d(project, j, info, quality) if info["kind"] == "2d" else _figure_3d(project, j, quality)


def _selects_of(project: Project, j: Job) -> list[Job]:
    """The 2D selections made from a Class2D job (for its kept classes when it is drawn alone)."""
    if j.type not in TYPES_2D:
        return []
    df = project.jobs("Select")
    sel = [project.job(int(i)) for i in (df["id"] if len(df) else [])]
    return [x for x in sel if (x.params or {}).get("source") == j.id and x.status == "finished"
            and not (x.params or {}).get("rejected_of")][-1:]


def _draw(project: Project, job, quality: str, theme: str, route: list[Job] | None = None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import plotstyle as ps
    with ps._lock:
        try:
            ps.apply(theme if theme in ("light", "dark") else "light")
            fig = figure(project, job, quality, route)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=300 if quality == "high" else 150, facecolor=ps.T.surface)
            plt.close(fig)
            return buf.getvalue()
        finally:
            ps.apply(ps.DEFAULT)


def png(project: Project, job, quality: str = "preview", theme: str = "light", route: list[Job] | None = None) -> bytes:
    """One job's classes figure as PNG bytes. route: the report's jobs (the kept classes come from its selection)."""
    return _draw(project, job, quality if quality in QUALITY else "preview", theme, route)


def write(project: Project, jobs: list[Job], out_dir: str, quality: str = "preview", theme: str = "light") -> list[str]:
    """Every class figure of the route as out_dir/classes_NNN.png (a job whose files are gone is left out)."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for c in class_jobs(project, jobs):
        try:
            data = png(project, c["id"], quality, theme, route=jobs)
        except (ValueError, OSError, KeyError):
            continue
        p = os.path.join(out_dir, f"classes_{c['n']}.png")
        with open(p, "wb") as fh:
            fh.write(data)
        paths.append(p)
    return paths

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The region map of a picking job's micrographs, for the pages: an overlay picture, P(ice) per candidate, and that column for
a job that ran without it. A map is computed once per micrograph (CPU, a process-wide lock) and kept in the job's own
data/NNN/Regions/<stem>.npz, where a Pick job with its region filter keeps it too. See regions.py for what the classes are.
"""
from __future__ import annotations

import io
import os
import threading

import numpy as np

from . import pathmap
from . import regions as rg
from .project import Job, Project

_LOCK = threading.Lock()
# class -> RGBA of the overlay: ice stays clear, everything else tinted
COLOURS = {"ice": (0, 0, 0, 0), "film": (70, 130, 240, 110), "thick": (150, 90, 220, 120), "edge": (240, 170, 40, 130),
           "contamination": (235, 70, 70, 150)}


def _mic_job(project: Project, job: Job) -> Job:
    return job if job.type == "MotionCtf" else project.job(job.params["micrographs"])


def compact_of(project: Project, job, stem: str) -> dict:
    """The stored map of one micrograph ({cls, p_ice, apix, shape_a, area, classes}): the job's own (a Pick job's),
    else its MotionCtf job's (junk_mask: made with the same contrast), else computed and kept in the job."""
    from .pipeline import _load_mic
    job = project.job(job)
    mv = project.movie_by_stem(stem)
    p = os.path.join(job.data_path, "Regions", mv["subdir"] or "", mv["stem"] + ".npz")   # (per_movie's path: no folder
    if not os.path.exists(p):                    # made yet; a view-only server makes it in its own, access.cache_path)
        from .access import cache_path
        p = cache_path(p)
    if not os.path.exists(p) and job.type != "MotionCtf":
        mc = _mic_job(project, job)
        q = os.path.join(mc.data_path, "Regions", mv["subdir"] or "", mv["stem"] + ".npz")
        if os.path.exists(q):
            with np.load(q, allow_pickle=False) as z:
                c = {k: z[k] for k in z.files}
            if bool(c.get("dark", True)) == bool(job.params.get("dark", True)):
                return c
    if not os.path.exists(p):
        with _LOCK:
            if not os.path.exists(p):
                import torch
                mic, apix, _ = _load_mic(project, _mic_job(project, job), int(mv["id"]))
                rm = rg.region_map(mic.to(torch.device("cpu")), apix, dark=bool(job.params.get("dark", True)))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                tmp = f"{p}.{os.getpid()}.tmp.npz"
                np.savez_compressed(tmp, **rm.compact())
                pathmap.replace(tmp, p)
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def overlay_png(project: Project, job, stem: str) -> bytes:
    """The classes as an RGBA picture to draw over the micrograph; area shares in compact_of."""
    from PIL import Image
    c = compact_of(project, job, stem)
    names = [str(x) for x in c["classes"]]
    rgba = np.zeros(c["cls"].shape + (4,), np.uint8)
    for i, n in enumerate(names):
        rgba[c["cls"] == i] = COLOURS.get(n, (0, 0, 0, 0))
    out = io.BytesIO()
    Image.fromarray(rgba).save(out, "PNG")
    return out.getvalue()


def ice_values(compact: dict, xy_a: np.ndarray, margin_a: float) -> np.ndarray:
    """P(ice) from a stored map at positions (A), its maximum within margin_a: as RegionMap.ice_margin (the pick column)."""
    from scipy.ndimage import maximum_filter
    xy = np.asarray(xy_a, np.float64).reshape(-1, 2)
    if not len(xy):
        return np.zeros(0, np.float32)
    ay, ax = [float(v) for v in compact["apix"]]
    r = int(round(margin_a / min(ay, ax)))
    p = compact["p_ice"].astype(np.float32) / 255
    if r > 0:
        p = maximum_filter(p, size=2 * r + 1, mode="nearest")
    h, w = p.shape
    return p[np.clip((xy[:, 1] / ay).astype(int), 0, h - 1), np.clip((xy[:, 0] / ax).astype(int), 0, w - 1)]


def column_for(project: Project, job, movie_ids: np.ndarray, xy_a: np.ndarray, diameter_a: float) -> np.ndarray:
    """P(ice) of a table's rows (rows of one micrograph together): the "region" column of a job that ran without it."""
    job = project.job(job)
    out = np.zeros(len(xy_a), np.float32)
    mv = np.asarray(movie_ids)
    stems = project.movies().set_index("id")["stem"].to_dict()
    for m in np.unique(mv):
        i = np.nonzero(mv == m)[0]
        out[i] = ice_values(compact_of(project, job, stems[int(m)]), xy_a[i], 0.5 * diameter_a)
    return out

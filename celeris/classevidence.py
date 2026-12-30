# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Facts about each 2D class that the class gallery shows as plain columns (no score, no rule, no verdict): Class2D's
signal over phase-randomised copies (signal_nats), the share of the class's particles with another pick within
autoselect.NEAR_PICK x the class mask diameter, another particle of the same job, and how much of the class average's outer ring is one straight line
(the edge fit R^2). Written once when a Class2D finishes, as class_evidence.json in the job folder; a job without the
file shows no such columns (the gallery never computes them on a poll).

Measured, not proposed: on the EMPIAR panel's seven particle entries the signal and the neighbour share were the best
label-free predictors of a class's match rate with the deposited particles (AUC of the class ranking .91 and .81).
The user reads them and chooses.

    compute(project, job, summary)   {"classes": [{cls, signal_nats, near_pick_share, edge_r2}], ...}
    keep(job, rec) / read(job)       class_evidence.json
"""
from __future__ import annotations

import json
import os

import numpy as np
from . import pathmap

RESULT = "class_evidence.json"
VERSION = 1


def compute(project, job, summary: dict) -> dict:
    """The facts of a finished Class2D's classes from its own results (class table of `summary`, class averages,
    particle positions); a fact that cannot be measured is left out of that class."""
    from . import autoselect
    from .maputil import read_mrc
    tab = {int(r["cls"]): r for r in summary.get("table", []) if isinstance(r, dict) and "cls" in r}
    K = int(summary.get("classes") or len(tab))
    near = r2 = flat = None
    d = float(summary.get("mask_a") or 0)
    # centred filament segments are a band across the ring, and overlap by design: neither fact says anything there
    segments = bool(summary.get("helical_2d") or summary.get("tilt_images") or getattr(job, "type", "") == "TomoClass2D")
    if not segments:                          # segments classified with helical off: no helical_2d, segments all the same
        try:
            from .filament import FILAMENT_JOBS, is_filament_job
            segments = is_filament_job(project.ancestor(job, FILAMENT_JOBS))
        except Exception:                     # noqa: BLE001 - no picking job to ask
            pass
    try:
        imgs, apix = read_mrc(job.find("classes.mrcs"))
        imgs = imgs[None] if imgs.ndim == 2 else imgs
        flat = imgs.reshape(len(imgs), -1).std(1) <= 1e-12
        if d <= 0:
            d = 0.8 * imgs.shape[-1] * apix
        if not segments:
            r2 = autoselect.edge_step(imgs, apix, d)[0]
    except Exception as e:                    # noqa: BLE001 - a fact that fails leaves the others
        print(f"[class evidence] edge fit skipped ({e!r})", flush=True)
    if not segments:
        try:
            near = autoselect.neighbour_overlap(project, job, d, K)
        except Exception as e:                # noqa: BLE001
            print(f"[class evidence] neighbour share skipped ({e!r})", flush=True)
    rows = []
    for k in range(K):
        row = dict(cls=k + 1)
        n = (tab.get(k + 1) or {}).get("particles")
        sig = (tab.get(k + 1) or {}).get("signal_nats")
        if sig is not None and np.isfinite(sig):
            row["signal_nats"] = round(float(sig), 1)
        if near is not None and (n is None or n > 0) and np.isfinite(near[k]):   # (an empty class has no share)
            row["near_pick_share"] = round(float(near[k]), 3)
        if r2 is not None and k < len(r2) and np.isfinite(r2[k]) and not (flat is not None and flat[k]):
            row["edge_r2"] = round(float(r2[k]), 2)
        rows.append(row)
    return dict(version=VERSION, near_pick_x_class_mask=autoselect.NEAR_PICK, classes=rows)


def keep(job, rec: dict):
    """class_evidence.json into the job folder (temp + replace); a folder that cannot be written: not kept."""
    try:
        out = job.out(RESULT)
        with open(out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f, allow_nan=False)
        pathmap.replace(out + ".tmp", out)
    except (OSError, ValueError):
        try:
            os.remove(out + ".tmp")
        except (OSError, UnboundLocalError):
            pass


def read(job) -> dict:
    """{cls: row} of the kept file; empty for a job that has none (older jobs) or a file that cannot be read."""
    p = job.find(RESULT)
    if not p:
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        return {int(r["cls"]): r for r in rec.get("classes", [])}
    except (OSError, ValueError, KeyError, TypeError):
        return {}

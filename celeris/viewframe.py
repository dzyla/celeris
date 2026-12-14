# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""How much of a map's box the dashboard shows (the 3D viewer, the job page's projections / sections and still picture,
the live maps of a running refinement, class galleries, comparisons).

The rule ("particle", the default): a map of a job that knows its particles is shown in a cube fixed in Å from the
particle size the job used - its mask diameter (the setting diameter_a, else 1.25 x the extraction's particle size,
as export.job_source gives the 3D jobs through jobs.session_3d), or the extent of a solvent mask the user gave
(a MaskCreate job / .mrc), whichever is larger, times FRAME_MARGIN. The cube is the same for every iteration, every
class and every run of the same particles: independent of max_res_a (which changes only the pixels per box) and of
the map's noise. Helical / filament maps are shown whole (the density runs through the box along z).

Cut to the reach of its own density at its noise level (gallery._coarse_look), every map
would be framed differently in iterations and runs at another max_res_a (sometimes the whole box with a small particle,
sometimes the particle filling the view; it looks like a cut box). That rule is "tight" (the viewer's Frame
menu: more pixels on the particle) and the one for maps without a known size (ImportMap, VolumeTools, ModelMap, EMDB
fetches, tomography): it never shrinks below the clean level's reach (gallery._coarse_look's virus-shell guard).

frame_of(project, path) -> {"side_a": the cube's side (Å; inf = the whole box), "diameter_a", "source": a phrase} or
None (no known size). Cached per job folder for CACHE_S seconds (a lineage walk reads the catalog)."""
from __future__ import annotations

import math
import os
import re
import threading
import time

FRAME_MARGIN = 1.1          # the cube's side / the particle's mask diameter (the mask is already 1.25 x the particle)
CACHE_S = 30.0
FRAMES = ("particle", "tight", "box")

# jobs whose maps are reconstructions of the particles centred in their box (a VolumeTools / ImportMap / ModelMap /
# FitModel map may be shifted, re-boxed or of something else: the automatic rule)
PARTICLE_MAP_JOBS = ("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel", "Reconstruct", "MultiBody",
                     "ModeMaps", "Modes3D", "Manifold3D", "Sharpen", "DensityModify", "Sieve", "StatePathway",
                     "SubParticles", "ParticleCurve", "RefineChain")
# jobs with a diameter_a setting that is the 3D mask the particles were aligned in (0: 1.25 x the particle size)
_MASK_SETTING = ("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "InitialModel", "Reconstruct", "MultiBody",
                 "Modes3D", "Manifold3D", "Sieve", "SubParticles", "ParticleCurve")
_FILAMENT_JOBS = ("FilamentNet", "FilamentPick", "AmyloidInitialModel", "HelicalSearch", "HelicalSymmetry")

_cache: dict = {}
_lock = threading.Lock()


def job_of_path(project, path: str):
    """The job whose folder holds this file (jobs/NNN_...), or None."""
    try:
        rel = project.rel(path).replace(os.sep, "/")
    except Exception:                                # noqa: BLE001 - a path outside the project
        return None
    m = re.match(r"jobs/(\d+)_", rel)
    if not m:
        return None
    try:
        return project.job(int(m.group(1)))
    except (KeyError, ValueError):
        return None


def _pos(v) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) and x > 0 else 0.0


def mask_diameter_a(path: str) -> float:
    """Twice the farthest distance (Å) from the box centre of a mask's voxels above 0.05 (its soft edge included)."""
    import numpy as np
    from .maputil import read_mrc
    m, apix = read_mrc(path)
    on = np.argwhere(np.nan_to_num(m) > 0.05)
    if not len(on):
        return 0.0
    c = np.array(m.shape) // 2
    return float(2 * np.sqrt(((on - c) ** 2).sum(1)).max() * apix)


def _user_mask(project, job) -> str | None:
    """The solvent mask file a 3D job was given (a MaskCreate job or an .mrc), not auto / static / none."""
    m = str(job.params.get("mask") or "").strip()
    if not m or m.lower() in ("auto", "dynamic", "static", "none", "sphere", "off"):
        return None
    try:
        if m.endswith(".mrc"):
            p = project.abs(m)
        else:
            mj = project.job(m)
            p = mj.find("mask.mrc") or mj.find("sharpen_mask.mrc")
        return p if p and os.path.isfile(p) else None
    except Exception:                                # noqa: BLE001 - a mask that cannot be found: no mask extent
        return None


def _particle_size(project, job) -> tuple[float, str]:
    """(1.25 x the extraction's particle size, capped at 0.95 x its box, as export.job_source; its job) for a 3D job."""
    from .project import PARTICLE_JOBS
    names = []
    try:
        names.append(project.aligned_particles(job).name)
    except Exception:                                # noqa: BLE001 - no particles behind it: the lineage
        pass
    names += project.lineage(job)
    for n in names:
        j = project.job(n)
        p = _pos(j.params.get("particle_a"))
        if not p and j.type in PARTICLE_JOBS + ("ImportParticles",):
            try:
                pk = j.params.get("picks")
                p = 1.3 * _pos(project.job(pk).params.get("diameter_a")) if pk not in (None, "", 0) else 0.0
            except (KeyError, ValueError):
                p = 0.0
        if p:
            d = 1.25 * p
            box = _pos(j.params.get("box_a_used"))
            return (min(d, 0.95 * box) if box else d), f"1.25 x the particle size of {j.name}"
    return 0.0, ""


def _derive(project, job) -> dict | None:
    if job.type not in PARTICLE_MAP_JOBS:
        return None
    lineage = [project.job(n) for n in project.lineage(job)]
    for j in lineage:                                # helical / filament maps: the density runs through the box
        p = j.params
        if _pos(p.get("helical_rise_a")) or _pos(p.get("filament_width_a")) or j.type in _FILAMENT_JOBS:
            return dict(side_a=math.inf, diameter_a=0.0, source=f"filaments ({j.name}): the whole box")
    owner = next((j for j in lineage if j.type in _MASK_SETTING), None)
    if owner is None:
        return None
    d = _pos(owner.params.get("diameter_a"))
    src = f"the mask diameter of {owner.name}"
    if not d:
        d, src = _particle_size(project, owner)
    mk = _user_mask(project, owner)
    if mk:
        try:
            dm = mask_diameter_a(mk)
        except Exception:                            # noqa: BLE001 - an unreadable mask: the particle size alone
            dm = 0.0
        if dm > d:
            d, src = dm, f"the extent of {owner.name}'s solvent mask ({os.path.basename(mk)})"
    if not d:
        return None
    return dict(side_a=round(FRAME_MARGIN * d, 1), diameter_a=round(d, 1), source=src)


def frame_of(project, path: str, job=None) -> dict | None:
    """The particle frame for a map file of the project (see the module's docstring), or None. job: the job the map
    belongs to when its file is not in that job's folder (a volume explorer's map in data/NNN/)."""
    job = job or job_of_path(project, path)
    if job is None:
        return None
    key = (project.root, job.name)
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_S:
            return hit[1]
    try:
        got = _derive(project, job)
    except Exception:                                # noqa: BLE001 - never the reason a map cannot be shown
        got = None
    with _lock:
        _cache[key] = (now, got)
        while len(_cache) > 512:
            _cache.pop(next(iter(_cache)))
    return got


def choose(project, path: str, frame: str = "particle", side_a: float = 0.0, job=None) -> tuple[float | None, dict]:
    """(the cube's side in Å for gallery's payloads - None: the automatic "tight" crop, inf: the whole box -, the
    header's frame info) for the frame the viewer asked for. side_a > 0 with "tight": a side already chosen in this
    view (the viewer keeps the first map's tight cube while maps are switched)."""
    frame = frame if frame in FRAMES else "particle"
    if frame == "box":
        return math.inf, dict(rule="box")
    if frame == "tight":
        s = _pos(side_a)
        return (s or None), dict(rule="tight", kept=bool(s))
    f = frame_of(project, path, job)
    if f is None:
        return None, dict(rule="tight", asked="particle", note="the particle size is not known for this map")
    return f["side_a"], dict(rule="particle" if math.isfinite(f["side_a"]) else "box", asked="particle",
                             diameter_a=f["diameter_a"] or None, source=f["source"])

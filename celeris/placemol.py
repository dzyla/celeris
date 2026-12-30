# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Place molecules (PlaceMolecules job): the maps (or atomic models) of particle sets drawn at their poses in the
tomograms they came from (subtomogram averaging) or on their micrographs (single particles), as one 3D scene in the
dashboard, with exports for ChimeraX, ArtiaX, Blender and other programs.

The model. A particle set with poses gives, per particle, a position X (Å) in the frame of its tomogram and a
rotation M that carries a point r of the map (Å from the map's centre voxel n // 2) into that frame:

    x = X + M r,      M = Ms Mp   (subtomogram, RELION 5: A = A_sub A_particle; tomo_refine: image = A_t Ms Mp @ map)

where X is the refined centre (picks/ of a refinement: X - Ms o, the origins folded in; tomo_refine.save_poses). The
map's z axis points along M[:, 2] (tomoview.picks' "axis"). A type is one particle set (or one class of a
classification) with its map; every particle of it is an instance of the type's mesh.

The mesh. A type's map at the 3D viewer's default level (gallery.volume_payload's "clean" level, the same crop,
downsampling and smoothing, so the mesh is the surface the viewer shows), triangulated
(naive surface nets: membranes.surface_nets) at four levels of detail: the map on grids of <= 128, 64, 32 and 16 voxels, each
coarser grid at the level that encloses the same volume (the voxels above it are counted), so a copy keeps its size
when the page swaps to a coarser mesh. The page picks the level of detail per type from the size of a copy on the
screen (web/placegeom.js lodFor) and a triangle budget, so thousands of copies stay at the display's frame rate.

The placement check. Each type's map placed at a sample of its poses is correlated with the tomogram there: the map
low-passed to the tomogram's voxel size and resampled at the tomogram's voxels within the map's radius (r_m = M^T
(x - X)), Pearson's r with the tomogram's density (inverted: dense matter is dark in Celeris, RELION and IMOD
tomograms). Controls at the same positions: uniformly random rotations, and the poses' rotations at uniformly random
positions in the tomogram. Summary `check` per type: median r at the poses and in the controls, the share of poses
above the 95th percentile of the random rotations, and z = (mean - control mean) / control sd. A pose set that does
not beat its random rotations is drawn where it is, but the page says so.

Outputs (jobs/NNN_placemolecules_*/):
    scene/scene.json              types (map, level, colour, radius, counts), units (tomograms: file, voxel size,
                                  origin; micrographs), the check, the camera; data/NNN/instances/<unit>.json: per
                                  type the instances (Å, quaternions w x y z of M, uid, score, class, half)
    exports/scene.cxc             ChimeraX: opens the tomograms and maps and places every copy (scene_positions.py:
                                  instanced positions of one model per type, not a model per copy)
    exports/<unit>_particles.star RELION / ArtiaX: rlnTomoName, rlnCoordinateX/Y/Z (tomogram voxels), rlnAngleRot /
                                  Tilt / Psi of M (ZYZ, RELION), rlnClassNumber (type), rlnImageName
    exports/<type>.obj            the type's mesh (Å about the map's centre); exports/<unit>.glb: glTF 2.0 with one
                                  mesh per type and a node per copy (instancing by reuse), Å
    exports/<unit>_pasted.mrc     (paste_volume) the maps summed at their poses on the tomogram's grid, and
             <unit>_labels.mrc    the type number where a copy's map is above its level (int16)
    exports/<unit>_<seg>.obj      (segmentation) a segmentation's surface in ChimeraX's frame (scene.cxc opens it);
                                  data/NNN/segments/: the page's meshes (placeseg.py); copies get membrane_a
Micrographs (single particles: placespa.py): a copy sits at its pick + shift with the rotation of its pose, z = its
depth from its own defocus (CtfRefine, TemplateMatch), the micrograph a plane at z = 0; the check correlates
CTF-modulated projections with the micrograph against shifted, mirrored, transposed, other-hand and random-rotation
controls, and data/NNN/residual/<stem>.mrc are residual micrographs (figure residual_power.png).
The page (web/placemol.js, web/placescene.js) draws the scene; levels and colours changed there are saved into
scene.json and the exports made again (`save_edits`).
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from . import pathmap
from .project import SET_JOBS, Project, logged, put_json
from .jobrules import TOMO_POSE_TABLE_JOBS
from .pickjobs import PICK_JOB_TYPES

STA_TYPES = TOMO_POSE_TABLE_JOBS + PICK_JOB_TYPES
SPA_TYPES = ("Refine3D", "Class3D", "HeteroRefine", "LocalRefine", "Reconstruct", "TemplateMatch", "CtfRefine",
             "Sieve")
PARTICLE_TYPES = STA_TYPES + SPA_TYPES + ("Select",)
TOMOGRAM_TYPES = ("TomoReconstruct", "Denoise", "TomoDewedge")
LOD_GRIDS = (128, 64, 32, 16)           # the meshes' levels of detail: the map on grids of at most this many voxels
CHECK_N = 300                           # placement check: poses sampled per type (all units together)
COLORS = ("#e8a33d", "#4fa3e0", "#6cc17a", "#e0605e", "#b28ad6", "#e6d35a", "#5fd0c4", "#f29bb5", "#9fb3c8",
          "#c98a5a")                    # one per type (distinct on dark and light backgrounds)
VERSION = 1


@dataclass
class PlaceMoleculesSettings:
    VERSION: ClassVar[int] = 2          # 2: surface_rule 2 by default (jobs made before keep rule 1)
    particles: tuple = ()               # particle sets with poses, one molecule type each (a refinement, a
                                        # classification - one type per class -, picks with poses, a Select of them);
                                        # "job:class" takes one class
    maps: tuple = ()                    # the map of each particle set, in the same order (a map job, "job:class", or a
                                        # .mrc file); empty or missing: the set's own map (each class its own)
    levels: str = ""                    # isosurface level per type, comma-separated in the same order (map units);
                                        # empty or 0: the 3D viewer's default level of that map
    colors: str = ""                    # colour per type (#rrggbb, comma-separated); empty: the palette's
    split_classes: bool = True          # a classification without a class given: one type per class
    kept_only: bool = True              # only the particles the job kept (picks: above the threshold; refinements:
                                        # the ones used)
    series: str = "20"                  # which micrographs / tilt series: a number N = the N with the most copies
                                        # (all types counted; ties by name), names (comma-separated), or empty / "all":
                                        # every one. 20 by default: a job on all 4,000 micrographs of a data set read
                                        # each one twice and projected every particle: too slow
    curate: int = 0                     # a Curate / Starred / Best micrographs job (the micrographs input): only its
                                        # accepted micrographs, before the rule of `series` (single particles)
    max_per_unit: int = 0               # at most this many copies per type in each tomogram (0: all; a random subset)
    check: bool = True                  # the placement check: each map at its poses against the tomogram, with random
                                        # rotations and random positions as controls
    segmentation: tuple = ()            # segmentations drawn as surfaces in the tomograms: MembraneSegment jobs or label /
                                        # probability .mrc files on a tomogram's grid (a file named after its tilt series)
    seg_level: float = 0.5              # a probability map's level (label maps keep their labels)
    seg_grid: str = "binned"            # how a segmentation file with a coarser voxel than the tomogram sits on it:
                                        # binned = made on the tomogram binned by averaging blocks of voxels (the two
                                        # volumes share their corner); centred = a grid of its own centred like the
                                        # tomogram's (a reconstruction at the coarser pixel, a Fourier-cropped copy:
                                        # voxel n // 2 on the tomogram's centre). The two differ by half a tomogram
                                        # voxel at bin 2; nothing in a file says which it is. Same voxel size: no
                                        # difference. MembraneSegment jobs: their own record
    paste_volume: bool = False          # also write the maps pasted at their poses on each tomogram's grid (an MRC) and
                                        # a label map (type number where a copy is above its level)
    residual: bool = True               # micrographs: write residual micrographs (each placed particle's CTF-modulated
                                        # projection subtracted) and check them (placespa.residuals)
    residual_max: int = 20              # ... on at most this many micrographs (those with the most particles)
    work_apix: float = 0.0              # micrographs: pixel size of the check and the residuals (Å; 0: 2 Å or the
                                        # micrograph's, whichever is coarser)
    seed: int = 0                       # random subsets and the check's controls
    gpus: str = "cpu"                   # cpu: starts at once beside GPU jobs (a light job); auto / a GPU number: waits
                                        # for that GPU - single particles' projections, residuals and checks on it
                                        # (beta-gal 24 micrographs: images 16 s CPU vs 4 s RTX 5090; job 36 vs 12 s)
    surface_rule: int = 2               # the default level's rule (gallery.SURFACE_RULE): 2 = the box corners count as
                                        # noise only if the map's own values below them say so (a resampled masked map
                                        # drew its mask's sphere under 1); 1 = box corners whose sd exceeds 1e-4 of the
                                        # peak always count as noise

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Jobs made before version 2 keep surface rule 1 (their meshes, regenerated or re-exported, stay the same)."""
        p = dict(params)
        if from_version < 2:
            p.setdefault("surface_rule", 1)
        return p


def spec():
    """The PlaceMolecules entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("PlaceMolecules", "the maps of particle sets drawn at their poses in their tomograms (or on their "
                   "micrographs) as one 3D scene: instanced surfaces with ambient occlusion, shadows and outlines in "
                   "the tomogram, coloured by type, class, score, depth or orientation; a placement check against the "
                   "tomogram; ChimeraX, ArtiaX (RELION star), glTF / OBJ and MRC exports; images and movies",
                   PlaceMoleculesSettings,
                   (Input("particles", PARTICLE_TYPES, many=True, setting=True, classes=True,
                          doc="particle sets with poses, one molecule type each (job:class: one class)"),
                    Input("maps", (), optional=True, kind="map", many=True, setting=True, classes=True,
                          allow_repeats=True, files=True,
                          doc="the map of each particle set, in the same order (default: the set's own map)"),
                    Input("segmentation", ("MembraneSegment",), optional=True, many=True, setting=True, files=True,
                          classes=False, doc="membranes (MembraneSegment) or label / probability maps (.mrc) shown as "
                                             "surfaces; each copy's distance to them"),
                    Input("micrographs", ("MotionCtf",) + SET_JOBS, optional=True, no_default=True,
                          doc="single particles: only these micrographs (a Curate / Starred / Best micrographs / "
                              "Micrograph subset job's "
                              "set, or a Motion & CTF job's)"),
                    Input("tomograms", TOMOGRAM_TYPES, optional=True, no_default=True,
                          doc="the tomograms to show (default: those of the particles' lineage, else the project's "
                              "newest reconstruction of each tilt series)")),
                   place_molecules_job, run_place_molecules, key=key,
                   figures=("placement_check.png", "residual_power.png"), holds=())


def key(s: dict) -> str:
    if not s or not s.get("types"):
        return ""
    t = s["types"]
    n = sum(int(x.get("n") or 0) for x in t)
    return f"{len(t)} type{'s' if len(t) != 1 else ''} · {n:,} copies · {s.get('units', 0)} " + \
        ("tomograms" if s.get("kind", "sta") == "sta" else "micrographs")


# ------------------------------------------------------------------------------------------------ the job
def _split(text: str) -> list[str]:
    return [t.strip() for t in str(text or "").split(",")]


def series_rule(text) -> tuple:
    """The `series` setting: ("all", None) for empty / "all" / 0, ("top", N) for a whole number, else ("names", set)."""
    t = str(text if text is not None else "").strip()
    if t.lower() in ("", "all", "0"):
        return "all", None
    if t.isdigit():
        return "top", int(t)
    return "names", {x for x in _split(t) if x}


def choose_units(project: Project, job, s, insts: dict, kind: str, movies: dict, log=print) -> list:
    """The micrographs / tilt series the scene, the check, the residuals and the exports use: those of the
    micrographs input (a set job's accepted ones, or a MotionCtf job's), then `series` (N with the most copies, ties
    by name; names; all). movies: {unit: movie id} (micrographs)."""
    names = sorted(insts)
    mc = job.params.get("micrographs")
    if kind == "spa" and mc not in (None, "", 0):
        from . import curate as cur
        cj = project.job(int(s.curate)) if s.curate else None
        if cj is not None:
            ok = []
            for u in names:
                try:
                    if cur.accepted(project, cj, int(movies[u])):
                        ok.append(u)
                except ValueError as e:
                    raise ValueError(f"Place molecules: micrographs = {cj.name}: {e}") from None
            what = cj.name
        else:
            have = {int(m) for m in project.micrographs(project.job(int(mc)))["movie_id"]}
            ok = [u for u in names if int(movies[u]) in have]
            what = project.job(int(mc)).name
        if not ok:
            raise ValueError(f"Place molecules: none of the particles' {len(names)} micrographs is in {what}")
        log(f"[place] {len(ok)} of {len(names)} micrographs with copies are in {what}")
        names = ok
    rule, arg = series_rule(s.series)
    where = "tomograms" if kind == "sta" else "micrographs"
    if rule == "names":
        miss = sorted(arg - set(names))
        if miss:
            log(f"[place] series: {', '.join(miss[:8])}{' ...' if len(miss) > 8 else ''} not among the {where} with "
                "copies")
        names = [u for u in names if u in arg]
        if not names:
            raise ValueError(f"Place molecules: none of the {where} named in series has copies")
    elif rule == "top" and len(names) > arg:
        cnt = {u: sum(len(d["xyz"]) for d in insts[u].values()) for u in names}
        names = sorted(sorted(names, key=lambda u: (-cnt[u], u))[:arg])
        log(f"[place] the {arg} {where} with the most copies of {len(cnt)} ({min(cnt[u] for u in names):,} - "
            f"{max(cnt[u] for u in names):,} each; series: a number, names or all)")
    return names


def place_molecules_job(project: Project, micrographs=None, tomograms=None, s: PlaceMoleculesSettings | None = None,
                        label: str = ""):
    from .jobspec import params_of
    s = s or PlaceMoleculesSettings()
    parts = [p for p in (s.particles or ()) if p not in (None, "", 0)]
    if not parts:
        raise ValueError("Place molecules: give at least one particle set with poses (a refinement, a classification "
                         "or picks with poses)")
    if len(s.maps or ()) > len(parts):
        raise ValueError(f"Place molecules: {len(s.maps)} maps for {len(parts)} particle sets (one map per set, in "
                         "the same order)")
    for c in _split(s.colors):
        if c and not is_hex(c):
            raise ValueError(f"colors: {c!r} is not #rrggbb")
    for v in _split(s.levels):
        if v:
            float(v)
    if int(s.max_per_unit) < 0:
        raise ValueError("max_per_unit: 0 or more")
    from .jobinputs import parse_ref
    ins, kinds = [], set()
    for ref in parts:
        j = project.job(parse_ref(ref)[0])
        src = _pose_job(project, j)
        kinds.add("sta" if src.type in STA_TYPES else "spa")
        if j.id not in [x.id for x in ins]:
            ins.append(j)
    if len(kinds) > 1:
        raise ValueError("Place molecules: particle sets of tomograms and of micrographs cannot share one scene")
    rule, arg = series_rule(s.series)
    if rule == "top" and arg < 1:
        raise ValueError("series: a number of 1 or more, names, or empty for all")
    if micrographs not in (None, "", 0) and "sta" in kinds:
        raise ValueError("Place molecules: the micrographs input is for single particles; tilt series are chosen "
                         "by name or number in series")
    if s.curate and micrographs in (None, "", 0):
        raise ValueError("curate: give the Curate / Starred / Best micrographs job as the micrographs input")
    for m in s.maps or ():
        if m not in (None, "", 0) and not str(m).lower().endswith((".mrc", ".map")):
            j = project.job(parse_ref(m)[0])
            if j.id not in [x.id for x in ins]:
                ins.append(j)
    from .placeseg import SEG_GRIDS, is_file
    if s.seg_grid not in SEG_GRIDS:
        raise ValueError(f"seg_grid: one of {', '.join(SEG_GRIDS)}, not {s.seg_grid!r}")
    for r in s.segmentation or ():
        if r in (None, "", 0) or is_file(r):
            continue
        j = project.job(parse_ref(r)[0])
        if j.type != "MembraneSegment":
            raise ValueError(f"segmentation: a MembraneSegment job or an .mrc file, not {j.name}")
        if j.id not in [x.id for x in ins]:
            ins.append(j)
    params = params_of(s)
    params["particles"] = [str(p) for p in parts]
    params["segmentation"] = [str(r) for r in (s.segmentation or ()) if r not in (None, "", 0)]
    params["maps"] = [str(m) if m not in (None, 0) else "" for m in (s.maps or ())]
    if micrographs not in (None, "", 0):
        mj = project.job(micrographs)
        if mj.type != "MotionCtf":
            raise ValueError(f"micrographs: a Motion & CTF job (or a Curate / Starred / Best micrographs job), not "
                             f"{mj.name}")
        params["micrographs"] = mj.id
        ins.append(mj)
        if s.curate:
            ins.append(project.job(int(s.curate)))
    if tomograms not in (None, "", 0):
        tj = project.job(tomograms)
        if tj.type not in TOMOGRAM_TYPES:
            raise ValueError(f"tomograms: a {'/'.join(TOMOGRAM_TYPES)} job, not {tj.name}")
        params["tomograms"] = tj.id
        ins.append(tj)
    tag = "_".join(str(p).replace(":", "c") for p in parts[:3])
    return project.new_job("PlaceMolecules", params, ins, label or f"on{tag}")


def _pose_job(project: Project, j):
    """The job whose poses a particle input carries (a Select: the poses job behind it)."""
    seen = 0
    while j.type == "Select" and seen < 20:
        src = j.params.get("source") or j.params.get("poses") or j.params.get("job")
        if src in (None, "", 0):
            break
        j = project.job(src)
        seen += 1
    if j.type not in STA_TYPES + SPA_TYPES:
        raise ValueError(f"Place molecules: {j.name} holds no poses (a refinement, classification or picks with poses)")
    return j


def _selected_uids(project: Project, j) -> np.ndarray | None:
    """A Select's particles (uids), or None for a job that is not one."""
    if j.type != "Select":
        return None
    try:
        z = project.table(j, "particles").read()
        return np.asarray(z["uid"], np.int64)
    except (OSError, KeyError, ValueError):
        return None


def _class_count(project: Project, j) -> int:
    t = (project.summary_of(j) or {}).get("class_table") or []
    return len(t)


# ------------------------------------------------------------------------------------------------ types
def resolve_types(project: Project, job, s: PlaceMoleculesSettings) -> list[dict]:
    """One dict per molecule type: key, label, ref (the particle input), source (the poses job's id), cls (1-based, 0:
    all), map (absolute path), map_ref, color, level (0: default)."""
    from .jobinputs import map_paths, parse_ref
    parts = [p for p in (job.params.get("particles") or s.particles or ()) if p not in (None, "", 0)]
    maps = list(job.params.get("maps") or s.maps or ())
    levels, colors = _split(s.levels), _split(s.colors)
    out = []
    for i, ref in enumerate(parts):
        jr, k = parse_ref(ref)
        j = project.job(jr)
        src = _pose_job(project, j)
        classes = [k] if k else []
        if not classes and s.split_classes and src.type in ("TomoClass3D", "Class3D", "HeteroRefine"):
            classes = list(range(1, _class_count(project, src) + 1))
        mref = maps[i] if i < len(maps) else ""
        for c in classes or [0]:
            if mref and str(mref).lower().endswith((".mrc", ".map")):
                path = project.abs(mref)
            elif mref:
                mj, mk = parse_ref(mref)
                mp = map_paths(project.job(mj), mk or c, project)
                path = mp.get("masked") or mp.get("map")
            elif src.type == "TomoPick":
                path = project.abs(src.params.get("template") or "") if src.params.get("template") else None
            else:
                mp = map_paths(src, c, project)
                path = mp.get("masked") or mp.get("map")
                if (not path or not os.path.exists(path)) and src.params.get("refine") not in (None, "", 0):
                    mp = map_paths(project.job(src.params["refine"]), c, project)    # (CtfRefine: its refinement's map)
                    path = mp.get("masked") or mp.get("map")
            if not path or not os.path.exists(path):
                raise ValueError(f"Place molecules: no map for {j.name}" + (f" class {c}" if c else "") +
                                 " (give one in maps)")
            n = len(out)
            out.append(dict(key=f"t{n + 1}", label=f"{j.name}" + (f" · class {c}" if c else ""), ref=str(ref),
                            job=j.id, source=src.id, source_type=src.type, cls=int(c), map=path,
                            map_ref=str(mref or ""), color=(colors[n] if n < len(colors) and colors[n] else
                                                            COLORS[n % len(COLORS)]),
                            level=float(levels[n]) if n < len(levels) and levels[n] else 0.0))
    return out


# ------------------------------------------------------------------------------------------------ instances (STA)
def sta_instances(project: Project, t: dict, s: PlaceMoleculesSettings, rng) -> dict:
    """{series name: dict(ts, xyz (n, 3) Å, M (n, 3, 3), uid, score, half, cls)} of one type."""
    from .tomo_pick import matrices
    from .tomoview import pick_table, tilt_set
    src = project.job(t["source"])
    pt = pick_table(project, src)
    if pt is None:
        raise ValueError(f"{src.name} has no 3D picks / particles table")
    pj, name = pt
    z = project.table(pj, name).read()
    ts = np.asarray(z.pop("movie"), np.int64)
    n = len(ts)
    c = {k: np.asarray(v) for k, v in z.items()}
    keep = np.ones(n, bool)
    if s.kept_only and "keep" in c:
        keep &= np.asarray(c["keep"], bool)
    uid = np.asarray(c.get("uid", np.arange(n)), np.int64)
    cls = np.zeros(n, np.int32)
    if t["cls"] or src.type == "TomoClass3D":
        try:
            ps = project.table(src, "poses").read()
            if "cls" in ps:
                look = dict(zip(np.asarray(ps["uid"], np.int64).tolist(), (np.asarray(ps["cls"]) + 1).tolist()))
                cls = np.array([look.get(int(u), 0) for u in uid], np.int32)
        except (OSError, KeyError, ValueError):
            pass
        if t["cls"]:
            keep &= cls == t["cls"]
    sel = _selected_uids(project, project.job(t["job"]))
    if sel is not None:
        keep &= np.isin(uid, sel)
    if all(k in c for k in ("rot", "tilt", "psi")):
        Mp = matrices(np.c_[c["rot"], c["tilt"], c["psi"]])
        Ms = matrices(np.c_[c["sub_rot"], c["sub_tilt"], c["sub_psi"]]) if "sub_rot" in c else np.eye(3)[None]
        M = Ms @ Mp
    else:
        M = np.repeat(np.eye(3)[None], n, 0)
    score = np.asarray(c.get("score", c.get("fit", np.full(n, np.nan))), np.float64)
    half = np.asarray(c.get("subset", np.zeros(n)), np.int32)
    xyz = np.c_[c["x_a"], c["y_a"], c["z_a"]].astype(np.float64)
    _, tset = tilt_set(project, pj)
    names = {i: ser["name"] for i, ser in enumerate(tset.series)}
    rule, want = series_rule(s.series)
    want = want if rule == "names" else None
    out = {}
    for k in np.unique(ts[keep]):
        nm = names.get(int(k), f"ts{int(k)}")
        if want and nm not in want:
            continue
        idx = np.flatnonzero(keep & (ts == k))
        if s.max_per_unit and len(idx) > s.max_per_unit:
            idx = np.sort(rng.choice(idx, int(s.max_per_unit), replace=False))
        out[nm] = dict(ts=int(k), xyz=xyz[idx], M=M[idx], uid=uid[idx], score=score[idx], half=half[idx],
                       cls=cls[idx])
    return out


def tomogram_units(project: Project, job, types: list, names: list) -> dict:
    """{series name: dict(name, path, apix, shape (z, y, x), origin_a (x, y, z of voxel 0), job)} of the tomograms."""
    import mrcfile
    from .tomoview import tomograms
    found = {}
    tj = job.params.get("tomograms")
    if tj not in (None, "", 0):
        found.update(tomograms(project, int(tj)))
    for t in types:
        if all(n in found for n in names):
            break
        for nm, info in tomograms(project, t["source"]).items():
            found.setdefault(nm, info)
    out = {}
    for nm in names:
        info = found.get(nm)
        if not info:
            continue
        path = project.abs(info["path"])
        with mrcfile.mmap(path, permissive=True, mode="r") as m:
            nz, ny, nx = m.data.shape
            apix = float(m.voxel_size.x) or float(info.get("apix") or 1.0)
        z0 = float(info.get("z_offset_a") or 0.0)
        out[nm] = dict(name=nm, kind="tomogram", path=project.rel(path), apix=apix, shape=[nz, ny, nx],
                       origin_a=[-(nx // 2) * apix, -(ny // 2) * apix, -(nz // 2) * apix + z0],
                       job=info.get("job"), denoised=bool(info.get("denoised")))
    return out


# ------------------------------------------------------------------------------------------------ meshes
def _read(path: str):
    from .maputil import read_mrc
    v, apix = read_mrc(path)
    return np.asarray(v, np.float32), float(apix)


def default_level(path: str, rule: int | None = None) -> dict:
    """The 3D viewer's default view of a map (gallery.volume_payload at 128 voxels): level, crop, smoothing. rule: the
    default level's rule (None: gallery.SURFACE_RULE; a job's surface_rule)."""
    from . import gallery
    b = gallery.volume_payload(path, size=128, rule=gallery.SURFACE_RULE if rule is None else int(rule))
    n = struct.unpack("<I", b[:4])[0]
    head = json.loads(b[4:4 + n].decode())
    return dict(level=float(head["level"]), crop_start=head["crop_start"], crop_size=head["crop_size"],
                smooth=bool(head.get("smooth_a")), box=int(head["box"]), apix=float(head["apix_file"]),
                levels=head.get("levels") or {}, lo=float(head["min"]), hi=float(head["max"]))


def _grid(v0: np.ndarray, look: dict, size: int):
    """The map on the viewer's crop at <= size voxels (smoothed as the viewer smooths it): (grid, file voxels per grid
    voxel (z, y, x), crop start)."""
    from scipy import ndimage
    from . import gallery
    cs, cz = look["crop_start"], look["crop_size"]
    sub = v0[cs[0]:cs[0] + cz[0], cs[1]:cs[1] + cz[1], cs[2]:cs[2] + cz[2]]
    g = gallery._downsample(sub, size)
    if look["smooth"] and size >= 96:
        g = ndimage.gaussian_filter(g, 1.0)
    elif size < 96:
        g = ndimage.gaussian_filter(g, 0.6)
    f = np.array(cz, np.float64) / np.array(g.shape, np.float64)
    return np.ascontiguousarray(g, np.float32), f, np.array(cs, np.float64)


def smoothed(v0: np.ndarray, apix: float, level: float, lowpass_a: float) -> tuple:
    """The map low-passed to lowpass_a Å (a Gaussian whose amplitude falls to 1/e at 1 / lowpass_a: sigma = lowpass_a /
    (pi sqrt 2)) and the level that encloses the same volume as `level` on the map as it is: (map, level). The
    Studio's smooth surfaces (an illustration's rounded molecules; the copies keep their size)."""
    from scipy import ndimage
    v = ndimage.gaussian_filter(v0.astype(np.float32), float(lowpass_a) / (math.pi * math.sqrt(2.0)) / float(apix))
    k = int((v0 >= level).sum())
    if k <= 0:
        return v, float(level)
    flat = np.partition(v.ravel(), v.size - k)
    return v, float(flat[v.size - k])


def lod_meshes(path: str, level: float = 0.0, grids=LOD_GRIDS, localres: str | None = None,
               rule: int | None = None, lowpass_a: float = 0.0) -> dict:
    """The map's surface at `level` (0: the viewer's default) at each level of detail: dict(level, look, radius_a,
    lods: [dict(grid, level, V (n, 3) float32 Å about the map's centre voxel n // 2 (x, y, z), N (n, 3) unit normals
    outward, T (m, 3) uint32, lr (n,) local resolution Å or None)]). rule: default_level's (a job's surface_rule).
    lowpass_a > 0: the surface of the map low-passed to that resolution at the level enclosing the same volume
    (`smoothed`; level stays the one asked for)."""
    from scipy import ndimage
    from .membranes import surface_nets
    look = default_level(path, rule)
    v0, apix = _read(path)
    lvl = float(level) if level else look["level"]
    lvl_asked = lvl
    if lowpass_a and float(lowpass_a) > 0:
        v0, lvl = smoothed(v0, apix, lvl, float(lowpass_a))
    centre = np.array([n // 2 for n in v0.shape], np.float64)          # z, y, x
    lr_vol = None
    if localres and os.path.exists(localres):
        lr_vol, _ = _read(localres)
        if lr_vol.shape != v0.shape:
            lr_vol = None
    lods, target = [], None
    for size in grids:
        g, f, cs = _grid(v0, look, int(size))
        if target is None:
            target = int((g >= lvl).sum() * np.prod(f))                  # file voxels enclosed at LOD 0
            L = lvl
        else:                                                           # the same enclosed volume on this grid
            k = max(1, int(round(target / np.prod(f))))
            flat = np.sort(g.ravel())[::-1]
            L = float(flat[min(k, flat.size) - 1]) if flat.size else lvl
        if not (g.min() < L < g.max()):
            continue
        p = np.pad(g, 1, mode="constant", constant_values=float(min(g.min(), L - 1)))
        Vx, F = surface_nets(p, L)
        if not len(F):
            continue
        V = Vx[:, ::-1] - 1.0                                           # z y x on g (less the pad)
        gz, gy, gx = np.gradient(p)
        q = (V + 1.0).T
        Nn = np.stack([ndimage.map_coordinates(a, q, order=1, mode="nearest") for a in (gx, gy, gz)], 1)
        fv = cs[None, :] + (V + 0.5) * f[None, :] - 0.5                 # file voxels (z, y, x)
        xyz = ((fv - centre[None, :]) * apix)[:, ::-1]                  # Å about the centre, x y z
        nrm = -Nn / f[::-1][None, :]                                    # outward: down the gradient (per file voxel)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
        lr = None
        if lr_vol is not None:
            lr = ndimage.map_coordinates(lr_vol, fv.T, order=1, mode="nearest").astype(np.float32)
        lods.append(dict(grid=int(max(g.shape)), level=L, V=xyz.astype(np.float32), N=nrm.astype(np.float32),
                         T=F.astype(np.uint32), lr=lr))
    if not lods:
        raise ValueError(f"{os.path.basename(path)}: nothing above level {lvl:.4g}")
    # one local-resolution range for every level of detail (each is coded 0..255 of it): the colours, and the colour
    # scale a saved picture gets, mean the same values whichever level is drawn or traced
    vals = [m["lr"] for m in lods if m["lr"] is not None and len(m["lr"]) and np.isfinite(m["lr"]).any()]
    if vals:
        rng = [float(min(np.nanmin(v) for v in vals)), float(max(np.nanmax(v) for v in vals))]
        for m in lods:
            m["lr_range"] = rng
    radius = float(np.sqrt((lods[0]["V"].astype(np.float64) ** 2).sum(1)).max())
    return dict(level=lvl_asked, look=look, radius_a=radius, apix=apix, box=int(max(v0.shape)), lods=lods)


def mesh_bytes(m: dict, extra: dict | None = None) -> bytes:
    """One level of detail as the page's binary mesh: uint32 header length, JSON header, then float32 positions (Å),
    uint32 triangles, int8 normals (x 127), uint8 local resolution (0..255 of lr_range) when there is one, or a uint8
    label colour index (segmentations: head labels); each part padded to 4 bytes."""
    V, T, N = m["V"], m["T"], m["N"]
    lr = m.get("lr")
    head = dict(nv=int(len(V)), nt=int(len(T)), grid=m["grid"], level=float(m["level"]), **(extra or {}))
    parts = [np.ascontiguousarray(V, np.float32).tobytes(), np.ascontiguousarray(T, np.uint32).tobytes()]
    nb = np.clip(np.round(N * 127), -127, 127).astype(np.int8).tobytes()
    parts.append(nb + b"\0" * (-len(nb) % 4))
    if m.get("lab") is not None:                                         # segmentations: a colour index per vertex
        q = np.ascontiguousarray(m["lab"], np.uint8).tobytes()
        parts.append(q + b"\0" * (-len(q) % 4))
        head["labels"] = True
    elif lr is not None and len(lr):
        lo, hi = m.get("lr_range") or (float(np.nanmin(lr)), float(np.nanmax(lr)))
        q = np.clip((lr - lo) / max(hi - lo, 1e-9) * 255, 0, 255).astype(np.uint8).tobytes()
        parts.append(q + b"\0" * (-len(q) % 4))
        head["lr_range"] = [lo, hi]
    h = json.dumps(head).encode()
    h += b" " * (-(len(h) + 4) % 4)
    return struct.pack("<I", len(h)) + h + b"".join(parts)


def read_mesh_bytes(b: bytes) -> dict:
    """mesh_bytes back: dict(V, T, N (float, unit), head)."""
    n = struct.unpack("<I", b[:4])[0]
    head = json.loads(b[4:4 + n])
    off, nv, nt = 4 + n, int(head["nv"]), int(head["nt"])
    V = np.frombuffer(b, np.float32, 3 * nv, off).reshape(nv, 3)
    off += 12 * nv
    T = np.frombuffer(b, np.uint32, 3 * nt, off).reshape(nt, 3)
    off += 12 * nt
    N = np.frombuffer(b, np.int8, 3 * nv, off).reshape(nv, 3).astype(np.float32) / 127.0
    return dict(V=V, T=T, N=N, head=head)


def opacity_of(o) -> float:
    """A type's / segmentation's opacity, 0 (hidden) .. 1 (opaque; scenes made before opacity existed)."""
    try:
        v = float(o.get("opacity", 1.0) if isinstance(o, dict) else o)
    except (TypeError, ValueError):
        return 1.0
    return 1.0 if not np.isfinite(v) else min(1.0, max(0.0, v))


# ------------------------------------------------------------------------------------------------ the placement check
def _rand_rot(n: int, rng) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.random(n, random_state=int(rng.integers(1 << 31))).as_matrix()


def _lowpassed(v: np.ndarray, apix_m: float, apix_t: float) -> np.ndarray:
    from scipy import ndimage
    sig = 0.6 * apix_t / apix_m
    return ndimage.gaussian_filter(v, sig) if sig > 0.3 else v


def correlations(tomo, origin_a, apix_t: float, vmap: np.ndarray, apix_m: float, radius_a: float, xyz: np.ndarray,
                 M: np.ndarray, invert: bool = True) -> np.ndarray:
    """Pearson's r of the map placed at each pose (xyz (n, 3) Å, M (n, 3, 3)) with the tomogram (z, y, x array or
    memory map) at its voxels within radius_a of the centre; NaN where the sphere leaves the tomogram."""
    from scipy import ndimage
    h = int(math.ceil(radius_a / apix_t)) + 1
    ax = np.arange(-h, h + 1, dtype=np.float64)
    gz, gy, gx = np.meshgrid(ax, ax, ax, indexing="ij")
    d = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)            # voxel offsets x y z
    inside = (d ** 2).sum(1) * apix_t ** 2 <= radius_a ** 2
    d = d[inside]
    c_m = np.array([n // 2 for n in vmap.shape], np.float64)           # z, y, x
    nz, ny, nx = tomo.shape
    out = np.full(len(xyz), np.nan)
    o = np.asarray(origin_a, np.float64)
    for i in range(len(xyz)):
        cv = (xyz[i] - o) / apix_t                                     # tomogram voxel (x y z), fractional
        ci = np.round(cv).astype(int)
        lo, hi = ci - h, ci + h + 1
        if (lo < 0).any() or hi[0] > nx or hi[1] > ny or hi[2] > nz:
            continue
        blk = np.asarray(tomo[lo[2]:hi[2], lo[1]:hi[1], lo[0]:hi[0]], np.float32)
        tv = blk.reshape(-1)[inside]
        r_t = (d + (ci - cv)) * apix_t                                 # Å from the pose's centre, tomogram frame
        r_m = r_t @ M[i]                                               # M^T r (rows)
        q = r_m[:, ::-1] / apix_m + c_m                                # map voxels z y x
        mv = ndimage.map_coordinates(vmap, q.T, order=1, mode="constant", cval=0.0)
        if invert:
            tv = -tv
        sa, sb = tv.std(), mv.std()
        if sa > 0 and sb > 0:
            out[i] = float(((tv - tv.mean()) * (mv - mv.mean())).mean() / (sa * sb))
    return out


def placement_check(project: Project, types: list, insts: dict, units: dict, meshes: dict, rng, log=print,
                    n_check: int = CHECK_N) -> dict:
    """Per type: r at the poses and in the controls (module docstring)."""
    import mrcfile
    out = {}
    for t in types:
        k = t["key"]
        rows = [(u, i) for u in insts if k in insts[u] and u in units for i in range(len(insts[u][k]["xyz"]))]
        if not rows:
            continue
        pick = rng.choice(len(rows), min(n_check, len(rows)), replace=False)
        by_unit = {}
        for p in pick:
            u, i = rows[p]
            by_unit.setdefault(u, []).append(i)
        v, apix_m = _read(t["map"])
        R = meshes[k]["radius_a"]
        r_pose, r_rot, r_pos, r_tr = [], [], [], []
        for u, idx in by_unit.items():
            U = units[u]
            idx = np.asarray(idx)
            vlow = _lowpassed(v, apix_m, U["apix"])
            X, M = insts[u][k]["xyz"][idx], insts[u][k]["M"][idx]
            with mrcfile.mmap(project.abs(U["path"]), permissive=True, mode="r") as m:
                tomo = m.data
                r_pose.append(correlations(tomo, U["origin_a"], U["apix"], vlow, apix_m, R, X, M))
                r_rot.append(correlations(tomo, U["origin_a"], U["apix"], vlow, apix_m, R, X, _rand_rot(len(X), rng)))
                r_tr.append(correlations(tomo, U["origin_a"], U["apix"], vlow, apix_m, R, X, np.transpose(M, (0, 2, 1))))
                nz, ny, nx = U["shape"]
                ext = np.array([nx, ny, nz], np.float64) * U["apix"]
                Xr = np.asarray(U["origin_a"])[None, :] + rng.uniform(0.15, 0.85, (len(X), 3)) * ext[None, :]
                Xr[:, 2] = X[:, 2] if len(X) else Xr[:, 2]                 # (at the particles' depths: in the ice)
                r_pos.append(correlations(tomo, U["origin_a"], U["apix"], vlow, apix_m, R, Xr, M))
        a, b, c, e = (np.concatenate(x) for x in (r_pose, r_rot, r_pos, r_tr))
        a, b, c, e = a[np.isfinite(a)], b[np.isfinite(b)], c[np.isfinite(c)], e[np.isfinite(e)]
        if not len(a) or not len(b):
            continue
        p95 = float(np.percentile(b, 95))
        z = float((a.mean() - b.mean()) / max(b.std(), 1e-9))
        out[k] = dict(n=int(len(a)), r_pose=round(float(np.median(a)), 4), r_random_rotation=round(float(np.median(b)), 4),
                      r_random_position=round(float(np.median(c)), 4) if len(c) else None,
                      r_transposed=round(float(np.median(e)), 4) if len(e) else None,
                      above_random95=round(float((a > p95).mean()), 3), z=round(z, 2),
                      verdict="placed" if z >= 2 else "not better than random rotations")
        log(f"[place] {t['label']}: r at the poses {out[k]['r_pose']:.3f}, random rotations "
            f"{out[k]['r_random_rotation']:.3f}, random positions {out[k]['r_random_position']}, the rotations transposed "
            f"{out[k]['r_transposed']}, "
            f"{out[k]['above_random95']:.0%} above the controls' 95th percentile, z {z:.1f} ({len(a)} poses)")
        out[k]["hist"] = dict(pose=np.histogram(a, 30, (-0.3, 0.6))[0].tolist(),
                              rotation=np.histogram(b, 30, (-0.3, 0.6))[0].tolist(), range=[-0.3, 0.6])
    return out


# ------------------------------------------------------------------------------------------------ exports
def quats(M: np.ndarray) -> np.ndarray:
    """(n, 4) w x y z of rotation matrices (n, 3, 3), w >= 0."""
    from scipy.spatial.transform import Rotation
    if not len(M):
        return np.zeros((0, 4))
    q = Rotation.from_matrix(np.asarray(M, np.float64)).as_quat()      # x y z w
    q = np.c_[q[:, 3], q[:, :3]]
    q[q[:, 0] < 0] *= -1
    return q


def instance_json(unit: str, insts: dict) -> dict:
    out = dict(unit=unit, types={})
    for k, d in insts.items():
        sc = np.asarray(d["score"], np.float64)
        out["types"][k] = dict(n=int(len(d["xyz"])), xyz=np.round(d["xyz"], 1).ravel().tolist(),
                               q=np.round(quats(d["M"]), 5).ravel().tolist(), uid=[str(int(u)) for u in d["uid"]],
                               score=[None if not np.isfinite(x) else round(float(x), 4) for x in sc],
                               half=np.asarray(d["half"]).astype(int).tolist(), cls=np.asarray(d["cls"]).astype(int).tolist())
        for extra in ("membrane_a", "depth_a"):
            if extra in d:
                out["types"][k][extra] = [None if not np.isfinite(x) else round(float(x), 1) for x in d[extra]]
    return out


def write_obj(path: str, m: dict, name: str):
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(f"# Celeris PlaceMolecules {name}: {len(m['V'])} vertices, {len(m['T'])} triangles, A about the map "
                 f"centre\no {name}\n")
        np.savetxt(fh, m["V"], fmt="v %.3f %.3f %.3f")
        np.savetxt(fh, m["N"], fmt="vn %.4f %.4f %.4f")
        T = m["T"].astype(np.int64) + 1
        np.savetxt(fh, np.c_[T[:, 0], T[:, 0], T[:, 1], T[:, 1], T[:, 2], T[:, 2]], fmt="f %d//%d %d//%d %d//%d")
    pathmap.replace(tmp, path)


def write_glb(path: str, meshes: list, nodes: list):
    """glTF 2.0 binary: meshes = [dict(name, V, N, T, color (r, g, b), opacity (0..1, default 1))], nodes = [(mesh
    index, 4x4 matrix row-major, name)] (each node reuses its mesh: instancing by reference, as Blender's linked
    duplicates). A mesh with opacity < 1 gets material alpha with alphaMode BLEND."""
    bin_parts, views, accessors, gmeshes, materials = [], [], [], [], []
    off = 0

    def add(arr: np.ndarray, target: int, comp: int, kind: str, minmax: bool = False):
        nonlocal off
        b = np.ascontiguousarray(arr).tobytes()
        pad = b"\0" * (-len(b) % 4)
        views.append(dict(buffer=0, byteOffset=off, byteLength=len(b), target=target))
        acc = dict(bufferView=len(views) - 1, componentType=comp, count=int(arr.shape[0]), type=kind)
        if minmax:
            acc["min"] = [float(x) for x in arr.min(0)]
            acc["max"] = [float(x) for x in arr.max(0)]
        accessors.append(acc)
        bin_parts.append(b + pad)
        off += len(b) + len(pad)
        return len(accessors) - 1
    for i, m in enumerate(meshes):
        a_pos = add(np.asarray(m["V"], np.float32), 34962, 5126, "VEC3", True)
        a_nrm = add(np.asarray(m["N"], np.float32), 34962, 5126, "VEC3")
        a_idx = add(np.asarray(m["T"], np.uint32).reshape(-1), 34963, 5125, "SCALAR")
        a = opacity_of(m)
        mat = dict(name=m["name"], pbrMetallicRoughness=dict(baseColorFactor=list(m["color"]) + [round(a, 4)],
                                                            metallicFactor=0.0, roughnessFactor=0.6))
        if a < 1:                                   # (glTF: alpha is ignored unless the material blends)
            mat["alphaMode"] = "BLEND"
        materials.append(mat)
        gmeshes.append(dict(name=m["name"], primitives=[dict(attributes=dict(POSITION=a_pos, NORMAL=a_nrm),
                                                             indices=a_idx, material=i)]))
    gnodes = []
    for mi, mat, name in nodes:
        mat = np.asarray(mat, np.float64)
        gnodes.append(dict(mesh=int(mi), name=name, matrix=[float(x) for x in mat.T.ravel()]))   # column-major
    doc = dict(asset=dict(version="2.0", generator="Celeris PlaceMolecules"), scene=0,
               scenes=[dict(nodes=list(range(len(gnodes))))], nodes=gnodes, meshes=gmeshes, materials=materials,
               accessors=accessors, bufferViews=views, buffers=[dict(byteLength=off)])
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    binb = b"".join(bin_parts)
    total = 12 + 8 + len(js) + 8 + len(binb)
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A) + js)
        fh.write(struct.pack("<II", len(binb), 0x004E4942) + binb)
    pathmap.replace(tmp, path)


def write_star(path: str, unit: dict, rows: list):
    """RELION 3 style particles for ArtiaX / RELION: coordinates in the tomogram's voxels, angles of M."""
    from .star import _token                 # (a name with a space in quotes, as star.write_star)
    from .tomo_pick import euler
    lines = ["", "# Celeris PlaceMolecules: copies at their poses (rlnAngle* of M = Ms Mp: map frame -> tomogram)",
             "", "data_particles", "", "loop_"]
    cols = ["rlnTomoName", "rlnCoordinateX", "rlnCoordinateY", "rlnCoordinateZ", "rlnAngleRot", "rlnAngleTilt",
            "rlnAnglePsi", "rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst", "rlnClassNumber",
            "rlnImageName", "rlnLogLikeliContribution"]
    lines += [f"_{c} #{i + 1}" for i, c in enumerate(cols)]
    o, ap = np.asarray(unit["origin_a"], np.float64), unit["apix"]
    for tnum, d, tname in rows:
        if not len(d["xyz"]):
            continue
        vox = (d["xyz"] - o[None, :]) / ap
        ang = euler(d["M"])
        for i in range(len(vox)):
            sc = d["score"][i]
            img = _token(f"{tname}/{int(d['uid'][i])}")
            lines.append(f"{_token(unit['name'])} {vox[i, 0]:.2f} {vox[i, 1]:.2f} {vox[i, 2]:.2f} {ang[i, 0]:.3f} "
                         f"{ang[i, 1]:.3f} {ang[i, 2]:.3f} 0 0 0 {tnum} {img} "
                         f"{(sc if np.isfinite(sc) else 0):.4f}")
    with open(path + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    pathmap.replace(path + ".tmp", path)


def write_chimerax(job, scene: dict, units: dict, insts: dict, exp: str) -> str:
    """scene.cxc + scene_positions.py: ChimeraX opens each tomogram (#1.k, its origin), each type's map once per
    tomogram and gives that model one position per copy (Places: drawn instanced). Coordinates: ChimeraX scene Å =
    the tomogram file's voxel i at its origin + i apix; a copy's map voxel j at x = X + M (j - c) apix_m."""
    pos = {}
    for ui, (un, U) in enumerate(units.items()):
        o = np.asarray(U["origin_a"], np.float64)
        for ti, t in enumerate(scene["types"]):
            d = insts.get(un, {}).get(t["key"])
            if d is None or not len(d["xyz"]):
                continue
            c = np.array(t["centre_vox"], np.float64) * t["apix"]          # x y z Å of the map's centre voxel
            mats = []
            for X, M in zip(d["xyz"], d["M"]):
                tr = (X - o) - M @ c                                        # ChimeraX's map frame: voxel 0 at 0
                mats.append(np.round(np.c_[M, tr].ravel(), 5).tolist())
            pos[f"{ui + 1}.{ti + 2}"] = mats
    with open(os.path.join(exp, "scene_positions.json"), "w", encoding="utf-8") as fh:
        json.dump(pos, fh)
    py = ('"""Celeris PlaceMolecules: one position per copy (instanced) for the models scene.cxc opened."""\n'
          "import json, os\nimport numpy as np\nfrom chimerax.geometry import Places, Place\n"
          "here = os.path.dirname(os.path.abspath(__file__))\n"
          "pos = json.load(open(os.path.join(here, 'scene_positions.json')))\n"
          "for spec, mats in pos.items():\n"
          "    ms = session.models.list(model_id=tuple(int(x) for x in spec.split('.')))\n"
          "    if not ms or not mats:\n        continue\n"
          "    pl = Places([Place(matrix=np.array(m, float).reshape(3, 4)) for m in mats])\n"
          "    ms[0].positions = pl\n"
          "session.logger.info(f'Celeris: placed {sum(len(m) for m in pos.values())} copies')\n")
    with open(os.path.join(exp, "scene_positions.py"), "w", encoding="utf-8") as fh:
        fh.write(py)
    lines = [f"# Celeris PlaceMolecules {job.name}: open in ChimeraX (open scene.cxc)", "close session"]
    for ui, (un, U) in enumerate(units.items()):
        ap = U["apix"]
        lines.append(f"open {json.dumps(U['abs'])} format mrc id #{ui + 1}.1")
        lines.append(f"volume #{ui + 1}.1 voxelSize {ap:.4f} originIndex 0,0,0 style image")
        o = U["origin_a"]
        lines.append(f"# scene Å = file voxel x apix; the Celeris frame = scene + ({o[0]:.1f}, {o[1]:.1f}, {o[2]:.1f}) Å")
        for ti, t in enumerate(scene["types"]):
            if not insts.get(un, {}).get(t["key"]) or not len(insts[un][t["key"]]["xyz"]):
                continue
            mid, a = f"#{ui + 1}.{ti + 2}", opacity_of(t)
            lines.append(f"open {json.dumps(t['map_abs'])} format mrc id {mid}")
            lines.append(f"volume {mid} originIndex 0,0,0 level {t['level']:.6g} color {t['color']} "
                         f"style surface" + (f" transparency {1 - a:.3g}" if 0 < a < 1 else ""))
            if a <= 0:
                lines.append(f"hide {mid} models")
        for si, sg in enumerate(scene.get("segments") or []):
            e = (sg.get("units") or {}).get(un)
            if e and e.get("obj"):
                mid = f"#{ui + 1}.{len(scene['types']) + 2 + si}"
                a = opacity_of(sg)
                lines.append(f"open {e['obj']} id {mid}")
                lines.append(f"color {mid} {sg['color']}")
                if 0 < a < 1:
                    lines.append(f"transparency {mid} {round(100 * (1 - a))} target s")
                elif a <= 0:
                    lines.append(f"hide {mid} models")
        if ui:
            lines.append(f"hide #{ui + 1} models")
    lines.append("runscript scene_positions.py")
    lines.append("view")
    p = os.path.join(exp, "scene.cxc")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return p


def paste_volume(project: Project, unit: dict, types: list, insts: dict, meshes: dict, out_map: str, out_lab: str,
                 log=print):
    """The maps summed at their poses on the tomogram's grid (float32) and a label map (int16: type number where a
    copy's map is above its level) - for segmentation tools, IMOD / Amira overlays."""
    from scipy import ndimage
    from .maputil import write_mrc
    nz, ny, nx = unit["shape"]
    ap = unit["apix"]
    o = np.asarray(unit["origin_a"], np.float64)
    vol = np.zeros((nz, ny, nx), np.float32)
    lab = np.zeros((nz, ny, nx), np.int16)
    for ti, t in enumerate(types):
        d = insts.get(t["key"])
        if d is None or not len(d["xyz"]):
            continue
        v, apix_m = _read(t["map"])
        v = _lowpassed(v, apix_m, ap)
        lvl = meshes[t["key"]]["level"]
        R = meshes[t["key"]]["radius_a"]
        h = int(math.ceil(R / ap)) + 1
        ax = np.arange(-h, h + 1, dtype=np.float64)
        gz, gy, gx = np.meshgrid(ax, ax, ax, indexing="ij")
        dd = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
        c_m = np.array([n // 2 for n in v.shape], np.float64)
        for X, M in zip(d["xyz"], d["M"]):
            cv = (X - o) / ap
            ci = np.round(cv).astype(int)
            r_m = ((dd + (ci - cv)) * ap) @ M
            q = r_m[:, ::-1] / apix_m + c_m
            mv = ndimage.map_coordinates(v, q.T, order=1, mode="constant", cval=0.0).reshape(gz.shape)
            z0, y0, x0 = ci[2] - h, ci[1] - h, ci[0] - h
            sl = (slice(max(z0, 0), min(z0 + 2 * h + 1, nz)), slice(max(y0, 0), min(y0 + 2 * h + 1, ny)),
                  slice(max(x0, 0), min(x0 + 2 * h + 1, nx)))
            if any(s.stop <= s.start for s in sl):
                continue
            sub = mv[sl[0].start - z0:sl[0].stop - z0, sl[1].start - y0:sl[1].stop - y0, sl[2].start - x0:sl[2].stop - x0]
            vol[sl] += sub
            lab[sl][sub >= lvl] = ti + 1
    write_mrc(out_map, vol, ap)
    write_mrc(out_lab, lab.astype(np.float32), ap)
    for p in (out_map, out_lab):                    # the tomogram's header origin, so ChimeraX / IMOD overlay them
        _set_origin(p, o)


def _set_origin(path: str, origin):
    import mrcfile
    with mrcfile.open(path, mode="r+", permissive=True) as m:
        m.header.origin.x, m.header.origin.y, m.header.origin.z = (float(x) for x in origin)


def _hex(c: str):
    return tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))


def export_all(project: Project, job, scene: dict, units: dict, insts: dict, meshes: dict, s, log=print) -> list:
    """Every export file (module docstring); returns their names."""
    exp = os.path.join(job.path, "exports")
    os.makedirs(exp, exist_ok=True)
    made = []
    for t in scene["types"]:
        m = meshes[t["key"]]["lods"][0]
        write_obj(os.path.join(exp, f"{t['key']}.obj"), m, t["label"])
        made.append(f"{t['key']}.obj")
    for un, U in units.items():
        rows = [(ti + 1, insts[un][t["key"]], t["label"].split(" ")[0]) for ti, t in enumerate(scene["types"])
                if t["key"] in insts.get(un, {})]
        if U.get("kind") == "micrograph":
            from .placespa import write_star as spa_star
            spa_star(os.path.join(exp, f"{un}_particles.star"), U, rows)
        else:
            write_star(os.path.join(exp, f"{un}_particles.star"), U, rows)
        made.append(f"{un}_particles.star")
        gm, nodes = [], []
        for ti, t in enumerate(scene["types"]):
            lods = meshes[t["key"]]["lods"]
            m = lods[min(1, len(lods) - 1)]
            gm.append(dict(name=t["label"], V=m["V"], N=m["N"], T=m["T"], color=_hex(t["color"]), opacity=opacity_of(t)))
            d = insts.get(un, {}).get(t["key"])
            if d is None or opacity_of(t) <= 0:          # fully transparent: hidden, no copies
                continue
            for X, M, u in zip(d["xyz"], d["M"], d["uid"]):
                A = np.eye(4)
                A[:3, :3] = M
                A[:3, 3] = X
                nodes.append((ti, A, f"{t['key']}_{int(u)}"))
        for sg in scene.get("segments") or []:                  # segmentations: one mesh, at the tomogram's frame
            lods = (sg.get("_lods") or {}).get(un)
            if lods and opacity_of(sg) > 0:
                m = lods[min(1, len(lods) - 1)]
                gm.append(dict(name=sg["label"], V=m["V"], N=m["N"], T=m["T"], color=_hex(sg["color"]),
                               opacity=opacity_of(sg)))
                nodes.append((len(gm) - 1, np.eye(4), f"{sg['key']}_{un}"))
        write_glb(os.path.join(exp, f"{un}.glb"), gm, nodes)
        made.append(f"{un}.glb")
    for U in units.values():
        U["abs"] = project.abs(U["path"])
    for t in scene["types"]:
        t["map_abs"] = project.abs(t["map"])
    write_chimerax(job, scene, units, insts, exp)
    made += ["scene.cxc", "scene_positions.py", "scene_positions.json"]
    if s.paste_volume:
        for un, U in units.items():
            if U.get("kind") == "micrograph":
                continue
            t0 = time.time()
            paste_volume(project, U, scene["types"], insts.get(un, {}), meshes, os.path.join(exp, f"{un}_pasted.mrc"),
                         os.path.join(exp, f"{un}_labels.mrc"), log=log)
            made += [f"{un}_pasted.mrc", f"{un}_labels.mrc"]
            log(f"[place] {un}: pasted volume and labels ({time.time() - t0:.1f} s)")
    return made


# ------------------------------------------------------------------------------------------------ the run
def mesh_dir(job) -> str:
    return os.path.join(job.data_path, "meshes")


def write_meshes(job, t: dict, ms: dict):
    d = mesh_dir(job)
    os.makedirs(d, exist_ok=True)
    tag = _level_tag(ms["level"])
    for i, m in enumerate(ms["lods"]):
        b = mesh_bytes(m, dict(type=t["key"], lod=i, radius_a=ms["radius_a"]))
        p = os.path.join(d, f"{t['key']}_{tag}_lod{i}.bin")
        with open(p + ".tmp", "wb") as fh:
            fh.write(b)
        pathmap.replace(p + ".tmp", p)


def _level_tag(level: float) -> str:
    return f"{level:.6g}".replace("-", "m").replace(".", "p")


def scene_path(job, name: str = "scene.json") -> str:
    """jobs/NNN/scene/<name> (a subfolder: Job.organize leaves it alone)."""
    return os.path.join(job.path, "scene", name)


@logged
def run_place_molecules(project: Project, job, log=print) -> dict:
    from .jobinputs import local_resolution_path
    from .jobspec import settings_of
    job = project.job(job)
    s = settings_of(job, PlaceMoleculesSettings)
    t0 = time.time()
    rng = np.random.default_rng(int(s.seed))
    types = resolve_types(project, job, s)
    kind = "sta" if all(t["source_type"] in STA_TYPES for t in types) else "spa"
    where = "tomograms" if kind == "sta" else "micrographs"
    data = job.data_path
    os.makedirs(os.path.join(data, "instances"), exist_ok=True)
    insts: dict = {}
    spa_units, pjobs, signs, optics = {}, [], {}, None
    for t in types:
        if kind == "sta":
            per = sta_instances(project, t, s, rng)
        else:
            from . import placespa as sp
            from .pipeline import optics_of
            per, pj = sp.spa_instances(project, t, s, rng)
            spa_units.update(sp.micrograph_units(project, per))
            pjobs.append(pj)
            signs[t["key"]] = sp.contrast_sign(project, pj)
            optics = optics or optics_of(project, pj)
        t["n"] = int(sum(len(d["xyz"]) for d in per.values()))
        for un, d in per.items():
            insts.setdefault(un, {})[t["key"]] = d
        log(f"[place] {t['label']}: {t['n']:,} copies in {len(per)} {where}; map {os.path.basename(t['map'])}")
    chosen = set(choose_units(project, job, s, insts, kind, {u: d["movie"] for u, d in spa_units.items()}, log))
    for un in [u for u in insts if u not in chosen]:
        insts.pop(un)
    for t in types:
        t["n"] = int(sum(len(insts[u][t["key"]]["xyz"]) for u in insts if t["key"] in insts[u]))
    units = tomogram_units(project, job, types, sorted(insts)) if kind == "sta" else \
        {u: spa_units[u] for u in sorted(insts) if u in spa_units}
    missing = sorted(set(insts) - set(units))
    if missing:
        log(f"[place] no tomogram of {', '.join(missing)}: those copies are left out (a Reconstruct tomograms job "
            "makes them)")
        for m in missing:
            insts.pop(m, None)
        for t in types:                               # (counted again: the summary's copies are the copies shown)
            t["n"] = int(sum(len(insts[u][t["key"]]["xyz"]) for u in insts if t["key"] in insts[u]))
    if not units:
        raise ValueError("Place molecules: none of the particles' tilt series has a tomogram (run Reconstruct "
                         "tomograms first, or give the tomograms input)" if kind == "sta" else
                         "Place molecules: no particles on any micrograph")
    meshes = {}
    for t in types:
        t1 = time.time()
        src = project.job(t["source"])
        lr = local_resolution_path(src, t["cls"], project) if t["map"] and not t["map_ref"] else None
        ms = lod_meshes(t["map"], t["level"], localres=lr, rule=s.surface_rule)
        meshes[t["key"]] = ms
        t.update(level=float(ms["level"]), default_level=float(ms["look"]["level"]), radius_a=round(ms["radius_a"], 1),
                 apix=ms["apix"], box=ms["box"], centre_vox=[ms["box"] // 2] * 3, levels_hint=ms["look"]["levels"],
                 range=[ms["look"]["lo"], ms["look"]["hi"]], localres=project.rel(lr) if lr else None,
                 lods=[dict(grid=m["grid"], triangles=int(len(m["T"])), level=float(m["level"])) for m in ms["lods"]])
        write_meshes(job, t, ms)
        log(f"[place] {t['label']}: surface at {ms['level']:.4g}, " +
            ", ".join(f"{m['grid']}: {len(m['T']):,}" for m in ms["lods"]) + f" triangles; radius {ms['radius_a']:.0f} Å "
            f"({time.time() - t1:.1f} s)")
    segments = []
    if s.segmentation and kind == "spa":
        log("[place] segmentations are for tomograms: left out on micrographs")
    elif s.segmentation:
        from .placeseg import build
        t1 = time.time()
        segments = build(project, job, s.segmentation, units, insts, level=float(s.seg_level), log=log,
                         grid=s.seg_grid)
        log(f"[place] segmentations: {time.time() - t1:.1f} s")
    check, resid = {}, {}
    if kind == "spa":
        from .scheduler import wants_gpu
        dev = sp.device() if wants_gpu(job) else "cpu"    # (inline too: a "cpu" job never takes a GPU it was not given)
        mics = sp.Micrographs(project, dev)
        sp.CLOCK = sp.Clock(dev)
        log(f"[place] images on {dev}")
    try:                                              # (the micrograph readers end with the job's image work,
        #                                               a failure too: test_spa_failure_leaves_no_reader_threads)
        if s.check:
            t1 = time.time()
            if kind == "sta":
                check = placement_check(project, types, insts, units, meshes, rng, log=log)
            else:
                check = sp.spa_check(project, types, insts, units, optics, rng, log=log, w_set=float(s.work_apix),
                                     signs=signs, mics=mics, dev=dev)
            log(f"[place] placement check: {time.time() - t1:.1f} s")
        if kind == "spa" and s.residual and int(s.residual_max) > 0:
            t1 = time.time()
            picks = sp.pick_positions(project, pjobs, set(units))
            resid = sp.residuals(project, job, types, insts, units, meshes, optics, rng, picks,
                                 max_mics=int(s.residual_max), w_set=float(s.work_apix), signs=signs, log=log,
                                 mics=mics, dev=dev)
            for U in units.values():
                U["residual"] = any(m["name"] == U["name"] for m in resid.get("micrographs", []))
            log(f"[place] residual micrographs: {time.time() - t1:.1f} s")
    finally:
        if kind == "spa":
            mics.close()
    if kind == "spa":
        log(f"[place] image work on {dev}: {sp.CLOCK.line()}")
    for un in insts:
        put_json(os.path.join(data, "instances", f"{un}.json"), instance_json(un, insts[un]), separators=(",", ":"))
    tpub = [{k: v for k, v in t.items() if k not in ("map_abs",)} for t in types]
    for t in tpub:
        t["map"] = project.rel(t["map"])
    scene = dict(version=VERSION, kind=kind, job=job.name, types=tpub,
                 units=[dict(U, counts={k: int(len(insts[un][k]["xyz"])) for k in insts.get(un, {})})
                        for un, U in units.items()],
                 segments=segments, check=check, residual=resid or None, camera=None, data=project.rel(data))
    for t in scene["types"]:
        t["map_abs"] = project.abs(t["map"])
    made = export_all(project, job, scene, {un: dict(U) for un, U in units.items()}, insts, meshes, s, log=log)
    for t in scene["types"]:
        t.pop("map_abs", None)
    for sg in scene["segments"]:
        sg.pop("_lods", None)
    put_json(scene_path(job), scene, indent=1)        # (the page reads it while a job runs again: whole or the old one)
    _check_figure(job, scene)
    if resid:
        _residual_figure(job, resid)
    summ = dict(kind=kind, units=len(units), copies=int(sum(t["n"] for t in types)),
                types=[dict(key=t["key"], label=t["label"], n=t["n"], level=t["level"], color=t["color"],
                            triangles=t["lods"][0]["triangles"], check=check.get(t["key"], {}).get("z"))
                       for t in types],
                check={k: {kk: vv for kk, vv in v.items() if kk != "hist"} for k, v in check.items()},
                exports=made, seconds=round(time.time() - t0, 1))
    if kind == "spa":
        summ["spa_time"] = dict(device=str(dev), **sp.CLOCK.summary())
    if resid:
        summ["residual"] = {k: v for k, v in resid.items() if k != "micrographs"}
        summ["residual"]["micrographs"] = len(resid.get("micrographs", []))
    bad = [t for t in types if check.get(t["key"], {}).get("verdict", "placed") != "placed"]
    if bad:                                         # one per type, its verdict first (the page marks its row too)
        summ["warnings"] = [f"{t['label']}: {check[t['key']]['verdict']} (placement check z "
                            f"{check[t['key']].get('z', float('nan')):.1f}): the map at its poses correlates with the "
                            f"{where[:-1]} no better than the controls, so its copies may be drawn at random orientations "
                            "- the poses, the map or the images may not match" for t in bad]
    if missing:
        summ["left_out"] = missing
        summ["warnings"] = summ.get("warnings", []) + [
            (f"{len(missing)} tilt series with copies have no tomogram" if kind == "sta" else
             f"{len(missing)} micrographs with copies were not found") + f" ({', '.join(missing[:6])}"
            + (" ..." if len(missing) > 6 else "") + "): their copies are left out"
            + (" (a Reconstruct tomograms job makes them, or give the tomograms input)" if kind == "sta" else "")]
    log(f"[place] {summ['copies']:,} copies of {len(types)} types in {len(units)} {where} "
        f"({time.time() - t0:.1f} s)")
    project.set_status(job, "finished", summ)
    return summ


def _check_figure(job, scene: dict):
    """placement_check.png: per type, histograms of r at the poses and at random rotations."""
    chk = scene.get("check") or {}
    if not chk:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plotstyle import T, themed

    @themed
    def fig(path):
        n = len(chk)
        f, axs = plt.subplots(1, n, figsize=(3.6 * n, 2.8), squeeze=False)
        for ax, (k, c) in zip(axs[0], chk.items()):
            lo, hi = c["hist"]["range"]
            x = np.linspace(lo, hi, len(c["hist"]["pose"]) + 1)
            ctr = (x[:-1] + x[1:]) / 2
            w = x[1] - x[0]
            lab = next((t["label"] for t in scene["types"] if t["key"] == k), k)
            ax.bar(ctr, c["hist"]["rotation"], w, color=T.ink3, alpha=0.7, label="random rotations")
            ax.bar(ctr, c["hist"]["pose"], w, color=T.series[0], alpha=0.75, label="poses")
            ax.set_xlabel("r with the " + ("tomogram" if scene.get("kind", "sta") == "sta" else "micrograph"))
            ax.set_title(f"{lab}\nz {c['z']:.1f}", fontsize=9)
            ax.legend(fontsize=7, frameon=False)
        f.tight_layout()
        f.savefig(path, dpi=110)
        plt.close(f)
    fig(job.out("placement_check.png"))


def _residual_figure(job, resid: dict):
    """residual_power.png: band-passed power at placed particles, at picks not placed and at random positions, in the
    micrographs and in the residuals (relative to the random positions)."""
    groups = [k for k in ("placed", "missed", "random") if k in resid]
    if not groups:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plotstyle import T, themed

    @themed
    def fig(path):
        f, ax = plt.subplots(figsize=(4.4, 2.8))
        x = np.arange(len(groups))
        ax.bar(x - 0.2, [resid[g]["power_micrograph"] for g in groups], 0.4, color=T.ink3, label="micrograph")
        ax.bar(x + 0.2, [resid[g]["power_residual"] for g in groups], 0.4, color=T.series[0], label="residual")
        ax.set_xticks(x)
        ax.set_xticklabels([{"placed": "placed", "missed": "picks not placed", "random": "random"}[g] +
                            f"\n({resid[g]['n']:,})" for g in groups], fontsize=8)
        ax.set_ylabel("power / random positions")
        ax.set_title(f"band {resid['band_a'][0]:g}-{resid['band_a'][1]:g} Å", fontsize=9)
        top = max(max(resid[g]["power_micrograph"], resid[g]["power_residual"]) for g in groups)
        ax.set_ylim(0, 1.35 * top)
        ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper center")
        f.tight_layout()
        f.savefig(path, dpi=110)
        plt.close(f)
    fig(job.out("residual_power.png"))


# ------------------------------------------------------------------------------------------------ the page
def scene_of(project: Project, job) -> dict:
    j = project.job(job)
    p = scene_path(j)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{j.name} has no scene yet")
    with open(p, encoding="utf-8") as fh:
        sc = json.load(fh)
    ed = scene_path(j, "edits.json")
    if os.path.exists(ed):
        with open(ed, encoding="utf-8") as fh:
            sc["edits"] = json.load(fh)
    return sc


def instances_of(project: Project, job, unit: str) -> dict:
    j = project.job(job)
    sc = scene_of(project, j)
    from .placeseg import _inside
    p = os.path.join(project.abs(sc["data"]), "instances", f"{unit}.json")
    if not os.path.exists(p) or re.search(r"[/\\]", unit) or unit.startswith(".") \
            or not _inside(p, os.path.join(project.abs(sc["data"]), "instances")):   # (either separator; links by
        raise FileNotFoundError(f"{j.name}: no copies in {unit}")                      # real path, as seg_mesh)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


_cache_locks: dict = {}
_cache_locks_lock = threading.Lock()


def cache_lock(name: str) -> threading.Lock:
    """One lock per cached surface (by its path without the level of detail): the dashboard's threads ask for several
    levels of detail of a surface at once, and the first makes them while the others wait and read."""
    with _cache_locks_lock:
        return _cache_locks.setdefault(name, threading.Lock())


def write_cached(path: str, b: bytes) -> None:
    """A cache file written whole (a temp name of this process and thread, then renamed)."""
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(b)
    pathmap.replace(tmp, path)


def mesh_of(project: Project, job, key: str, lod: int = 0, level: float = 0.0, smooth: float = 0.0) -> bytes:
    """A type's mesh at a level of detail and level (0: the scene's level), cached in data/NNN/meshes; smooth > 0: of
    the map low-passed to that resolution (Å, lod_meshes lowpass_a: the Studio's smooth surfaces)."""
    smooth = float(smooth or 0.0)
    if not (0.0 <= smooth <= 200.0) or not math.isfinite(smooth):
        raise ValueError(f"smooth: 0 .. 200 Å, got {smooth}")
    j = project.job(job)
    sc = scene_of(project, j)
    t = next((x for x in sc["types"] if x["key"] == key), None)
    if t is None:
        raise KeyError(f"{j.name}: no type {key}")
    lvl = float(level) if level else float(t["level"])
    d = os.path.join(project.abs(sc["data"]), "meshes")
    tag = _level_tag(lvl) + (f"_s{smooth:g}".replace(".", "p") if smooth > 0 else "")
    p = os.path.join(d, f"{key}_{tag}_lod{int(lod)}.bin")
    if not os.path.exists(p):
        stem = os.path.join(d, f"{key}_{tag}")
        with cache_lock(stem):                          # (another thread making them: it waits, then reads)
            done = stem + "_lods.json"                  # (written last: how many levels of detail this level has)
            n = None
            if os.path.exists(done):
                with open(done, encoding="utf-8") as fh:
                    n = int(json.load(fh)["lods"])
            if not os.path.exists(p) and (n is None or not os.path.exists(f"{stem}_lod{n - 1}.bin")):
                lr = project.abs(t["localres"]) if t.get("localres") else None
                from .jobspec import settings_of
                ms = lod_meshes(project.abs(t["map"]), lvl, localres=lr,
                                rule=settings_of(j, PlaceMoleculesSettings).surface_rule, lowpass_a=smooth)
                os.makedirs(d, exist_ok=True)
                for i, m in enumerate(ms["lods"]):
                    write_cached(f"{stem}_lod{i}.bin", mesh_bytes(m, dict(type=key, lod=i, radius_a=ms["radius_a"], smooth_a=smooth)))
                n = len(ms["lods"])
                write_cached(done, json.dumps({"lods": n}).encode())
            if not os.path.exists(p):                   # fewer levels of detail at this level: the coarsest there is
                p = f"{stem}_lod{n - 1}.bin"
    with open(p, "rb") as fh:
        return fh.read()


def is_hex(c) -> bool:
    """A #rrggbb colour: the only form written into scene.cxc (a ChimeraX command line) and read by _hex."""
    return isinstance(c, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", c) is not None


def save_edits(project: Project, job, edits: dict, log=print) -> dict:
    """The page's levels / colours / opacities / camera / look (scene/edits.json); levels, colours and opacities (per
    type and segmentation key, 0 = hidden .. 1 = opaque; a scene without them is opaque) also go into scene.json and
    the exports are made again."""
    j = project.job(job)
    sc = scene_of(project, j)
    sc.pop("edits", None)
    keep = {k: edits[k] for k in ("levels", "colors", "camera", "look", "hidden", "color_by", "tomogram", "by_label",
                                  "opacity") if k in edits}
    for k, c in (keep.get("colors") or {}).items():
        if c and not is_hex(c):
            raise ValueError(f"colors: {k}: {c!r} is not #rrggbb")
    if isinstance(keep.get("opacity"), dict):       # 0 (hidden) .. 1 (opaque) per type / segmentation key
        keep["opacity"] = {str(k): round(opacity_of(v), 4) for k, v in keep["opacity"].items()}
    with open(scene_path(j, "edits.json.tmp"), "w", encoding="utf-8") as fh:
        json.dump(keep, fh, indent=1)
    pathmap.replace(scene_path(j, "edits.json.tmp"), scene_path(j, "edits.json"))
    changed = False
    for t in sc["types"]:
        lv = (keep.get("levels") or {}).get(t["key"])
        if lv is not None and float(lv) != float(t["level"]):
            t["level"] = float(lv)
            changed = True
        c = (keep.get("colors") or {}).get(t["key"])
        if c and c != t["color"]:
            t["color"] = c
            changed = True
    for t in list(sc["types"]) + list(sc.get("segments") or []):
        if t is not None and isinstance(keep.get("opacity"), dict) and t["key"] in keep["opacity"]:
            a = keep["opacity"][t["key"]]
            if a != opacity_of(t):
                t["opacity"] = a
                changed = True
    for g in sc.get("segments") or []:              # (a segmentation's colour, as a type's)
        c = (keep.get("colors") or {}).get(g["key"])
        if c and c != g.get("color"):
            g["color"] = c
            changed = True
    if keep.get("camera"):
        sc["camera"] = keep["camera"]
    with open(scene_path(j, "scene.json.tmp"), "w", encoding="utf-8") as fh:
        json.dump(sc, fh, indent=1)
    pathmap.replace(scene_path(j, "scene.json.tmp"), scene_path(j))
    if changed:
        reexport(project, j, sc, log=log)
    return dict(ok=True, reexported=changed)


def reexport(project: Project, job, sc: dict, log=print):
    """The exports again from scene.json (levels or colours changed on the page)."""
    from .jobspec import settings_of
    s = settings_of(job, PlaceMoleculesSettings)
    data = project.abs(sc["data"])
    insts, units = {}, {}
    for U in sc["units"]:
        with open(os.path.join(data, "instances", f"{U['name']}.json"), encoding="utf-8") as fh:
            ij = json.load(fh)
        units[U["name"]] = {k: v for k, v in U.items() if k != "counts"}
        insts[U["name"]] = {}
        for k, d in ij["types"].items():
            q = np.asarray(d["q"], np.float64).reshape(-1, 4)
            from scipy.spatial.transform import Rotation
            M = Rotation.from_quat(np.c_[q[:, 1:], q[:, :1]]).as_matrix() if len(q) else np.zeros((0, 3, 3))
            insts[U["name"]][k] = dict(xyz=np.asarray(d["xyz"], np.float64).reshape(-1, 3), M=M,
                                       uid=np.asarray(d["uid"], np.int64),
                                       score=np.array([np.nan if x is None else x for x in d["score"]], np.float64))
    meshes = {}
    for t in sc["types"]:
        meshes[t["key"]] = lod_meshes(project.abs(t["map"]), t["level"], rule=s.surface_rule)
        t["map_abs"] = project.abs(t["map"])
    from .placeseg import _inside, seg_path
    for sg in sc.get("segments") or []:             # (their surfaces: the page's meshes; the glTF had lost them)
        for un, e in (sg.get("units") or {}).items():
            n = len(e.get("lods") or [])
            for i in range(min(2, n)):              # (a link to a file outside the segments folder is not read)
                if not os.path.exists(seg_path(job, sg["key"], un, i)) or \
                        not _inside(seg_path(job, sg["key"], un, i), os.path.join(job.data_path, "segments")):
                    break
                with open(seg_path(job, sg["key"], un, i), "rb") as fh:
                    sg.setdefault("_lods", {}).setdefault(un, []).append(read_mesh_bytes(fh.read()))
    export_all(project, job, sc, units, insts, meshes, s, log=log)
    for t in sc["types"]:
        t.pop("map_abs", None)
    for sg in sc.get("segments") or []:
        sg.pop("_lods", None)

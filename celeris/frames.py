# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Map frames: where a map made in a re-centred region's frame sits on its consensus map.

A job refining or classifying a re-centring Subtract job's images at its poses (Refine3D, Class3D; Modes3D / ModeMaps
at such poses) works in the region's frame (subtract.RecentredFrame): its maps, half maps and mask hold the
region at their box centre, which is the consensus map's box centre + c (the Subtract's mask centre, A). Such a job
records the frame in its summary (`frame`: kind "region", centre_a = c, world_centre_a = where that centre lies in the
consensus map file's coordinates: its header origin + (n // 2) apix + c) and writes every map with the header origin
that puts it there (`stamp`: origin = world centre - (n // 2) apix for each file's own box and pixel size), so ChimeraX
opens it on the consensus map. Jobs made on one map (Sharpen, MaskCreate, DensityModify) are in its frame (`frame_of`
follows their input) and are stamped too; VolumeTools records the frame itself for the operations that keep it
(voltools.output_frame: not shift, flip_hand, a box cut about another point; align: its reference's). A mask is moved between frames by `move` (jobs.load_mask(frame=): the frame of the maps it
goes with; RecentredFrame.mask takes it to the consensus frame, then cuts it about the region's centre): before, a mask made on a region-frame map
was read as if it were in the consensus frame - c away from where it belongs.
"""
from __future__ import annotations

import os

import numpy as np

FOLLOWERS = {"Sharpen": "refine", "MaskCreate": "map", "DensityModify": "maps"}
SKIP = ("fsc_directional",)          # not maps of the particle (cones in Fourier space)


def frame_of(project, ref, depth: int = 4) -> dict | None:
    """The region frame (summary `frame`) of a job or of a map / mask file inside a job folder, or None (the
    consensus frame: centred on the consensus map, header origin as that map's)."""
    job = _job(project, ref)
    if job is None:
        return None
    try:
        f = (project.summary_of(job) or {}).get("frame")
    except (OSError, ValueError):
        f = None
    if isinstance(f, dict) and f.get("kind") == "region" and f.get("centre_a") is not None:
        return f
    key = FOLLOWERS.get(job.type)
    v = (job.params or {}).get(key) if key else None
    if isinstance(v, (list, tuple)):
        v = v[0] if v else None
    if depth <= 0 or v in (None, "", 0):
        return None
    from .jobinputs import parse_ref
    try:
        return frame_of(project, parse_ref(v)[0], depth - 1)
    except (KeyError, ValueError):
        return None


def _job(project, ref):
    """A job from a job reference, or the job whose folder holds this .mrc path; None for a file elsewhere."""
    from .jobinputs import parse_ref
    s = str(ref)
    if s.endswith(".mrc"):
        p = os.path.normpath(project.abs(s))
        jobs_dir = os.path.normpath(project.abs("jobs"))
        if not p.startswith(jobs_dir + os.sep):
            return None
        name = p[len(jobs_dir) + 1:].split(os.sep)[0]
        try:
            return project.job(name)
        except (KeyError, ValueError):
            try:
                return project.job(int(name.split("_")[0]))
            except (KeyError, ValueError):
                return None
    try:
        return project.job(parse_ref(ref)[0])
    except (KeyError, ValueError, TypeError):
        return None


def region(project, rf, consensus_job) -> dict:
    """A RecentredFrame's summary record: centre_a (from the consensus box centre, A), world_centre_a (in the consensus
    map file's coordinates), of (the consensus job)."""
    c = [float(x) for x in rf.c_xyz]
    o, n, a = consensus_geometry(project, consensus_job)
    w = None if n is None else [round(o[i] + (n // 2) * a + c[i], 3) for i in range(3)]
    return dict(kind="region", centre_a=[round(x, 3) for x in c], world_centre_a=w,
                of=getattr(consensus_job, "name", None))


def consensus_geometry(project, consensus_job):
    """(header origin (x, y, z A), box, pixel size) of a consensus job's map file; (0s, None, None) when there is none."""
    from .jobinputs import map_file
    path = map_file(consensus_job) if consensus_job is not None else None
    if not path:
        return (0.0, 0.0, 0.0), None, None
    import mrcfile
    with mrcfile.open(project.abs(path), permissive=True, header_only=True) as m:
        o = tuple(float(x) for x in (m.header.origin.x, m.header.origin.y, m.header.origin.z))
        return o, int(m.header.nx), float(m.voxel_size.x)


def origin_for(frame: dict, n: int, apix: float):
    """Header origin (x, y, z A) of an n^3 map at apix about the frame's centre; None without a world centre."""
    w = frame.get("world_centre_a") if frame else None
    if w is None:
        return None
    return tuple(float(w[i] - (n // 2) * apix) for i in range(3))


def stamp(job, frame: dict | None) -> int:
    """Every cubic map file of a job (its folder, maps/ and live/ included) given the header origin of the frame:
    the number of files changed. Run once a job in a region's frame has written its maps."""
    if not frame or frame.get("world_centre_a") is None:
        return 0
    import mrcfile
    k = 0
    for root, _, files in os.walk(job.path):
        for f in files:
            if not f.endswith(".mrc") or any(s in f for s in SKIP):
                continue
            p = os.path.join(root, f)
            if os.path.islink(p):
                continue
            try:
                with mrcfile.mmap(p, mode="r+", permissive=True) as m:     # (header_only in r+ drops the data)
                    nx, ny, nz = int(m.header.nx), int(m.header.ny), int(m.header.nz)
                    if not (nx == ny == nz) or nx < 2:
                        continue
                    o = origin_for(frame, nx, float(m.voxel_size.x))
                    m.header.origin.x, m.header.origin.y, m.header.origin.z = o
                    k += 1
            except (OSError, ValueError):
                continue
    return k


def after_run(project, job) -> int:
    """A finished job made on one map in a region's frame (Sharpen, MaskCreate, DensityModify): its files stamped and
    its frame recorded. 0 when it is in the consensus frame."""
    if job.type not in FOLLOWERS or job.status != "finished":
        return 0
    f = frame_of(project, job)
    if f is None:
        return 0
    s = project.summary_of(job) or {}
    if s.get("frame") != f:
        project.write_summary(job, dict(s, frame=f))
    return stamp(job, f)


def centre(frame: dict | None) -> np.ndarray:
    """The frame's centre from the consensus box centre (x, y, z A): 0 for the consensus frame."""
    return np.zeros(3) if not frame else np.asarray(frame["centre_a"], np.float64)


def move(m: np.ndarray, apix: float, src: dict | None, dst: dict | None) -> np.ndarray:
    """A mask on a grid at apix about frame src's centre, put on the same grid about frame dst's centre: its content
    shifted by centre(src) - centre(dst) (linear interpolation; exact for whole voxels). Unchanged in one frame."""
    d = (centre(src) - centre(dst)) / apix                                   # x, y, z voxels
    if np.abs(d).max() < 1e-3:
        return m
    from scipy.ndimage import shift
    out = shift(np.asarray(m, np.float32), (d[2], d[1], d[0]), order=1, mode="constant", cval=0.0)
    return np.clip(out, 0, 1, out=out)                                        # (in place: no second grid)

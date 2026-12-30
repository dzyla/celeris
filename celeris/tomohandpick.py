# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoHandPick ("Pick by hand in tomograms"): geometric models clicked on a tomogram's slices - points (a second click
gives a direction, Dynamo's dipole), spheres and ellipsoids from rim clicks, filaments from a clicked path, surfaces from
contours in several slices (Dynamo's model catalogue, Castaño-Díez et al. 2017) - and, with a `candidates` job, the
review of automatic 3D picks. Each model is fitted and kept in the job's state file; on confirm every model is sampled
into particles with pose priors (tomogeom.py) and written as a TomoPick picks table, so every consumer of 3D picks reads
it.

    hp = handpick_job(project, rec, TomoHandPickSettings(diameter_a=80))     status "waiting" (for the user)
    put_model(project, hp, dict(kind="sphere", ts="TS_01", clicks=[[x, y, z], ...]))   fitted, checked, kept
    confirm(project, hp)                                                    the picks table, status finished
    reopen(project, hp)                                                     back to waiting, until a job used it

Reviewing a candidates job (handpick_job(..., candidates=pick)): candidates(project, hp, ts) gives a series' picks with
their state (1 kept, 0 left by the threshold, -1 rejected by hand); set_threshold(project, hp, t, ts=None, clear=False)
sets the score threshold of one series or of every tomogram; set_edit(project, hp, ts, dict(off=[uid], on=[uid],
add=[[x, y, z]], seen=True)) records decisions by uid (decimal strings), so a candidates job thresholded again keeps
them (decisions on uids it no longer has are ignored and counted: state()["series"][ts]["missing"]). A spheres /
annotations TomoPick's spheres come in as sphere models (`source` = its job, sphere, score, keep), kept or
left by the same threshold unless accepted / rejected by hand, sampled again on confirm as any sphere.

State: data/jNNN_handpick.json (version, models [{id, kind, ts, clicks, dir, side, params, spacing_a, inplane,
angle_deg, twist_deg, contours, source, rejected}], series {name: {th, off, on, seen}}, threshold, next_id), written
atomically under a per-job lock. Positions in Å in the series' alignment frame (tomo_pick's convention: a
TomoReconstruct voxel (iz, iy, ix) is at ((ix - nx // 2) a, (iy - ny // 2) a, (iz - nz // 2) a + z_offset_a)).
Candidates are named by their uid as decimal strings (63-bit ids lose digits as JavaScript numbers).

Output: tomo_pick.PICK_COLUMNS + EXTRA: model (int32: the model id, -1 a reviewed candidate), model_kind (int8, KINDS),
review (int8: 1 accepted by hand or added, 0 kept or left by the threshold, -1 rejected by hand; rejected rows have
keep False). Poses as tomo_pick.sphere_poses: subtomogram frame z along the model's direction (sphere / ellipsoid /
surface normal, filament tangent, a point's direction click), particle angles (0, 90, 0), priors tilt 90 / psi 0; a
point without a direction has no pose (zeros, as a blob pick). Half sets by object (tomo_filament.filament_halves:
objects whose picks lie within diameter_a of each other share a half); an object is a model, each point of a point
model, a candidates job's own object (a filament, a model) or each candidate of none (a sphere from a spheres job is
a model: one vesicle stays in one half). The `sphere`
column holds the model id (candidates: CANDIDATE_OBJ0 + their object id in the candidates job - a filament's segments,
a model's samples stay one object -, else -(i + 1) - CANDIDATE_OBJ0; the points of a point model: -1, no object - each
point is its own, and `model` names their model).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from . import pathmap
from .jobspec import params_of, settings_of
from .project import Job, Project, logged
from .tomogeom import GeometryError

VERSION = 1
KINDS = {"candidate": 0, "point": 1, "sphere": 2, "ellipsoid": 3, "filament": 4, "surface": 5}
KIND_NAMES = {v: k for k, v in KINDS.items()}
EXTRA = ("model", "model_kind", "review")
INPLANE = ("random", "fixed", "helical")
CANDIDATE_TYPES = ("TomoPick", "TomoHandPick")      # (tomo_pick.PICK_JOB_TYPES)
CANDIDATE_OBJ0 = 10 ** 6                            # candidate i's object id: -(i + 1) - CANDIDATE_OBJ0; a candidate
                                                    # of an object k of its own job: CANDIDATE_OBJ0 + k
POINT_OBJ0 = 10 ** 12                               # half-set object of a point model's k-th particle (each click its
                                                    # own object, spec D8): -POINT_OBJ0 - (a running count)
WAITING = "click models on the tomograms (and go through the candidates), then confirm"


@dataclass
class TomoHandPickSettings:
    VERSION: ClassVar[int] = 1
    diameter_a: float = 0.0             # the particle's diameter (Å): objects whose picks come this close share a half
                                        # set; drawn as circles on the page. Needed to confirm
    spacing_a: float = 60.0             # distance between particles sampled on a model (Å): a sphere, ellipsoid or
                                        # surface about one per spacing^2, a filament one per spacing along it
    inplane: str = "random"             # the angle about each particle's direction: random | fixed (angle 0 for all) |
                                        # helical (filaments: steps of twist_deg along the curve)
    twist_deg: float = 0.0              # helical in-plane: the turn from one filament segment to the next (deg)
    seed: int = 0                       # seed of the random in-plane angles and of the surface sampler
    min_distance_a: float = 0.0         # samples of a later model closer than this to an earlier model's are dropped
                                        # (0: none dropped)
    threshold: float | None = None      # candidates: lowest score kept on every tomogram to start from (each
                                        # tomogram's own can be set on the page); empty: the candidates job's picks


# the dashboard's plain-language entry (uimeta.TYPES["TomoHandPick"])
UI = dict(
    name="Pick by hand in tomograms",
    blurb="Click particles and shapes on the tomogram's slices: points (a second click gives a direction), spheres "
          "and ellipsoids from points on their rim, filaments along a clicked path, surfaces from contours drawn in "
          "several slices. Each shape is kept and can be edited; on confirm it is sampled into particles with their "
          "direction as a pose prior. With candidates, the picks of an automatic tomogram pick are gone through too: "
          "accept, reject, add, or move the score threshold.",
    needs="A Reconstruct tomograms job, or a Denoise / Fill the missing wedge job of one (shown as it made them, "
          "when on the tomograms' grid); "
          "optionally a picking job in tomograms whose candidates you go through.",
    typical="To pick a few tomograms by hand (for training learned picking, or a data set with few particles), to "
            "place particles on membranes and filaments, or to clean up automatic 3D picks before extraction.",
    inputs={"tomograms": dict(label="Tomograms", help="The Reconstruct tomograms job to pick on, or a Denoise / "
                                                      "Fill the missing wedge job of one (its copies are shown "
                                                      "first when they are on the tomograms' grid; a copy at "
                                                      "another voxel size is not shown, and the page says so; picks "
                                                      "are positions in the tomograms)."),
            "candidates": dict(label="Candidates to review", help="Optional: a picking job in tomograms (or another "
                                                                   "hand-picking job) whose picks you go through.")},
    fields={
        "diameter_a": dict(label="Particle diameter (Å)", help="The particle's diameter: picks of different shapes "
                           "closer than this go to the same half set, and the page draws circles of this size. "
                           "Needed to confirm.", level="basic", section=""),
        "spacing_a": dict(label="Spacing (Å)", help="Distance between the particles placed on a shape: about one per "
                          "spacing squared on a sphere, ellipsoid or surface, one per spacing along a filament. Each "
                          "shape can have its own.", level="basic", section=""),
        "inplane": dict(label="In-plane angle", help="The angle about each particle's direction. Random: drawn "
                        "uniformly. Fixed: the same for all. Helical: filaments only, steps of the twist along the "
                        "filament.", level="basic", section="",
                        choices=[["random", "Random"], ["fixed", "Fixed"], ["helical", "Helical (filaments)"]]),
        "twist_deg": dict(label="Twist (°)", help="Helical in-plane angle: the turn from one filament segment to the "
                          "next.", level="advanced", section="Sampling"),
        "seed": dict(label="Random seed", help="Seed of the random in-plane angles and of the surface sampler.",
                     level="advanced", section="Sampling"),
        "min_distance_a": dict(label="Minimum distance between shapes (Å)", help="A particle of a shape closer than "
                               "this to a particle of an earlier shape is left out. 0: none left out.",
                               level="advanced", section="Sampling"),
        "threshold": dict(label="Starting score threshold", help="Candidates: keep those scoring at least this on "
                          "every tomogram when you start. Empty: the candidates job's picks as they are. You can "
                          "change it on the page.", level="basic", section=""),
    },
)


def _check_settings(s: TomoHandPickSettings):
    if s.inplane not in INPLANE:
        raise ValueError(f"inplane: one of {', '.join(INPLANE)}")
    if not s.spacing_a > 0:
        raise ValueError("spacing_a must be above 0")
    if s.diameter_a < 0 or s.min_distance_a < 0:
        raise ValueError("diameter_a and min_distance_a cannot be negative")


def handpick_job(project: Project, tomograms, s: TomoHandPickSettings, candidates=None, label: str = "") -> Job:
    """A TomoHandPick job on a TomoReconstruct job (and a candidates job): waiting for the user at once when its inputs
    are there, else queued (its run makes it wait when they are)."""
    from .tomojobs import ensure_types
    ensure_types()
    _check_settings(s)
    from .tomo_pick import copy_job_usable, tomogram_source
    rec, copy, kind = tomogram_source(project, tomograms)  # (a Denoise / TomoDewedge job: shown as it made them)
    if copy is not None:
        copy_job_usable(copy)
    if rec.type != "TomoReconstruct":
        raise ValueError(f"{rec.name} is not a Reconstruct tomograms job")
    cand = project.job(candidates) if candidates not in (None, "", 0) else None
    if cand is not None and cand.type not in CANDIDATE_TYPES:
        raise ValueError(f"{cand.name} holds no candidates in tomograms (a TomoPick or TomoHandPick job)")
    params = dict(params_of(s), tomograms=rec.id, candidates=cand.id if cand is not None else None)
    if copy is not None:                             # the page shows these copies (tomoview._denoised)
        params.update(tomogram=kind, tomogram_job=copy.id, tomograms_input=copy.id)     # (jobspec.input_refs)
    j = project.new_job("TomoHandPick", params, [rec] + ([cand] if cand is not None else [])
                        + ([copy] if copy is not None else []),
                        label or (f"of{cand.id:03d}" if cand is not None else "hand")
                        + {None: "", "denoised": "_dn", "wedge_filled": "_dw"}[kind])
    if rec.status == "finished" and (cand is None or cand.status == "finished") and \
            (copy is None or copy.status == "finished"):
        project.set_status(j, "waiting", dict(waiting=WAITING, **_copy_warnings(project, project.job(j.id), {})))
    return project.job(j.id)


def _copy_warnings(project: Project, job, summary: dict) -> dict:
    """{warnings: [...]} when the copies this job was made on are not on the tomograms' grid (the page then shows the
    reconstructed tomograms: tomoview.other_grid_note), else {}."""
    if not job.params.get("tomogram_job"):
        return {}
    from .tomoview import tomograms
    notes = []
    for name, t in tomograms(project, job).items():
        notes += [f"{name}: {n}" for n in t.get("copy_notes") or []]
    if not notes:
        return {}
    more = f" (and {len(notes) - 1} more series)" if len(notes) > 1 else ""
    old = [w for w in summary.get("warnings") or [] if "Å/voxel: showing the reconstructed" not in w]
    return dict(warnings=old + [notes[0] + more])


# ------------------------------------------------------------------------------------------- the state file
_locks: dict = {}
_glock = threading.Lock()


def _lock(job: Job) -> threading.RLock:
    with _glock:
        return _locks.setdefault(job.path, threading.RLock())


def _empty(job: Job) -> dict:
    return {"version": VERSION, "models": [], "series": {},
            "threshold": settings_of(job, TomoHandPickSettings).threshold, "next_id": 1}


def load_state(job: Job) -> dict:
    p = job.find("handpick.json")
    if p is None:
        return _empty(job)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _save_state(job: Job, st: dict):
    p = job.out("handpick.json")
    tmp = f"{p}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh)
    pathmap.replace(tmp, p)


def editable(job: Job):
    if job.status != "waiting":
        raise ValueError(f"{job.name} is {job.status}: open it again to change the picks")


# ------------------------------------------------------------------------------------------- tomograms
def tomo_info(project: Project, tomograms) -> dict:
    """{series name: dict(index, apix, shape (nz, ny, nx), origin_a (x, y, z) Å of voxel (0, 0, 0))} of the series of
    a TomoReconstruct job that have a tomogram."""
    from .tomo_io import TiltSeriesSet
    out = {}
    for i, ser in enumerate(TiltSeriesSet.load(project, tomograms).series):
        t = ser.get("tomogram")
        if not t:
            continue
        nz, ny, nx = (int(v) for v in t["shape"])
        a = float(t["apix"])
        out[ser["name"]] = dict(index=i, apix=a, shape=[nz, ny, nx],
                                origin_a=[-(nx // 2) * a, -(ny // 2) * a, -(nz // 2) * a + float(t.get("z_offset_a") or 0)])
    return out


def inside(info: dict, X: np.ndarray) -> np.ndarray:
    """Points (n, 3) Å inside the tomogram's voxels (their outer faces)."""
    X = np.asarray(X, float).reshape(-1, 3)
    a = info["apix"]
    o = np.asarray(info["origin_a"], float)
    n = np.asarray(info["shape"][::-1], float)               # (nx, ny, nz)
    return np.all((X >= o - a / 2) & (X <= o + (n - 0.5) * a), axis=1)


# ------------------------------------------------------------------------------------------- models
def _pts(v, what: str, n_min: int = 1) -> list:
    try:
        P = np.asarray(v, float).reshape(-1, 3)
    except (TypeError, ValueError):
        raise ValueError(f"{what}: a list of [x, y, z] points (Å)") from None
    if len(P) < n_min or not np.isfinite(P).all():
        raise ValueError(f"{what}: at least {n_min} finite [x, y, z] point{'s' if n_min > 1 else ''}")
    return np.round(P, 3).tolist()


def _job_inplane(s: TomoHandPickSettings, kind: str) -> str:
    """The job's in-plane setting for a model of this kind: helical is for filaments, so other kinds take random (as the
    spheres of a spheres candidates job do)."""
    return "random" if s.inplane == "helical" and kind != "filament" else s.inplane


def _clean(model: dict, s: TomoHandPickSettings, infos: dict) -> dict:
    """A model as stored: kind, series, points checked; spacing / in-plane from the job's settings when not given."""
    kind = model.get("kind")
    if kind not in KINDS or kind == "candidate":
        raise ValueError(f"model kind: one of {', '.join(k for k in KINDS if k != 'candidate')}, not {kind!r}")
    ts = model.get("ts")
    if ts not in infos:
        raise ValueError(f"no tomogram of series {ts!r} in this job's tomograms")
    # no clicks: a surface (its contours), or a sphere given by its centre and radius (one from a spheres job)
    bare = kind == "surface" or (kind == "sphere" and not model.get("clicks"))
    m = dict(kind=kind, ts=ts, clicks=_pts(model.get("clicks") or [], "clicks") if not bare else [],
             dir=None, side=None, params={}, spacing_a=float(model.get("spacing_a") or s.spacing_a),
             inplane=str(model.get("inplane") or _job_inplane(s, kind)), angle_deg=float(model.get("angle_deg") or 0.0),
             twist_deg=float(model["twist_deg"] if model.get("twist_deg") is not None else s.twist_deg),
             contours=[], source=model.get("source"), rejected=bool(model.get("rejected")),
             accepted=bool(model.get("accepted")) and not model.get("rejected"))
    if model.get("id") is not None:
        m["id"] = int(model["id"])
    if model.get("key"):                     # the page's own name for a new model: a save sent twice makes it once
        k = str(model["key"])
        if len(k) > 64 or not re.fullmatch(r"[A-Za-z0-9_.:-]+", k):
            raise ValueError("key: up to 64 letters, digits or _ . : -")
        m["key"] = k
    if m["inplane"] not in INPLANE:
        raise ValueError(f"inplane: one of {', '.join(INPLANE)}")
    if m["inplane"] == "helical" and kind != "filament":
        raise ValueError("helical in-plane angles are for filaments")
    if not m["spacing_a"] > 0:
        raise ValueError("spacing_a must be above 0")
    if kind == "point" and model.get("dir") is not None:
        d = list(model["dir"])
        if len(d) != len(m["clicks"]):
            raise ValueError("dir: one direction click (or null) per point")
        m["dir"] = [None if q is None else _pts(q, "dir")[0] for q in d]
    if model.get("side") is not None:
        m["side"] = _pts(model["side"], "side")[0]
    if kind == "surface":
        cs = []
        for c in model.get("contours") or []:
            axis = c.get("axis")
            if axis not in ("x", "y", "z"):
                raise ValueError("contour axis: x, y or z (the slices' orientation)")
            cs.append(dict(axis=axis, at=float(c.get("at", 0.0)), closed=bool(c.get("closed")),
                           pts=_pts(c.get("pts") or [], "contour points")))
        m["contours"] = cs
    return m


def fit_model(m: dict) -> dict:
    """The model's fitted parameters (GeometryError when its points cannot define it)."""
    from . import tomogeom as tg
    k = m["kind"]
    if k == "sphere":
        if len(m["clicks"]) < 4:
            raise GeometryError("a sphere needs at least 4 rim points (more fit better)")
        f = tg.fit_sphere(m["clicks"])
        return dict(centre=np.round(f["centre"], 3).tolist(), radius=round(float(f["radius"]), 3),
                    rms_a=round(f["rms_a"], 3), planar=bool(f["planar"]))
    if k == "ellipsoid":
        f = tg.fit_ellipsoid(m["clicks"])
        return dict(centre=np.round(f["centre"], 3).tolist(), radii=np.round(f["radii"], 3).tolist(),
                    axes=np.asarray(f["axes"]).tolist(), rms_a=round(f["rms_a"], 3), aligned=bool(f["aligned"]))
    if k == "filament":
        X = tg.curve3d(m["clicks"], max(1.0, m["spacing_a"] / 4))
        return dict(length_a=round(float(np.sum(np.linalg.norm(np.diff(X, axis=0), axis=1))), 2))
    if k == "surface":
        if m.get("side") is None:
            raise GeometryError("a surface needs its side: click a point on the side the particles sit on")
        V, T = tg.contour_mesh(m["contours"])
        area = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum() / 2
        return dict(area_a2=round(float(area), 1))
    return {}


def _no_pose(n: int) -> tuple:
    return np.zeros((n, 3), np.float32), np.zeros((n, 3)), np.zeros((n, 2))


def sample_model(model: dict, tomo_info: dict, seed: int) -> dict:
    """Particles of a fitted model: X (n, 3) Å, normals (n, 3) (each particle's direction; zeros: none), angles (n, 3)
    (RELION subtomogram angles), part (n, 3) particle angles, prior (n, 2) (tilt, psi). Samples outside the tomogram
    are kept and counted (outside), as TomoPick's spheres / annotations modes keep them at margin_a 0: Extract tilt
    stacks' own edge rule decides which it can cut (dropping them here left out particles it could cut).
    tomo_info: the series' (tomo_info()[name]), or the whole dict."""
    from . import tomogeom as tg
    from .tomo_pick import fibonacci_sphere, n_on_sphere
    info = tomo_info if "origin_a" in tomo_info else tomo_info[model["ts"]]
    rng = np.random.default_rng([int(seed), int(model.get("id", 0))])
    k, sp = model["kind"], float(model["spacing_a"])
    p = model.get("params") or {}

    def angles(z, ref=None):
        a = tg.inplane_angles(len(z), model.get("inplane", "random"), rng, model.get("angle_deg", 0.0),
                              model.get("twist_deg", 0.0))
        return tg.oriented_poses(z, a, ref)

    if k == "point":
        X = np.asarray(model["clicks"], float).reshape(-1, 3)
        N = np.zeros_like(X)
        for i, d in enumerate(model.get("dir") or [None] * len(X)):
            if d is not None:
                v = np.asarray(d, float) - X[i]
                if np.linalg.norm(v) > 1e-6:
                    N[i] = v / np.linalg.norm(v)
        has = np.linalg.norm(N, axis=1) > 0
        sub = np.zeros((len(X), 3), np.float32)
        if has.any():
            sub[has] = angles(N[has])
        part = np.where(has[:, None], [0.0, 90.0, 0.0], 0.0)
        prior = np.where(has[:, None], [90.0, 0.0], 0.0)
    else:
        if k == "sphere":
            n = n_on_sphere(float(p["radius"]), sp)
            N = fibonacci_sphere(n)
            X = N * float(p["radius"]) + np.asarray(p["centre"], float)
            sub = angles(N)
        elif k == "ellipsoid":
            V, T, Nv = tg.ellipsoid_mesh(dict(centre=p["centre"], radii=p["radii"], axes=p["axes"]))
            X, N = tg.sample_mesh(V, T, Nv, sp, rng)
            sub = angles(N)
        elif k == "surface":
            V, T = tg.contour_mesh(model["contours"])
            Nv = tg.orient_normals(V, T, model.get("side"))
            X, N = tg.sample_mesh(V, T, Nv, sp, rng)
            sub = angles(N)
        elif k == "filament":
            g = tg.segments3d(model["clicks"], sp)
            X, N = g["X"], g["z_dirs"]
            ref = tg.rmf(X, N) if model.get("inplane") in ("fixed", "helical") else None
            sub = angles(N, ref)
        else:
            raise ValueError(f"model kind {k!r} has no samples")
        part = np.tile([0.0, 90.0, 0.0], (len(X), 1))
        prior = np.tile([90.0, 0.0], (len(X), 1))
    ok = inside(info, X)
    return dict(X=np.asarray(X, float), normals=np.asarray(N, float), angles=np.asarray(sub, np.float32),
                part=np.asarray(part, float), prior=np.asarray(prior, float), outside=int((~ok).sum()))


def job_seed(job: Job) -> int:
    return int(settings_of(job, TomoHandPickSettings).seed)


def samples_json(smp: dict) -> dict:
    return dict(X=np.round(smp["X"], 2).tolist(), normals=np.round(smp["normals"], 4).tolist(),
                angles=np.round(smp["angles"], 3).tolist(), outside=smp["outside"])


def _sphere_params(p) -> dict | None:
    """A sphere's centre and radius as given (a candidates job's sphere, moved or resized without rim clicks), or
    None."""
    try:
        c = np.asarray((p or {}).get("centre"), float).reshape(3)
        r = float((p or {}).get("radius"))
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(c).all() and np.isfinite(r) and r > 0):
        return None
    return dict(centre=np.round(c, 3).tolist(), radius=round(r, 3))


def put_model(project: Project, job, model: dict) -> dict:
    """A new model (no id) or a model replaced (its id): checked, fitted, saved; returned with its samples {X, normals,
    angles, outside}. A new model with a `key` the job already holds replaces that model (a page's save sent again). A model that cannot be fitted raises (GeometryError, a ValueError) and changes nothing."""
    job = project.job(job)
    editable(job)
    s = settings_of(job, TomoHandPickSettings)
    infos = tomo_info(project, job.params["tomograms"])
    m = _clean(model or {}, s, infos)
    _ensure_spheres(project, job)
    with _lock(job):
        st = load_state(job)
        old = None
        if "id" not in m and m.get("key"):      # (a new model's save again - its first answer lost, or a page's last
            same = [x["id"] for x in st["models"] if x.get("key") == m["key"] and x.get("ts") == m.get("ts")]     # saves sent as it closed)
            if same:
                m["id"] = same[0]
        if "id" in m:
            at = [i for i, x in enumerate(st["models"]) if x["id"] == m["id"]]
            if not at:
                raise ValueError(f"no model {m['id']} in {job.name}")
            old = st["models"][at[0]]
            if m.get("source") is None:
                m["source"] = old.get("source")
        else:
            m["id"] = int(st.get("next_id", 1))
            at = []
        given = _sphere_params((model or {}).get("params") or (old or {}).get("params")) \
            if m["kind"] == "sphere" and not m["clicks"] else None
        m["params"] = given if given is not None else fit_model(m)   # (a sphere without rim clicks: as it was)
        smp = sample_model(m, infos[m["ts"]], job_seed(job))
        m = {"id": m.pop("id"), **m}
        if at:
            st["models"][at[0]] = m
        else:
            st["models"].append(m)
        st["next_id"] = max(int(st.get("next_id", 1)), m["id"] + 1)
        st["t_edit"] = time.time()
        _save_state(job, st)
    return dict(m, samples=samples_json(smp))


def delete_model(project: Project, job, model_id: int) -> dict:
    """A model taken out; returns the state."""
    job = project.job(job)
    editable(job)
    with _lock(job):
        st = load_state(job)
        keep = [m for m in st["models"] if m["id"] != int(model_id)]
        if len(keep) == len(st["models"]):
            raise ValueError(f"no model {model_id} in {job.name}")
        st["models"] = keep
        st["t_edit"] = time.time()
        _save_state(job, st)
    return state(project, job)


def state(project: Project, job, ts: str | None = None) -> dict:
    """The state file's content, each model with its sample count (n_samples, outside ones included) and how many of
    them lie outside the tomogram (outside). ts: only that series' models are sampled, each with its samples
    (samples_json) too - the one sampling the page's series view needs."""
    job = project.job(job)
    _ensure_spheres(project, job)
    st = load_state(job)
    infos = tomo_info(project, job.params["tomograms"])
    seed = job_seed(job)
    for m in st["models"]:
        if ts is not None and m["ts"] != ts:
            continue
        try:
            smp = sample_model(m, infos[m["ts"]], seed)
            m["n_samples"], m["outside"] = int(len(smp["X"])), smp["outside"]
            if ts is not None:
                m["samples"] = samples_json(smp)
        except (KeyError, ValueError) as e:            # (a series gone from the tomograms job)
            m["n_samples"], m["outside"], m["error"] = 0, 0, str(e)
    cj = _candidates_job(project, job)
    if cj is not None and not _sphere_input(cj) and any(x.get("off") or x.get("on") for x in st["series"].values()):
        tables = _input_candidates(project, cj)
        for name, sst in st["series"].items():
            have = set(np.asarray((tables.get(name) or {}).get("uid", []), np.int64).tolist())
            sst["missing"] = sum(int(u) not in have for u in (sst.get("off") or []) + (sst.get("on") or []))
    return dict(st, job=job.name, status=job.status)


# ------------------------------------------------------------------------------------------- reviewing candidates
def _candidates_job(project: Project, job: Job) -> Job | None:
    ref = job.params.get("candidates")
    return project.job(ref) if ref not in (None, "", 0) else None


def _sphere_input(cj: Job | None) -> bool:
    """A spheres / annotations TomoPick: its candidates are spheres (spec D9), reviewed as sphere models."""
    return cj is not None and cj.type == "TomoPick" and cj.params.get("mode") in ("spheres", "annotations")


def _input_candidates(project: Project, cj: Job) -> dict:
    """{series name: columns} of a candidates job's picks, every row (its own keep as it is now)."""
    from .tomo_io import TiltSeriesSet
    from .tomo_pick import load_picks
    names = [x["name"] for x in TiltSeriesSet.load(project, cj).series]
    return {names[t]: {k: np.asarray(v) for k, v in c.items()}
            for t, c in load_picks(project, cj, keep_only=False).items()}


def _ensure_spheres(project: Project, job: Job):
    """The spheres of a spheres / annotations candidates job, one sphere model each (with `source`: job, sphere index
    in its series, score, the job's own keep), made once when that job has finished: reviewed as vesicles, not as the
    points on them. Radius = the sphere's + the job's radius_offset_a, spacing = the job's, so the samples are the
    job's particles."""
    from .tomo_io import TiltSeriesSet
    from .tomo_pick import load_spheres
    cj = _candidates_job(project, job)
    if not _sphere_input(cj) or cj.status != "finished" or load_state(job).get("spheres_from") == cj.name:
        return
    s = settings_of(job, TomoHandPickSettings)
    infos = tomo_info(project, job.params["tomograms"])
    names = [x["name"] for x in TiltSeriesSet.load(project, cj).series]
    off = float(cj.params.get("radius_offset_a") or 0.0)
    sp = float(cj.params.get("spacing_a") or s.spacing_a)
    with _lock(job):
        st = load_state(job)
        if st.get("spheres_from") == cj.name:
            return
        nid = int(st.get("next_id", 1))
        for t, c in sorted(load_spheres(project, cj).items()):
            name = names[t]
            if name not in infos:
                continue
            for i in range(len(c["radius_a"])):
                st["models"].append(dict(
                    id=nid, kind="sphere", ts=name, clicks=[], dir=None, side=None,
                    params=dict(centre=[round(float(c[k][i]), 3) for k in ("x_a", "y_a", "z_a")],
                                radius=round(float(c["radius_a"][i]) + off, 3)),
                    spacing_a=sp, inplane=_job_inplane(s, "sphere"), angle_deg=0.0,
                    twist_deg=0.0, contours=[], rejected=False, accepted=False,
                    source=dict(job=cj.name, sphere=i, score=float(c["score"][i]), keep0=bool(c["keep"][i]))))
                nid += 1
        st["next_id"] = nid
        st["spheres_from"] = cj.name
        _save_state(job, st)


def _series(st: dict, ts: str) -> dict:
    sst = st.setdefault("series", {}).setdefault(ts, {})
    for k, v in (("th", None), ("off", []), ("on", []), ("seen", False)):
        sst.setdefault(k, v)
    return sst


def series_threshold(st: dict, ts: str):
    """The score threshold of a series: its own, else the job's for every tomogram, else None (the input's own keep)."""
    t = (st.get("series", {}).get(ts) or {}).get("th")
    return t if t is not None else st.get("threshold")


def _uids(v) -> np.ndarray:
    try:
        return np.asarray([int(str(u)) for u in v or []], np.int64)
    except (TypeError, ValueError):
        raise ValueError("candidates are named by their uid (decimal strings)") from None


def kept(cands: dict, threshold, edit: dict) -> tuple:
    """(keep bool, review int8) of a series' candidates (uid, score, keep: the input's own): the threshold (None: the
    input's keep), then the hand decisions by uid - edit's on (accepted: keep, review 1) and off (rejected: not kept,
    review -1); review 0 = as the threshold left it."""
    uid = np.asarray(cands["uid"], np.int64)
    keep = (np.asarray(cands["keep"] if "keep" in cands else cands["keep0"], bool).copy() if threshold is None
            else np.asarray(cands["score"], np.float64) >= float(threshold))
    review = np.zeros(len(uid), np.int8)
    on, off = np.isin(uid, _uids((edit or {}).get("on"))), np.isin(uid, _uids((edit or {}).get("off")))
    keep[on], review[on] = True, 1
    keep[off], review[off] = False, -1
    return keep, review


def model_review(m: dict, threshold) -> tuple:
    """(keep, review) of a model: a hand-made one is kept unless rejected (review 1 / -1); a sphere from a spheres
    candidates job as a candidate - rejected -1, accepted 1, else its score against the threshold (None: the job's
    own keep), review 0."""
    if m.get("rejected"):
        return False, -1
    src = m.get("source")
    if not src or m.get("accepted"):
        return True, 1
    keep = bool(src.get("keep0", True)) if threshold is None else float(src.get("score", np.nan)) >= float(threshold)
    return keep, 0


def candidates(project: Project, job, ts: str) -> dict:
    """The candidates of one series for the page: uid (decimal strings), X (Å), score, keep0 (the input's own keep),
    state (1 kept - by the threshold or by hand -, 0 left by the threshold, -1 rejected by hand), axis (Ms Mp e_z);
    the series' decisions (edits), its threshold and the job's, counts, missing (decisions naming uids no longer in
    the input). A spheres / annotations input gives its spheres instead (spheres: the sphere models with keep and
    state); source: the candidates job (None: no candidates)."""
    from .tomo_pick import matrices
    job = project.job(job)
    _ensure_spheres(project, job)
    st = load_state(job)
    sst = _series({"series": {ts: dict((st.get("series") or {}).get(ts) or {})}}, ts)      # (a copy, defaults filled)
    th = series_threshold(st, ts)
    out = dict(ts=ts, source=None, kind=None, uid=[], X=[], score=[], keep0=[], state=[], axis=[], spheres=[],
               threshold=th, th=sst["th"], threshold_all=st.get("threshold"), edits=sst, missing=0,
               counts=dict(accepted=0, rejected=0, candidate=0))
    cj = _candidates_job(project, job)
    if cj is None:
        return out
    out["source"] = cj.name
    if _sphere_input(cj):
        out["kind"] = "spheres"
        for m in st["models"]:
            if m["ts"] == ts and m.get("source"):
                k, r = model_review(m, th)
                out["spheres"].append(dict(id=m["id"], keep=k, state=-1 if r == -1 else int(k),
                                           score=m["source"].get("score"), sphere=m["source"].get("sphere")))
        stt = [x["state"] for x in out["spheres"]]
    else:
        out["kind"] = "points"
        c = _input_candidates(project, cj).get(ts)
        if c is None:
            c = dict(uid=np.zeros(0, np.int64), x_a=np.zeros(0), y_a=np.zeros(0), z_a=np.zeros(0), score=np.zeros(0),
                     keep=np.zeros(0, bool))
        keep, rev = kept(c, th, sst)
        state = np.where(rev == -1, -1, keep.astype(int))
        uid = np.asarray(c["uid"], np.int64)
        n = len(uid)
        if n and all(k in c for k in ("rot", "tilt", "psi", "sub_rot")):
            M = (matrices(np.c_[c["sub_rot"], c["sub_tilt"], c["sub_psi"]])
                 @ matrices(np.c_[c["rot"], c["tilt"], c["psi"]]))
            axis = np.round(M[:, :, 2], 3).tolist()
        else:
            axis = [[0.0, 0.0, 1.0]] * n
        sc = np.asarray(c["score"], np.float64)
        have = set(uid.tolist())
        out.update(uid=[str(int(u)) for u in uid], X=np.round(np.c_[c["x_a"], c["y_a"], c["z_a"]], 2).tolist(),
                   score=[float(x) if np.isfinite(x) else None for x in sc],
                   keep0=np.asarray(c["keep"], bool).tolist(), state=state.tolist(), axis=axis,
                   missing=sum(int(u) not in have for u in sst["off"] + sst["on"]))
        stt = out["state"]
    out["counts"] = dict(accepted=sum(1 for x in stt if x == 1), rejected=sum(1 for x in stt if x == -1),
                         candidate=sum(1 for x in stt if x == 0))
    return out


def set_edit(project: Project, job, ts: str, edit: dict) -> dict:
    """A series' candidate decisions changed: off (rejected) / on (accepted) = uids (decimal strings) set to that
    decision (taken from the other list), reset = uids back to the threshold's, add = [x, y, z] Å points (a new point
    model), seen = the series looked at. Returns {candidates (as candidates()), edits, added: [the point model]}."""
    job = project.job(job)
    editable(job)
    if ts not in tomo_info(project, job.params["tomograms"]):
        raise ValueError(f"no tomogram of series {ts!r} in this job's tomograms")
    edit = edit or {}
    off, on, reset = ([str(int(u)) for u in _uids(edit.get(k))] for k in ("off", "on", "reset"))
    if set(off) & set(on):
        raise ValueError("a candidate cannot be both accepted and rejected")
    added = []
    if edit.get("add"):
        added.append(put_model(project, job, dict(kind="point", ts=ts, clicks=edit["add"])))
    with _lock(job):
        st = load_state(job)
        sst = _series(st, ts)
        for u in set(off) | set(on) | set(reset):
            sst["off"] = [x for x in sst["off"] if x != u]
            sst["on"] = [x for x in sst["on"] if x != u]
        sst["off"] += off
        sst["on"] += on
        if "seen" in edit:
            sst["seen"] = bool(edit["seen"])
        st["t_edit"] = time.time()
        _save_state(job, st)
    cd = candidates(project, job, ts)
    return dict(candidates=cd, edits=cd["edits"], added=added)


def set_threshold(project: Project, job, threshold, ts: str | None = None, clear: bool = False) -> dict:
    """The candidates' score threshold: of one series (ts; None removes the series' own), or of every tomogram (ts
    None; a series' own still overrides it - clear removes every series' own too, so "Apply to all" sets it
    everywhere and threshold None + clear goes back to the input's own keep). Returns {threshold, series {name: th}}."""
    job = project.job(job)
    editable(job)
    t = None if threshold in (None, "") else float(threshold)
    if t is not None and not np.isfinite(t):
        raise ValueError("threshold: a finite number (or empty)")
    if ts is not None and ts not in tomo_info(project, job.params["tomograms"]):
        raise ValueError(f"no tomogram of series {ts!r} in this job's tomograms")
    with _lock(job):
        st = load_state(job)
        if ts is None:
            st["threshold"] = t
            if clear:
                for name in list(st.get("series", {})):
                    _series(st, name)["th"] = None
        else:
            _series(st, ts)["th"] = None if clear else t
        st["t_edit"] = time.time()
        _save_state(job, st)
    return dict(threshold=st["threshold"], series={n: x.get("th") for n, x in st.get("series", {}).items()})


# ------------------------------------------------------------------------------------------- the job
def _candidate_tables(project: Project, job: Job, st: dict) -> dict:
    """{series name: columns} of the candidates job's picks with this review's keep and review columns (none for a
    spheres input: its spheres are models)."""
    cj = _candidates_job(project, job)
    if cj is None or _sphere_input(cj):
        return {}
    out = {}
    for name, c in _input_candidates(project, cj).items():
        n = len(c["x_a"])
        keep, review = kept(c, series_threshold(st, name), (st.get("series") or {}).get(name) or {})
        # a candidate of an object of its own job (a filament's segment, a sample of a sphere / surface / filament
        # model of a TomoHandPick: sphere >= 0 there) stays in that object - CANDIDATE_OBJ0 + its id, apart from this
        # job's model ids; a candidate of no object is its own. (Every candidate its own object split a filament's
        # segments between the half sets wherever they lay further apart than the diameter, and the filament ids a
        # helical refinement votes the polarity by were lost.)
        own = np.asarray(c["sphere"], np.int64) if "sphere" in c else np.full(n, -1, np.int64)
        obj = np.where(own >= 0, CANDIDATE_OBJ0 + own, -(np.arange(n, dtype=np.int64) + 1) - CANDIDATE_OBJ0)
        c.update(keep=keep, review=review, model=np.full(n, -1, np.int32),
                 model_kind=np.full(n, KINDS["candidate"], np.int8), sphere=obj.astype(np.int32))
        c["_obj"] = obj
        out[name] = c
    return out


@logged
def _finish(project: Project, job, log=print) -> dict:
    """Not confirmed yet: wait for the user. Confirmed: every model sampled, the candidates reviewed, written as the
    picks table; the job finishes."""
    from scipy.spatial import cKDTree
    from .tomo_filament import filament_halves
    from .tomo_io import TiltSeriesSet
    from .tomo_pick import PICK_COLUMNS, picks_table, relion_warn, save_picks
    job = project.job(job)
    _ensure_spheres(project, job)
    if not job.params.get("confirmed"):
        summ = project.summary_of(job) or {}
        project.set_status(job, "waiting", dict(summ, waiting=WAITING, **_copy_warnings(project, job, summ)))
        log(f"[{job.name}] waiting for you: {WAITING}")
        return project.summary_of(job)
    s = settings_of(job, TomoHandPickSettings)
    if not s.diameter_a > 0:
        raise ValueError("set the particle diameter (diameter_a) before confirming: it keeps neighbouring objects in "
                         "one half set")
    st = load_state(job)
    src = TiltSeriesSet.load(project, job.params["tomograms"])
    infos = tomo_info(project, job.params["tomograms"])
    parts: dict = {name: [] for name in infos}
    for name, c in _candidate_tables(project, job, st).items():
        if name in parts:
            parts[name].append(c)
    n_cand = sum(len(c[0]["x_a"]) for c in parts.values() if c)
    cand_kept = sum(int(np.sum(c[0]["keep"])) for c in parts.values() if c)
    cand_rej = sum(int(np.sum(c[0]["review"] == -1)) for c in parts.values() if c)
    outside, near, kinds, n_pt, sph_n, sph_kept, sph_rej = 0, 0, {}, 0, 0, 0, 0
    placed: dict = {}
    for m in sorted(st["models"], key=lambda m: m["id"]):
        name = m["ts"]
        if name not in infos:
            log(f"[{job.name}] model {m['id']}: no tomogram of {name} in the tomograms job: left out")
            continue
        smp = sample_model(m, infos[name], s.seed)
        keep_m, rev_m = model_review(m, series_threshold(st, name))
        rej = not keep_m                               # (written with keep False: neither counted nor in anyone's way)
        if m.get("source"):                            # (a sphere of a spheres candidates job: a candidate)
            sph_n += 1
            sph_kept += int(keep_m)
            sph_rej += int(rev_m == -1)
        X = smp["X"]
        if s.min_distance_a > 0 and len(X) and placed.get(name) and not rej:
            d, _ = cKDTree(np.vstack(placed[name])).query(X)
            k = d >= s.min_distance_a
            near += int((~k).sum())
            X, smp = X[k], {key: (v[k] if isinstance(v, np.ndarray) else v) for key, v in smp.items()}
        outside += 0 if rej else int((~inside(infos[name], X)).sum())   # (of the samples written, after min_distance)
        if not len(X):
            continue
        if not rej:
            placed.setdefault(name, []).append(X)
            kinds[m["kind"]] = kinds.get(m["kind"], 0) + 1
        n = len(X)
        top = max([1.0] + [float(np.nanmax(c["score"])) for c in parts[name]
                           if len(c["score"]) and np.isfinite(c["score"]).any()])
        if m.get("source") and np.isfinite(float(m["source"].get("score", np.nan))):
            top = float(m["source"]["score"])          # (a sphere of a spheres job: its own score)
        cols = picks_table(name, X, np.full(n, top), smp["angles"], smp["part"], smp["prior"],
                           np.full(n, m["id"], np.int32), salt=f"hand{m['id']}")
        if m["kind"] == "point":                       # every point its own object (still joined by the diameter)
            cols["_obj"] = -POINT_OBJ0 - (n_pt + np.arange(n, dtype=np.int64))
            n_pt += n
            # no object id in the table (`model` names the model): with the model id here every later job read the
            # points of one model as one object, and a refinement of points split between the half sets warned that
            # an object lies in both (tomo_refine.objects_in_both_halves)
            cols["sphere"] = np.full(n, -1, np.int32)
        else:
            cols["_obj"] = np.full(n, m["id"], np.int64)
        cols.update(keep=np.full(n, not rej), model=np.full(n, m["id"], np.int32),
                    model_kind=np.full(n, KINDS[m["kind"]], np.int8), review=np.full(n, rev_m, np.int8))
        parts[name].append(cols)
    tables = {}
    half_tot = [0.0, 0.0]                              # the halves' sizes over the tomograms so far (the job's balance)
    objs = {}
    for name, ps in parts.items():
        if not ps:
            continue
        cols = {c: np.concatenate([np.asarray(p[c]) for p in ps]) for c in PICK_COLUMNS + EXTRA}
        obj = np.concatenate([p["_obj"] for p in ps])
        keep = np.asarray(cols["keep"], bool)
        sub = np.zeros(len(keep), np.int8)
        if keep.any():
            Xk = np.c_[cols["x_a"], cols["y_a"], cols["z_a"]][keep]
            sub[keep] = filament_halves(Xk, obj[keep], link_a=s.diameter_a, start=half_tot)
        cols["subset"] = sub
        tables[infos[name]["index"]] = cols
        objs[infos[name]["index"]] = obj
    from .tomo_filament import balance_tables     # (one model holds most picks: whole objects cannot balance the halves)
    half_cuts = balance_tables(tables, s.diameter_a, names={v["index"]: k for k, v in infos.items()}, obj=objs,
                               log=lambda m: log(f"[{job.name}] {m}"))
    picks = int(sum(int(np.sum(c["keep"])) for c in tables.values()))
    if picks == 0:
        raise ValueError(f"{job.name}: nothing to write - no model has particles and no candidate "
                         "is kept")
    relion_notes = save_picks(project, job, src, tables, extra=EXTRA)
    n_cand, cand_kept, cand_rej = n_cand + sph_n, cand_kept + sph_kept, cand_rej + sph_rej
    summ = dict(picks=picks, models=kinds, outside=outside, too_close=near, candidates=n_cand,
                candidates_kept=cand_kept, candidates_rejected=cand_rej,
                series=sum(1 for c in tables.values() if np.any(c["keep"])), diameter_a=s.diameter_a,
                spacing_a=s.spacing_a)
    if half_cuts:
        summ["objects_cut_for_halves"] = half_cuts
    if job.params.get("candidates"):
        summ["source"] = project.job(job.params["candidates"]).name
    log(f"[{job.name}] {picks:,} picks on {summ['series']} tomogram(s): "
        + ", ".join(f"{n} {k}" for k, n in kinds.items())
        + (f"; candidate{' sphere' if sph_n else ''}s {cand_kept:,} kept of {n_cand:,} ({cand_rej:,} rejected by hand)"
           if n_cand else "")
        + (f"; {outside:,} samples outside the tomograms" if outside else "")
        + (f"; {near:,} closer than {s.min_distance_a:g} Å to an earlier model's" if near else ""))
    relion_warn(job, relion_notes, summ, log)
    project.set_status(job, "finished", summ)
    return summ


def confirm(project: Project, job) -> dict:
    """The picking is done: the picks table is written and the job finishes (jobs queued on it can run)."""
    job = project.job(job)
    if job.status != "waiting":
        raise ValueError(f"{job.name} is {job.status}, not waiting for picks")
    if not settings_of(job, TomoHandPickSettings).diameter_a > 0:
        raise ValueError("set the particle diameter (diameter_a) before confirming: it keeps neighbouring objects in "
                         "one half set")
    project.update_params(job, confirmed=True)
    try:
        out = _finish(project, job)
    except BaseException:
        project.update_params(job, confirmed=False)
        raise
    from . import audit
    audit.record(project, "picks.tomo_review_confirmed", job,
                 **{k: out.get(k) for k in ("picks", "models", "candidates_kept", "candidates_rejected") if k in out})
    return out


def reopen(project: Project, job) -> Job:
    """A confirmed job back to waiting, models and decisions kept, while no job that uses it has started."""
    job = project.job(job)
    if job.status != "finished":
        raise ValueError(f"{job.name} is {job.status}")
    used = [project.job(d) for d in project.dependents(job)]
    started = [d.name for d in used if d.status in ("running", "finished")]
    if started:
        raise ValueError(f"{', '.join(started)} already used it: make a new Pick by hand in tomograms job instead")
    project.update_params(job, confirmed=False)
    project.set_status(job, "waiting", dict(project.summary_of(job), waiting=WAITING))
    from . import audit
    audit.record(project, "picks.tomo_review_reopened", job)
    return project.job(job.id)


def key(s: dict) -> str:
    if s.get("waiting") and s.get("picks") is None:
        return "picks by hand"
    if s.get("picks") is None:
        return ""
    k = f"{s['picks']:,} picks"
    if s.get("models"):
        k += " · " + ", ".join(f"{n} {m}" for m, n in s["models"].items())
    return k


def make(project: Project, tomograms, candidates, s: TomoHandPickSettings, label: str = "") -> Job:
    """JobSpec make (inputs in the spec's order)."""
    return handpick_job(project, tomograms, s, candidates, label)

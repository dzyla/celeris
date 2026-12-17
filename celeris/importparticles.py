# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Particles from another program into a project: a RELION .star or a cryoSPARC .cs / .csg (any source open_source
reads) becomes the same three jobs our own chain makes - Import (the micrographs, registered by path; the files need
not be here), MotionCtf (their pixel size, shape and CTF; params imported=True) and Extract (the particles, with
per-particle defocus; imported=True). Every particle job (Class2D, Select, InitialModel, Refine3D, ...) then takes the
Extract job as it takes ours.

The images are read where they are (default): the Extract job's particle table names each particle's file
(stack_id into the job's stacks.json, absolute paths) and its index in it (slice), so any layout imports as it is - a
file per micrograph (cryoSPARC / RELION extraction), files shared by many micrographs (restacked sets), a micrograph's
particles over several files. Protein dark in the input (decided from the data, or `invert`) is recorded as
stacks.json's sign -1: every reader negates as it reads (Project.particles' column sign; export.job_source, so 2D / 3D
jobs see white protein as in our own stacks), and exports point at the original files. copy_images (or Fourier
binning, particle_apix) writes white-protein stacks into the project's data folder instead - the slow path (a file per
micrograph written; on a network drive ~1 min per 1,000 micrographs).

Speed (a cryoSPARC set of 25k particles on 7.5k micrographs: was ~20 particles/s, 22 min into a project on a Windows
drive through WSL's 9p; now ~3 s into a project on ext4, ~10 s on that drive): the file is read once, the image files
are checked by one listing per folder plus their sizes (threaded), the protein contrast from 2,000 particles of 64
files, and the catalog written in a few transactions on one connection (Project.batch; micrographs, chunks: one
executemany each; the particle table: one ShardedTable.write) - not a commit and a stack per micrograph. The
micrographs are registered by path (fingerprint "path": not 2 MiB read from each). The ImportParticles job's summary
says what it is doing while it runs (phase, counts, seconds per phase: its page's run strip).

Checked before any job is made: every image file is there and holds its highest slice (a missing or truncated file
names the first and how many), the pixel size and box. An odd box is refused (check_even_box: the particle jobs
are made and tested on even boxes), when the job is made if its header / optics table says so, else when the run reads it. Micrographs and coordinates (rlnMicrographName +
rlnCoordinateX/Y, or cryoSPARC location/*) are used for duplicate removal, re-centring and the particle keys; without
them (a plain .mrcs stack, a .star with image names only) each stack file stands in for a micrograph, its particles on
a grid two boxes apart (_stack_micrographs). Without CTF values the set imports as no CTF (setting ctf auto -> the
MotionCtf job's ctf "none": CTF = 1 in every particle job). Imported jobs cannot be purged or rebuilt (their source is
outside the project). Rows that repeat a particle (the same uid: e.g. a symmetry-expanded set) are imported once.

Kept from the input: per-particle defocus and phase shift (column phase_shift, deg, when any is non-zero), CTF
B-factor and scale (ctf_bfactor, ctf_scale: rlnCtfBfactor / rlnCtfScalefactor, ctf/bfactor / ctf/scale), the
optics group of every particle (column optics_group, when there are several; the RELION optics table in the Extract
job's params optics_groups, written back on export - one set of voltage / Cs / amplitude contrast is used for all;
RELION 3.0's rlnBeamTiltClass where there is no other; or, beam_tilt_groups epu_name, EPU_beamtiltclasses' classes
from the micrograph names: CtfRefine fits beam tilt per group, a fitted rlnBeamTiltX / Y as its start), the groups'
fitted optics (relion_optics apply, the default: beam tilt, odd / even Zernike, magnification applied by
every reader as a CtfRefine's on the fly - optics.relion_import, polish.pending_optics; keep: export only;
a cryoSPARC .cs's ctf/tilt_A, trefoil_A, tetra_A, anisomag and per-group cs_mm the same way, read as RELION's columns
per exposure group: optics.relion_row_from_cryosparc),
RELION helical segments' rlnHelicalTubeID / rlnHelicalTrackLengthAngst / rlnAnglePsiPrior (columns filament_id,
track_len_a, psi_prior_deg, as a filament Pick job's), and 3D poses (rlnAngleRot/Tilt/Psi + rlnOriginX/YAngst +
rlnRandomSubset + rlnClassNumber, or cryoSPARC alignments3D): the ImportParticles job then holds them as a particle
table (uid, rot, tilt, psi, shift_x_a, shift_y_a, half, cls - the layout of a Refine3D's), so it can be the poses of
Refine3D / LocalRefine / HeteroRefine / Class3D / Subtract (with a reference map: reference_map, or a map job). 2D
alignments are not imported."""
from __future__ import annotations
import hashlib

import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from .clock import since
from .project import Job, Project, logged, particle_uids
from . import pathmap


@dataclass
class ImportParticlesSettings:
    path: str = ""                  # RELION particles .star, or cryoSPARC particles .cs / .csg (e.g. an extraction's
                                    # J12_particles.csg): micrograph names and coordinates are required
    particle_a: float = 0.0         # longest particle dimension (A, micelle / nanodisc included): the 2D mask is 1.25 x
                                    # this. 0: 60 % of the box, and the import and its Class2D jobs warn - a mask much
                                    # larger than the particle costs 2D quality (a 10,113-particle test set, ~165 A
                                    # particle in a 379 A box: classes 8.5 A with the 284 A fallback mask, 6.5 A with 160 A)
    particle_apix: float = 0.0      # Fourier-bin the particles to this pixel size, copying them (0: keep the input's)
    invert: str = "auto"            # auto (decided from the data; refused when the data do not decide it) | yes
                                    # (protein dark in the input) | no
    project_dir: str = ""           # where the input's relative image paths start (empty: found from the file)
    sym: str = "C1"                 # imported 3D poses: the point group they were refined in (a refinement of them with
                                    # another symmetry first finds that group's axes)
    ctf: str = "auto"               # auto: the input's CTF (fit), or none when it has no CTF values (a plain .mrcs
                                    # stack, a .star without rlnDefocusU); flip: its CTF, phase flipping only; none: its
                                    # CTF values are ignored (CTF = 1 in every particle job) - as MotionCtf's ctf
    stain: bool = False             # negative stain: the jobs after it start from stain defaults (MotionCtf's stain)
    apix: float = 0.0               # pixel size of the input images (A); 0: the file's. Given, it replaces a .star / .cs
                                    # file's own (a warning says so when they differ by more than 1 %)
    beam_tilt_groups: str = "auto"  # the particles' beam-tilt (optics) groups: input = the input's (rlnOpticsGroup, or
                                    # RELION 3.0's rlnBeamTiltClass); epu_name = from the micrograph names as
                                    # EPU_beamtiltclasses does (the third number of FoilHole_<hole>_Data_<a>_<b>);
                                    # auto = input when it has several groups, else epu_name when the names give >= 2;
                                    # none = one group. CtfRefine fits beam tilt per group, exports write them
    copy_images: bool = False       # copy the images into the project (white protein, float16) instead of reading them
                                    # where they are (default: seconds instead of minutes; the files must stay there)
    particle_format: str = "project"  # copied stacks (copy_images / binning) as: "project" = the project's setting
                                    # (Compute & storage), "mrcs" (MRC), "int8" (.npy, 2x smaller than float16),
                                    # "int8-zstd" (.i8z, ~2.6x); stored resolved when the job is made (particlestore.py)
    micrograph_apix: float = 0.0    # pixel size (A) of the micrographs a RELION star's coordinates are in; 0: the star's
                                    # rlnMicrographPixelSize, else a micrograph's header, else its
                                    # rlnMicrographOriginalPixelSize (the movies': half the size for super-resolution
                                    # movies binned 2 - the import warns). A cryoSPARC .cs before v4.5 (no
                                    # location/micrograph_psize_A): 0 = from a micrograph .cs beside it, else this
    relion_optics: str = "apply"    # the input's fitted optics per optics / exposure group - a RELION star's
                                    # rlnBeamTiltX / Y, rlnOddZernike, rlnEvenZernike, rlnMagMat; a cryoSPARC .cs's
                                    # ctf/tilt_A, trefoil_A, tetra_A, anisomag and per-group cs_mm: apply = in every
                                    # job's images and CTF, as a CtfRefine applies its fit on the fly
                                    # (optics.relion_import); keep = only kept for a RELION export and as a CtfRefine's
                                    # start


PHASES = (("read", "Reading the file"), ("check", "Checking the image files"), ("contrast", "Protein contrast"),
          ("write", "Writing the tables"), ("finish", "Finishing"))


def _extraction(project: Project, job):
    """The extraction whose particle stacks stand behind a particle job (a kept refinement round: its particle job's)."""
    from .project import PARTICLE_JOBS
    j = project.job(job)
    from .jobrules import pose_round
    if pose_round(j):
        j = project.job(j.params["particles"])
    ij = j if j.type in PARTICLE_JOBS else project.ancestor(j, PARTICLE_JOBS)
    if ij is None:
        raise ValueError(f"{j.name} has no extraction behind it")
    return ij


def images_time(project: Project, job) -> float:
    """When the newest particle stack behind a particle job was written, as the catalog has it (chunks.created: the
    writer's time, the clock of images_stamp's `newest`) - a refinement round's start (its record's `began`) on the
    clock it is compared with: a round host whose clock steps back neither passes over a round whose images were all
    there nor admits one whose images were written again after it began. 0 when it has none."""
    ij = _extraction(project, job)
    with project._db() as c:
        r = c.execute("SELECT max(created) FROM chunks WHERE job_id=?", (ij.id,)).fetchone()
    return float((r[0] if r else 0) or 0)


def images_stamp(project: Project, job, movies=None, uids=None) -> dict:
    """Which particle images stand behind a particle job now: {job (the extraction its images are in), stamp (a
    digest of how often that job's results were made again (results_rev) and, per micrograph of `movies` (all
    without), the stack written for it and when), newest (when the last of them was written), missing (micrographs of `movies` without a stack and
    particles of `uids` not in the extraction's table: forgotten, to be made again)}. A micrograph made
    again (a Live session's new gain estimate: pipeline.remake_forget) gets a new stack, and one whose picks were made
    again new particle ids: the stamp differs."""
    ij = _extraction(project, job)
    with project._db() as c:
        rows = c.execute("SELECT movie_id, stack_path, n, created FROM chunks WHERE job_id=?", (ij.id,)).fetchall()
    keep = None if movies is None else {int(m) for m in movies}
    rows = sorted((int(r[0]), str(r[1]), int(r[2] or 0), float(r[3] or 0)) for r in rows
                  if keep is None or int(r[0]) in keep)
    missing = 0 if keep is None else len(keep - {r[0] for r in rows})    # (micrographs with no stack now)
    if uids is not None:                         # ... and particles no longer in the extraction's table
        have = np.asarray(project.table(ij, "particles").read(["uid"])["uid"], np.int64)
        missing += int((~np.isin(np.asarray(uids, np.int64), have)).sum())
    h = hashlib.sha1(repr((ij.id, int((ij.params or {}).get("results_rev") or 0), rows)).encode()).hexdigest()
    return dict(job=int(ij.id), stamp=h, newest=max((float(r[3]) for r in rows), default=0.0), missing=missing)


class StaleRound(ValueError):
    """A job was given a refinement round whose particle images were made again since (pose_round_refusal): not a
    failure of the job - a Live node passes the round over (livebranch reads the failed job's summary error_kind)."""
    error_kind = "stale_images"


def table_digest(cols: dict) -> str:
    """A digest of a particle table's poses and half sets (rows by uid): what a kept refinement round holds - with
    the symmetry copy a pose belongs to and its fit (which of two overlapping particles stays), where it has them."""
    o = np.argsort(np.asarray(cols["uid"], np.int64), kind="stable")
    h = hashlib.sha1()
    for k, t in (("uid", np.int64), ("rot", np.float32), ("tilt", np.float32), ("psi", np.float32),
                 ("shift_x_a", np.float32), ("shift_y_a", np.float32), ("half", np.int64), ("copy", np.int64),
                 ("fit", np.float32)):
        if k in cols:
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(cols[k])[o].astype(t)).tobytes())
    return h.hexdigest()


_ROUND_CHECKED: dict = {}        # (project root, round job) -> what pose_round_refusal read and checked last


def pose_round_refusal(project: Project, qj) -> str | None:
    """Why a continuous refinement's round kept as a job (a Live node that runs during the collection: param
    live_pose_round, livebranch._pose_round) can no longer be run on, or None: the particle images its poses were
    found on were made again since (param live_images: images_stamp when it was kept, over its particles'
    micrographs). Images that cannot be checked (a table that cannot be read) raise ValueError: an error, not that
    verdict. Its poses and half sets belong to the old images; the refinement's next round is on the new ones.
    Asked at every tick of a Live session while a node's job on the round is queued, by every such node: the round's
    own table (which never changes) is read once, and its particles are looked up in the extraction's table again
    only when that table's index was written since (the stacks per micrograph are compared every time: one query)."""
    p = qj.params or {}
    if not p.get("live_pose_round"):
        return None
    was = p.get("live_images") or {}
    stale = (f"{qj.name}: its particle images were made again after this refinement round was kept - its poses "
             f"belong to the earlier images. The node runs on the refinement's next round")
    key = (os.path.abspath(project.root), int(qj.id))
    try:
        c = _ROUND_CHECKED.get(key)
        own = project.table(qj, "particles")._stat()
        if c is None or c.get("own") != own:     # (its own table written since - it never is: read again)
            cols = project.table(qj, "particles").read(columns=["uid", "movie"])
            c = dict(movies=np.unique(cols["movie"]), table=None, missing=0, own=own)
            while len(_ROUND_CHECKED) >= 64:     # (the rounds of a session in turn: the oldest go)
                _ROUND_CHECKED.pop(next(iter(_ROUND_CHECKED)))
            _ROUND_CHECKED[key] = c
        now = images_stamp(project, qj, c["movies"])
        if now["missing"] or any(now.get(k) != was.get(k) for k in ("job", "stamp")):
            return stale
        sig = project.table(project.job(now["job"]), "particles")._stat()
        if sig is None or sig != c["table"]:     # (the extraction's table written since the last look: its particles)
            uids = project.table(qj, "particles").read(columns=["uid"])["uid"]
            c.update(table=sig, missing=images_stamp(project, qj, c["movies"], uids)["missing"])
        if c["missing"]:
            return stale
    except (KeyError, ValueError, LookupError, OSError) as e:     # (not a verdict: an ordinary error, never "stale")
        raise ValueError(f"{qj.name}: the particle images of this refinement round cannot be checked "
                         f"({type(e).__name__}: {e})") from e
    return None


def odd_box_message(box: int, where: str) -> str:
    """Why an odd particle box is refused, and what to do instead."""
    return (f"{where}: the particle images are {box} x {box} px - an odd box cannot be imported. The particle jobs "
            f"are made and tested on even boxes (Extract's are even), and "
            f"binning on import (particle_apix) does not fix it (the centre moves by a fraction of a pixel). Re-extract "
            f"the particles with an even box, or crop / pad the stacks to an even box and import those: e.g. "
            f"relion_image_handler --new_box {box - 1} (or {box + 1}), or cryoSPARC's Downsample Particles with an even "
            f"box")


def check_even_box(box: int, where: str):
    """Refuse an odd particle box (odd_box_message): odd boxes reach the particle jobs only through imports -
    Extract's boxes are even (pipeline.nice_box, picking.NICE). (abinitio.Volume centred odd boxes at b / 2 instead of
    the images' b // 2 in earlier versions; it is right now, but the rest of the particle chain is not tested on odd boxes.)"""
    if int(box) % 2:
        raise ValueError(odd_box_message(int(box), where))


def _star_image_size(path: str, max_lines: int = 2000) -> int | None:
    """rlnImageSize of a RELION 3.1+ star file's optics table, read from its first lines (None: no optics table
    before the particles, or no such column)."""
    cols, block = [], ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for n, line in enumerate(f):
            if n > max_lines:
                return None
            t = line.strip()
            if not t or t.startswith("#") or t == "loop_":
                continue
            if t.startswith("data_"):
                block, cols = t[5:], []
                continue
            if block != "optics":
                if block:                             # the particles' block came first: no optics table
                    return None
                continue
            if t.startswith("_"):
                cols.append(t.split()[0][1:])
                continue
            if "rlnImageSize" not in cols:
                return None
            v = t.split()
            return int(float(v[cols.index("rlnImageSize")]))
    return None


def input_box(path: str) -> int | None:
    """The particle box of an import's input when it can be read cheaply (an MRC header, a star file's optics table,
    a cryoSPARC .cs's blob/shape); None otherwise (the run checks it once the input is read)."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".mrc", ".mrcs", ".st"):
            nx, ny = _mrc_header(path)[:2]
            return nx if nx == ny else None
        if ext == ".star":
            return _star_image_size(path)
        if ext == ".cs":
            cs = np.load(path, mmap_mode="r", allow_pickle=False)
            if cs.dtype.names and "blob/shape" in cs.dtype.names and len(cs):
                return int(cs["blob/shape"][0][-1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def import_job(project: Project, s: ImportParticlesSettings, label: str = "") -> Job:
    if not s.path:
        raise ValueError("path: a .star, .cs or .csg file of particles")
    box = input_box(s.path) if os.path.isfile(s.path) else None
    if box:
        check_even_box(box, s.path)
    base = os.path.splitext(os.path.basename(s.path))[0]
    return project.new_job("ImportParticles", dict(asdict(s)), [], label or base)


class _Progress:
    """The ImportParticles job's summary while it runs: phase, its counts, seconds per finished phase (the job page's
    run strip). A no-op without a job (import_particles called directly)."""

    def __init__(self, project: Project, job, log=print):
        self.project, self.job, self.log = project, job, log
        self.t0 = self.t_phase = time.time()
        self.summ: dict = dict(phase="read", phases=[p for p, _ in PHASES], phase_seconds={})

    def __call__(self, phase: str | None = None, **numbers):
        now = time.time()
        if phase is not None and phase != self.summ["phase"]:
            self.summ["phase_seconds"][self.summ["phase"]] = round(now - self.t_phase, 2)
            self.summ["phase"], self.t_phase = phase, now
        self.summ.update(numbers)
        self.summ["seconds"] = round(now - self.t0, 1)
        if self.job is not None:
            try:
                self.project.write_summary(self.job, dict(self.summ))
            except OSError:                          # a summary never fails the import
                pass

    def done(self) -> dict:
        self.summ["phase_seconds"][self.summ["phase"]] = round(time.time() - self.t_phase, 2)
        self.summ["phase"] = "done"
        return self.summ


@logged
def run_import(project: Project, job, log=print) -> dict:
    """The queued ImportParticles job: the import (its Import / MotionCtf / Extract jobs) and a summary naming them."""
    with project.batch():                           # one catalog connection for the whole import
        return _run_import(project, project.job(job), log)


def _run_import(project: Project, job, log=print) -> dict:
    p = job.params
    prog = _Progress(project, job, log)
    prog("read", source=os.path.basename(p["path"]))
    ex = import_particles(project, p["path"], particle_a=p["particle_a"], particle_apix=p["particle_apix"],
                          invert=p["invert"], project_dir=p["project_dir"] or None, label=job.label, log=log,
                          poses_job=job, ctf=p.get("ctf", "auto"), stain=bool(p.get("stain")),
                          apix=float(p.get("apix") or 0), copy=bool(p.get("copy_images")), progress=prog,
                          beam_tilt_groups=p.get("beam_tilt_groups", "input"),
                          relion_optics=p.get("relion_optics", "keep"),     # (a job made before the setting: as it was)
                          micrograph_apix=float(p.get("micrograph_apix") or 0))
    mc = project.job(ex.params["micrographs"])
    es = project.summary_of(ex)
    own = {k: v for k, v in project.summary_of(job).items() if k in ("poses", "half_sets", "classes")}
    summ = dict(prog.done(), particles=es.get("particles"), micrographs=es.get("micrographs"), box=es.get("box"),
                apix=es.get("apix"), box_a=es.get("box_a"), particles_job=ex.name, micrographs_job=mc.name,
                import_job=project.job(mc.inputs[0]).name if mc.inputs else None,
                **{k: es[k] for k in ("images", "inverted", "contrast_check", "ctf", "optics_groups", "phase_shift", "helical",
                                      "duplicates_dropped", "warnings") if k in es}, **own)
    project.set_status(job, "finished", summ)
    return summ


def _abspaths(names, root: str) -> np.ndarray:
    return np.array([os.path.normpath(pathmap.join(root, n)) for n in names], dtype=object)


def offset_columns(src) -> bool:
    """Whether the input carries alignment offsets for its images (RELION rlnOriginX / rlnOriginXAngst, cryoSPARC
    alignments2D / alignments3D shift). Without them the images are centred where their coordinates put them (picks,
    or an extraction re-centred on an alignment). Kept in the Extract job's params (image_offsets) for InitialModel's
    shift range (jobs_initial.auto_shift_a)."""
    cs = getattr(src, "cs", None)
    if cs is not None and getattr(cs, "dtype", None) is not None and cs.dtype.names:
        return any(f in cs.dtype.names for f in ("alignments2D/shift", "alignments3D/shift"))
    cols = set(getattr(getattr(src, "parts", None), "columns", ()))
    return bool(cols & {"rlnOriginX", "rlnOriginY", "rlnOriginXAngst", "rlnOriginYAngst"})


def _micrographs(src) -> pd.DataFrame:
    """Per particle: micrograph path (absolute where it can be resolved), its pixel size and shape (ny, nx), and the
    particle's position in A."""
    p = src.parts
    if not {"rlnMicrographName", "rlnCoordinateX", "rlnCoordinateY"} <= set(p.columns):
        return _stack_micrographs(src)
    codes, names = pd.factorize(p["rlnMicrographName"].astype(str).str.strip())
    path = _abspaths(names, src.root)[codes]
    if getattr(src, "kind", "") == "cryosparc":
        cs = src.cs
        mic_apix = src.micrograph_psize()
        shp = cs["location/micrograph_shape"].astype(np.int64)
        ny, nx = shp[:, 0], shp[:, 1]
    else:
        mic_apix = src.micrograph_psize() if hasattr(src, "micrograph_psize") else \
            np.full(len(p), float(getattr(src, "_mic_apix", src.apix)))
        ny = nx = None
    df = pd.DataFrame(dict(mic=path, mic_apix=mic_apix, x_a=p["rlnCoordinateX"].to_numpy(float) * mic_apix,
                           y_a=p["rlnCoordinateY"].to_numpy(float) * mic_apix))
    if ny is None:                              # RELION: the shape in a micrograph's header (the first of a few
        shape = None                            # found here; one session's micrographs share it), else the picks' extent
        for m in dict.fromkeys(path[:: max(1, len(path) // 3)]):
            if os.path.exists(m):
                try:
                    import mrcfile
                    with mrcfile.mmap(m, mode="r", permissive=True) as f:
                        shape = tuple(int(v) for v in f.data.shape[-2:])
                    break
                except (OSError, ValueError):
                    continue
        px = pd.DataFrame(dict(y=df["y_a"].to_numpy() / mic_apix, x=df["x_a"].to_numpy() / mic_apix))   # (pixels)
        ext_y = px.groupby(codes)["y"].transform("max").to_numpy()
        ext_x = px.groupby(codes)["x"].transform("max").to_numpy()
        if shape is None:
            ny, nx = ext_y.astype(np.int64) + 1, ext_x.astype(np.int64) + 1
        else:                                   # picks beyond it: that micrograph's own extent
            out = (ext_y >= shape[0]) | (ext_x >= shape[1])
            ny = np.where(out, np.maximum(ext_y.astype(np.int64) + 1, shape[0]), shape[0])
            nx = np.where(out, np.maximum(ext_x.astype(np.int64) + 1, shape[1]), shape[1])
    df["ny"], df["nx"] = ny, nx
    return df


def stand_in_filaments(parts, file_idx) -> tuple[np.ndarray, str, str]:
    """Filament ids for segments whose micrographs are stand-ins (one per stack file: no rlnMicrographName +
    coordinates). rlnHelicalTubeID counts per micrograph, so in one stack file of many micrographs tube 3 of every
    micrograph would be one filament to the polarity vote, the neighbours along a filament and the class evidence.
    Returns (ids (n,) unique within a stack file, a note for the log, a warning or ""):
    - with rlnMicrographName (the name without coordinates): one id per (stack file, micrograph name, tube);
    - else by runs of rows: a new filament where the tube id changes or rlnHelicalTrackLengthAngst falls (a RELION
      star lists a filament's segments together, in order along it) - unless the rows are not in that order (half the
      runs or more are single rows where the tube ids repeat): then the ids stay as given, with a warning, because
      cutting a filament into pieces would put it in both half sets, while joined filaments only share one."""
    tube = pd.to_numeric(parts["rlnHelicalTubeID"], errors="coerce").fillna(-1).to_numpy(np.int64)
    f = np.asarray(file_idx, np.int64)
    n = len(tube)
    if not n:
        return tube, "", ""
    given = len(np.unique(np.stack([f, tube], 1), axis=0))
    if "rlnMicrographName" in parts:
        mic = pd.factorize(parts["rlnMicrographName"].astype(str).str.strip())[0].astype(np.int64)
        ids = np.unique(np.stack([f, mic, tube], 1), axis=0, return_inverse=True)[1].reshape(-1) + 1
        return ids.astype(np.int64), (f"filaments by micrograph name and tube id ({len(np.unique(ids)):,}; "
                                      f"{given:,} tube ids per image file)"), ""
    new = np.ones(n, bool)
    new[1:] = (tube[1:] != tube[:-1]) | (f[1:] != f[:-1])
    if "rlnHelicalTrackLengthAngst" in parts:
        tr = pd.to_numeric(parts["rlnHelicalTrackLengthAngst"], errors="coerce").fillna(0.0).to_numpy(np.float64)
        new[1:] |= tr[1:] < tr[:-1] - 1e-6
    run = np.cumsum(new)
    runs = int(run[-1])
    if runs == given:
        return tube, "", ""                     # every tube id one run: one micrograph per file, or none repeated
    single = int((np.bincount(run)[1:] == 1).sum())
    if single >= 0.5 * runs:
        return tube, "", (f"the segments have no micrograph names, and their rows are not in filament order "
                          f"({runs:,} runs of rows for {given:,} tube ids): rlnHelicalTubeID counts per micrograph, so "
                          f"filaments of different micrographs with one tube id are taken as one filament here (half "
                          f"sets stay apart; the polarity vote, neighbour priors and per-filament classes mix them). "
                          f"Import a star with rlnMicrographName, or one stack per micrograph")
    return run.astype(np.int64), (f"no micrograph names: filaments by runs of rows with one tube id and rising track "
                                  f"length ({runs:,} filaments from {given:,} tube ids per image file)"), ""


STACK_ROW = 512                      # a plain stack's particles: 512 per row of its stand-in micrograph


def _stack_micrographs(src) -> pd.DataFrame:
    """Stand-in micrographs for particles without micrograph names / coordinates (a plain .mrcs stack, a .star with
    image names only): each stack file is one "micrograph" (registered by its path), its particles on a grid two
    boxes apart in stack order - distinct positions (particle uids from the file and the position), never duplicates
    of each other (duplicate removal needs half a pick diameter), not re-centrable onto a real micrograph."""
    step = 2.0 * src.box * src.apix
    path = _abspaths(src.file_list, src.root)[np.asarray(src.file_idx)]
    j = np.asarray(src.slices, np.int64)
    x, y = (j % STACK_ROW + 0.5) * step, (j // STACK_ROW + 0.5) * step
    df = pd.DataFrame(dict(mic=path, mic_apix=np.full(src.N, float(src.apix)), x_a=x, y_a=y))
    ymax = df.groupby(np.asarray(src.file_idx))["y_a"].transform("max").to_numpy()
    df["ny"] = (ymax / src.apix + 0.5 * step / src.apix).astype(np.int64) + 1
    df["nx"] = int(STACK_ROW * step / src.apix)
    df.attrs["stand_in"] = True                 # (the Extract records it: stand_in_positions - no real positions)
    return df


_MODE_BYTES = {0: 1, 1: 2, 2: 4, 6: 2, 12: 2}


def _mrc_header(path: str):
    """(nx, ny, nz, mode, bytes before the data) of an MRC file, from its first 1024 bytes."""
    with open(path, "rb") as f:
        h = f.read(1024)
    if len(h) < 1024:
        raise ValueError(f"{path}: not an MRC file (only {len(h)} bytes)")
    w = np.frombuffer(h, "<i4")
    if not (0 < w[0] < 1 << 16 and 0 < w[1] < 1 << 16):          # big-endian files (rare)
        w = np.frombuffer(h, ">i4")
    return int(w[0]), int(w[1]), int(w[2]), int(w[3]), 1024 + int(w[23])


def check_stacks(src, threads: int = 32) -> dict:
    """Are the image files there and complete? One listing per folder (a stat per file over a network drive is slow),
    then every file's size against its highest slice (threaded; files that look short have their own header read).
    Raises ValueError naming the first missing / truncated file and how many; returns numbers for the log."""
    fidx = np.asarray(src.file_idx)
    used, inv = np.unique(fidx, return_inverse=True)        # (a subset of a source keeps its whole file list)
    paths = [os.path.normpath(os.path.join(src.root, src.file_list[f])) for f in used]
    by_dir = defaultdict(list)
    for i, p in enumerate(paths):
        by_dir[os.path.dirname(p)].append(i)
    missing = []
    for d, idx in by_dir.items():
        try:
            have = set(os.listdir(d))
        except OSError:
            have = set()
        missing += [i for i in idx if os.path.basename(paths[i]) not in have]
    hint = (f" (image paths in the file are taken relative to {src.root}; set the project folder - project_dir - "
            f"to where they start, or move the files back)")
    if missing:
        raise ValueError(f"{len(missing):,} of {len(paths):,} particle image files are missing, the first: "
                         f"{paths[missing[0]]}" + hint)
    need = np.zeros(len(paths), np.int64)
    np.maximum.at(need, inv, np.asarray(src.slices, np.int64) + 1)
    nx, ny, _, mode, off = _mrc_header(paths[0])
    if mode not in _MODE_BYTES:
        raise ValueError(f"{paths[0]}: MRC mode {mode} is not a particle image mode (0, 1, 2, 6, 12)")
    if nx != src.box or ny != src.box:
        raise ValueError(f"{paths[0]}: images of {nx} x {ny} pixels, the file says {src.box}")

    def size(p):
        try:
            return os.path.getsize(p)
        except OSError:                              # a broken link: listed, not readable
            return -1
    with ThreadPoolExecutor(threads) as ex:
        sizes = np.array(list(ex.map(size, paths)), np.int64)
    gone = np.flatnonzero(sizes < 0)
    if len(gone):
        raise ValueError(f"{len(gone):,} of {len(paths):,} particle image files cannot be read (broken links?), the "
                         f"first: {paths[gone[0]]}" + hint)
    short = np.flatnonzero(sizes < off + need * nx * ny * _MODE_BYTES[mode])

    def real(i):                                     # another mode or extended header: its own header decides
        try:
            fx, fy, fz, fm, fo = _mrc_header(paths[i])
        except (OSError, ValueError):
            return False
        return fx == nx and fy == ny and fz >= need[i] and sizes[i] >= fo + need[i] * fx * fy * _MODE_BYTES.get(fm, 4)
    if len(short):
        with ThreadPoolExecutor(threads) as ex:
            bad = short[~np.array(list(ex.map(real, short)), bool)]
        if len(bad):
            raise ValueError(f"{len(bad):,} of {len(paths):,} particle image files are shorter than the particles in "
                             f"the file need (truncated, or another box), the first: {paths[bad[0]]} (needs "
                             f"{need[bad[0]]} images of {nx} x {ny})")
    return dict(files=len(paths), folders=len(by_dir), bytes=int(sizes.sum()))


def _read_rows(src, rows: np.ndarray, threads: int = 16) -> np.ndarray:
    """Images of these particle rows (any files), float32, read file by file in threads."""
    rows = np.asarray(rows)
    out = np.empty((len(rows), src.box, src.box), np.float32)
    fi_of = np.asarray(src.file_idx)[rows]
    groups = [(fi, np.flatnonzero(fi_of == fi)) for fi in np.unique(fi_of)]

    def one(g):
        fi, k = g
        out[k] = src._read(fi, rows[k])[1]
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, groups))
    return out


CENTRE_MIN_SD = 3.0      # _flip_sign, stain / no CTF: the particle's middle must stand this many background sd out


def _phase_flipped(src) -> bool:
    """Whether a source's STAR file says its images are already phase-flipped (rlnCtfDataArePhaseFlipped 1, in the
    optics or the particle block)."""
    try:
        for df in (getattr(src, "blocks", None) or {}).values():
            if df is not None and "rlnCtfDataArePhaseFlipped" in getattr(df, "columns", ()):
                v = np.asarray(df["rlnCtfDataArePhaseFlipped"], dtype=float)
                if bool((v[np.isfinite(v)] > 0.5).any()):
                    return True
    except Exception:                               # noqa: BLE001 - a hint only
        return False
    return False


def _flip_sign(src, rows: np.ndarray, radius_a: float | None = None, info: dict | None = None, stain: bool = False,
               no_ctf: bool = False) -> bool | None:
    """Is protein dark in these images? True (dark: negate), False (white) or None (undetermined: the import asks for
    invert yes / no).

    Each image of a sample is normalised by its own background; images with non-finite or extreme values (>= 1000
    background sd) or a background sd far from the sample's are left out. The rest are averaged with their CTFs
    restored and read by proteincontrast.decide (rule "outer edge": white protein steps down going outward across the
    particle's outer boundary; images the STAR file marks rlnCtfDataArePhaseFlipped weighted by |CTF|).
    Background: beyond 1.3 x radius_a when that leaves room (<= 0.9 of the half box), else the box's corners - also
    when radius_a is unknown (None or <= 0: the import's particle size left at 0); a stack masked to a circle: inside
    the mask's edge. The edge is searched inside the background radius, so the particle size only sets the
    background.
    stain, no_ctf (the source has no CTF, or the import's ctf is "none"): the sign of the particle's middle (0.6 x the
    radius; unknown radius: 0.3 of the half box) of the same average instead (CTF-restored when the images have CTF
    values, plain without) - a stain particle is white with a dark rim of pooled stain that can be stronger than the
    particle. At <= 120 kV without stain the edge's sign must be
    confirmed by the middle's (stain data imported with CTF values and without the stain setting), else None.
    Not the strongest ring of the phase-flipped average: a large particle's dark undershoot
    outside it is stronger than the particle (a 950 A virus read dark, proteincontrast). Not an unnormalised average
    (one corrupt image decided it: a capsid set read dark, tests/test_import_contrast.py). Images are
    read, normalised and Fourier-cropped to the 10 A band 256 at a time. info: gets the numbers (edges, profile
    extremes, centre, images used, rule, background, decision)."""
    from .engine import ctf_2d, freqs, ft_resize
    from . import proteincontrast as pc
    rows = np.sort(np.asarray(rows, dtype=np.int64))
    b, apix = int(src.box), float(src.apix)
    H = 0.5 * b * apix                                                # half the box (A)
    known = radius_a is not None and bool(np.isfinite(radius_a)) and radius_a > 0
    R = float(radius_a) if known else 0.0
    if info is not None:
        info.update(sample=int(len(rows)), images=0)
    if len(rows) == 0 or b < 8 or not apix > 0:
        if info is not None:
            info.update(decision="undetermined", reason="no images")
        return None
    r = torch.arange(b, dtype=torch.float32) - b // 2                 # the particle sits at the box centre
    rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2) * apix
    bg_lo = 1.3 * R if known and 1.3 * R <= 0.9 * H else H            # (H: the corners)
    bg_hi, masked_stack = float("inf"), False
    edge = rr >= bg_lo
    if int(edge.sum()) < 0.02 * b * b:
        edge = rr >= 0.9 * H
    flipped = _phase_flipped(src)
    plain = bool(no_ctf or getattr(src.optics, "no_ctf", False))
    by_centre = bool(stain or plain)
    b2 = min(b, max(16, 2 * int(np.ceil(b * apix / 10.0)) + 2))       # the 10 A band: a 30 A low-pass needs no more
    fy, fx = freqs(b2, "cpu")
    ctf_rows = torch.as_tensor(np.asarray(src.ctf)[rows], dtype=torch.float32)
    chunk = int(max(8, min(256, 1.6e8 // (b * b))))
    sd_l, fin_l, big_l, ft_l, c_l, cf_l = [], [], [], [], [], []
    for i in range(0, len(rows), chunk):
        im = torch.from_numpy(np.ascontiguousarray(_read_rows(src, rows[i:i + chunk]), dtype=np.float32))
        fin = torch.isfinite(im).flatten(1).all(1)
        if not bool(fin.all()):
            im.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        if i == 0:              # a stack masked to a circle (zero corners): the background inside the mask's edge
            live = im.abs().mean(0) > 0
            if int((edge & live).sum()) < 0.5 * int(edge.sum()):
                ring_ = (rr >= 0.75 * H) & live
                if int(ring_.sum()) > 20:
                    bg_lo, bg_hi = float(torch.quantile(rr[ring_], 0.5)), float(rr[live].max())
                    edge = ring_ & (rr >= bg_lo)
                    masked_stack = True
        e = im[:, edge]
        mu, sd = e.mean(1), e.std(1)
        del e
        im.sub_(mu[:, None, None]).div_(sd.clamp_min(1e-12)[:, None, None])
        big_l.append(im.abs().flatten(1).amax(1))
        ft = ft_resize(torch.fft.rfft2(im, norm="forward"), b2)
        del im
        if plain:
            c = torch.ones(ft.shape, dtype=torch.float32)
        else:
            c = ctf_2d(ctf_rows[i:i + chunk], src.optics, fy, fx, b * apix)
            c = c.abs() if flipped else c
        sd_l.append(sd), fin_l.append(fin), ft_l.append(ft * c), c_l.append(c * c)
        cf_l.append(torch.isfinite(c).flatten(1).all(1))   # a NaN / inf CTF value (defocus, phase, B, scale; a B that
        #                                                    overflows): the image is left out - it would turn all NaN
    sd, fin, big = torch.cat(sd_l), torch.cat(fin_l), torch.cat(big_l)
    med = float(sd[fin].median()) if bool(fin.any()) else 0.0
    ok = fin & (sd > 0.2 * med) & (sd < 5.0 * med) & (big < 1000.0)   # corrupt values (10^4 sd and more)
    ok &= torch.cat(cf_l)
    n_ok = int(ok.sum())
    if info is not None:
        info.update(images=n_ok)
    if n_ok == 0 or n_ok < min(10, len(rows)):                        # not enough clean images: no decision
        if info is not None:
            info.update(decision="undetermined", reason="too few clean images")
        return None
    part = torch.as_tensor(pc.parts(n_ok)).clamp_min(0)              # random parts of the clean images (one: none)
    k = int(part.max()) + 1
    num = torch.zeros((k,) + tuple(ft_l[0].shape[1:]), dtype=ft_l[0].dtype)
    den = torch.zeros((k,) + tuple(c_l[0].shape[1:]))
    j = 0
    for f_, c_, o_ in zip(ft_l, c_l, torch.split(ok, [len(f_) for f_ in ft_l])):
        m = int(o_.sum())
        num.index_add_(0, part[j:j + m], f_[o_])
        den.index_add_(0, part[j:j + m], c_[o_])
        j += m
    del ft_l, c_l
    ci = {}
    dark = pc.decide(list(num), list(den), torch.bincount(part, minlength=k).tolist(),
                     0.0 if plain else float(src.optics.q0), b * apix, bg_lo, bg_hi, ci)
    z = ci.pop("_z")
    a2 = b * apix / b2
    r2 = torch.arange(b2, dtype=torch.float32) - b2 // 2
    rr2 = torch.sqrt(r2[:, None] ** 2 + r2[None, :] ** 2) * a2
    cm = rr2 < (0.6 * R if known else 0.3 * H)
    centre = float(z[cm].mean()) if bool(cm.any()) else 0.0
    middle = None if not np.isfinite(centre) or abs(centre) < CENTRE_MIN_SD else bool(centre < 0)
    rule, reason = "outer edge", ci.pop("reason", None)
    if by_centre:
        rule, dark, reason = "centre", middle, (None if middle is not None else
                                                f"the particle's middle is fainter than {CENTRE_MIN_SD:g} background sd")
    elif dark is not None and float(src.optics.voltage_kv) <= 120 and middle != dark:
        rule, reason, dark = "outer edge, not confirmed by the centre", (
            "at <= 120 kV the particle's middle must agree with its outer edge (negative stain? set stain)"), None
    if info is not None:
        info.update(ci, centre=round(centre, 2), rule=rule,
                    background=(f"{bg_lo:.0f} - {bg_hi:.0f} A (inside the stack's circular mask)" if masked_stack else
                                f"beyond {bg_lo:.0f} A" if bg_lo < H else "box corners"), phase_flipped_input=flipped,
                    decision="undetermined" if dark is None else ("dark" if dark else "white"))
        if dark is None and reason:
            info["reason"] = reason
    return dark


def contrast_numbers(ci: dict) -> str:
    """The contrast check's numbers as one phrase (import log, refusal, import page)."""
    if ci.get("rule") == "centre":
        return f"particle middle {float(ci.get('centre', 0)):+.1f} background sd"
    if ci.get("edge_ratio") is None:
        return "no edge in the average"
    lo, hi, no = ci.get("subset_ratio_min"), ci.get("subset_ratio_max"), int(ci.get("subsets_without_edge") or 0)
    sub = ((f", {ci['subsets']} parts of the sample" + (f" {float(lo):.2f} - {float(hi):.2f}" if lo is not None else "")
            + (f"{',' if lo is not None else ''} {no} without an edge" if no else "")) if ci.get("subsets") else "")
    return (f"outer edge white / dark {float(ci['edge_ratio']):.2f} (strongest step down at "
            f"{float(ci.get('edge_white_a', 0)):.0f} A, up at {float(ci.get('edge_dark_a', 0)):.0f} A{sub})")


def contrast_refusal(ci: dict) -> str:
    """The import's refusal when invert auto could not decide the protein contrast."""
    return ("invert auto: the protein contrast could not be decided from the data (" + (ci.get("reason") or "no rule")
            + "; " + contrast_numbers(ci) + "). Import again with invert yes (protein darker than the ice in the "
            "files) or invert no (protein lighter); a few particle images or the program that made the stack tell")


NO_SIZE_SHARE = 0.6       # particle_a 0: the particle size is taken as this share of the box (masks: 1.25 x it)


def no_size_warning(box_a: float, certain: bool = True) -> str:
    """The import's (and the Class2D's on such particles) warning when no particle size was given; certain False: an
    older import whose record cannot tell a fallback from a size given as exactly that value (jobs.size_from_box)."""
    head = ("no particle size given (particle_a 0)" if certain else
            f"the particle size may be the box fallback (an older import: particle_a is {NO_SIZE_SHARE:.0%} of the box, "
            f"which it uses when no size is given)")
    return (f"{head}: the particle is taken as {NO_SIZE_SHARE:.0%} of the {box_a:.0f} A box "
            f"({NO_SIZE_SHARE * box_a:.0f} A), so the 2D mask is {1.25 * NO_SIZE_SHARE * box_a:.0f} A. A mask much "
            f"larger than the particle lets alignment follow its surroundings. Import again with particle_a = the "
            f"particle's longest dimension (micelle / nanodisc included), or give Class2D diameter_a")
    # (10,113 particles, a ~165 A particle in a 379 A box: 2D classes at 8.5 A with the fallback mask, 6.5 A with 160 A)


def _contrast_sample(src, n_files: int = 64, n: int = 2000) -> np.ndarray:
    """Up to n particle rows from up to n_files random files (few files: each open is a round trip on a network
    drive)."""
    rng = np.random.default_rng(0)
    fi = np.asarray(src.file_idx)
    files = rng.permutation(np.unique(fi))[:n_files]
    rows = np.flatnonzero(np.isin(fi, files))
    return np.sort(rng.permutation(rows)[:n])


def _bin(imgs: np.ndarray, b_out: int) -> np.ndarray:
    """Fourier crop (n, b, b) -> (n, b_out, b_out); spectra with norm="forward", so values keep their scale."""
    from .engine import ft_resize
    if imgs.shape[-1] == b_out:
        return imgs
    ft = torch.fft.rfft2(torch.from_numpy(imgs), norm="forward")
    return torch.fft.irfft2(ft_resize(ft, b_out), s=(b_out, b_out), norm="forward").numpy()


def _beam_tilt_groups(src, mics: np.ndarray, mode: str, log=print):
    """(optics group of every particle from 1, the optics rows for them or None = the input's table, how they were
    made). mode (ImportParticlesSettings.beam_tilt_groups): input = the input's optics groups (rlnOpticsGroup, or
    RELION 3.0's rlnBeamTiltClass with its per-row beam tilt as each class's median); epu_name = EPU_beamtiltclasses on
    the micrograph names (beamtilt.epu_class: the third number of FoilHole_<hole>_Data_<a>_<b>), each class a copy of
    the input's optics row; auto = input when it has several groups, else epu_name when the names give >= 2 classes;
    none = one group."""
    from .beamtilt import epu_class
    mode = str(mode or "auto").lower()
    if mode not in ("auto", "input", "epu_name", "none"):
        raise ValueError(f"beam_tilt_groups {mode!r}: auto, input, epu_name or none")
    og = np.asarray(src.optics_group, np.int64)
    if mode == "none":
        return np.ones(src.N, np.int64), None, "one group"
    parts = src.parts
    base = _optics_rows(src)
    if mode in ("auto", "epu_name") and (mode == "epu_name" or len(np.unique(og)) < 2):
        um, inv = np.unique(np.asarray(mics, dtype=str), return_inverse=True)
        cls = np.array([epu_class(x) or "" for x in um], dtype=object)[inv]
        named = cls != ""
        names = sorted(set(cls[named].tolist()), key=lambda c: (len(c), c))
        # (epu_name with no EPU name at all: the input's groups below, not one group "other" for every particle)
        if (mode == "epu_name" and named.any()) or (len(names) >= 2 and named.mean() >= 0.9):
            names += ["other"] if not named.all() else []
            idx = {c: i + 1 for i, c in enumerate(names)}
            g = np.array([idx[c] if c else idx["other"] for c in cls], np.int64)
            by_og = {int(r.get("rlnOpticsGroup", 1)): r for r in base}
            rows = []
            for i, c in enumerate(names):
                first = int(og[np.flatnonzero(g == i + 1)[0]]) if (g == i + 1).any() else 1
                r = dict(by_og.get(first) or (base[0] if base else {}))
                r.update(rlnOpticsGroup=i + 1, rlnOpticsGroupName=c)
                rows.append(r)
            return g, rows if len(rows) > 1 else None, f"{len(names)} EPU beam-tilt classes from the micrograph names"
        if mode == "epu_name":
            log("[import] beam_tilt_groups epu_name: the micrograph names are not EPU's - the input's groups kept")
    single = "rlnOpticsGroup" not in parts or len(np.unique(parts["rlnOpticsGroup"])) < 2
    if "rlnBeamTiltClass" in parts and single:          # RELION 3.0: the class's beam tilt = its rows' median
        rows = []
        for c in np.unique(og):
            r = dict(base[0]) if base else {}
            r.update(rlnOpticsGroup=int(c), rlnOpticsGroupName=f"beamTiltClass{int(c)}")
            for col in ("rlnBeamTiltX", "rlnBeamTiltY"):
                if col in parts:
                    r[col] = float(np.median(pd.to_numeric(parts[col], errors="coerce").to_numpy(np.float64)[og == c]))
            rows.append(r)
        return og, rows if len(rows) > 1 else None, "the input's rlnBeamTiltClass"
    return og, None, "the input's optics groups"


def _optics_rows(src) -> list:
    """The input's RELION optics table as plain rows (numbers as numbers), for the Extract job's params."""
    o = getattr(src, "_extra_blocks", {}).get("optics")
    if o is None or not len(o):
        return []
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in o.to_dict("records")]


def _apply_relion_optics(src, groups_in, n_groups: int, rows_given, ctfv: np.ndarray, apix: float, log=print):
    """(the Extract job's params relion_optics, the defocus / phase columns with them) for an input whose optics groups
    carry fitted optics (RELION's columns, or a cryoSPARC .cs's as them; relion_optics apply; optics.relion_import /
    defocus_rows): every reader of these
    particles then corrects their images for the odd phase and magnification and puts the even phase in the CTF, as for
    a CtfRefine applied on the fly (polish.pending_optics). (None, ctfv) when the groups carry nothing."""
    from . import optics as op
    from .optics import defocus_rows, relion_import
    rows = rows_given if rows_given is not None else _optics_rows(src)
    by = {int(r.get("rlnOpticsGroup", i + 1)): r for i, r in enumerate(rows)}
    g_in = np.asarray(groups_in, np.int64)
    present = [int(g) for g in np.unique(g_in)]
    if n_groups > 1:                    # the odd terms by group - 1 (the particles' optics_group column counts from 1)
        idx_rows = {g - 1: by.get(g, {}) for g in present}
        gidx = g_in - 1
    else:                               # one group: no column, every particle index 0
        idx_rows = {0: by.get(present[0], rows[0] if rows else {})}
        gidx = np.zeros(len(g_in), np.int64)
    counts = {k: int((gidx == k).sum()) for k in idx_rows}
    imp = relion_import(idx_rows, src.optics, 1 / (2 * apix), counts)
    if imp is None:
        return None, ctfv
    ctfv = defocus_rows(ctfv, gidx, imp, src.optics)
    fit = imp["fit"]
    tilts = [(float(r.get("rlnBeamTiltX", 0) or 0), float(r.get("rlnBeamTiltY", 0) or 0)) for r in idx_rows.values()]
    bt = "; ".join(f"{x:+.3f}, {y:+.3f}" for x, y in tilts[:6]) if any(x or y for x, y in tilts) else ""
    cs = getattr(src, "kind", "") == "cryosparc"
    if cs:                                  # (cryoSPARC's tilt_A / Cs: rlnBeamTiltX / Y with the opposite sign)
        bt = "; ".join(f"{-x:+.3f}, {-y:+.3f}" for x, y in tilts[:6]) if any(x or y for x, y in tilts) else ""
    log(f"[import] {'cryoSPARC' if cs else 'RELION'} optics applied (relion_optics apply): {len(idx_rows)} group(s)"
        + (f", beam tilt (the .cs's ctf/tilt_A / Cs) {bt} mrad" if bt and cs else
           f", beam tilt (the star's rlnBeamTiltX, Y) {bt} mrad" if bt else "")
        + (", trefoil" if any(any(abs(v) > 0 for v in op._vector(r.get("rlnOddZernike"))[2:6:3]) for r in idx_rows.values())
           else "")
        + (f", magnification {[round(float(v), 5) for r_ in fit.mag for v in r_]} (anisotropy "
           f"{fit.anisotropy_pct:.2f} %)" if imp["mag_applied"] else "")
        + (", even aberrations (u^4 in the CTF, s^2 / constant parts in each particle's defocus / phase shift)"
           if imp["even_u4"] or any(any(p["s2"]) or p["phase"] for p in imp["groups"].values()) else "")
        + " - every job corrects the images as it reads them")
    for n_ in imp["notes"]:
        log(f"[import] note: {n_}")
    return dict(applied=True, fit=fit.to_json(), even_u4=imp["even_u4"], even_s_max=imp["even_s_max"],
                mag_applied=imp["mag_applied"], groups={str(k): v for k, v in imp["groups"].items()},
                notes=imp["notes"]), ctfv


def _uids(fingerprints: np.ndarray, xy_a: np.ndarray) -> np.ndarray:
    """project.particle_uids for particles of many micrographs at once (fingerprint per particle)."""
    out = np.empty(len(xy_a), dtype=np.int64)
    xy = np.round(np.asarray(xy_a, dtype=np.float64), 1)
    for i, (fp, x, y) in enumerate(zip(fingerprints, xy[:, 0], xy[:, 1])):
        d = hashlib.sha256(f"{fp}:{x:.1f}:{y:.1f}".encode()).digest()
        out[i] = int.from_bytes(d[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF
    return out


def open_input(path: str, project_dir: str | None = None, apix: float = 0.0, no_ctf: bool = False):
    """open_source with errors a person can act on (the readers' SystemExit -> ValueError). no_ctf: the CTF values
    are not used (ctf none; a phase-flipped RELION star is read only so)."""
    from .sources import open_source
    if not os.path.exists(path):
        raise ValueError(f"{path}: no such file")
    try:
        return open_source(path, project_dir, no_ctf=no_ctf, apix=apix or None)
    except SystemExit as e:
        msg = str(e)
        if msg.startswith("cannot locate"):
            msg = (f"{path}: {msg.replace('; pass --project-dir', '')} in any folder above the file - set the project "
                   f"folder (project_dir) to the folder the image paths start from")
        raise ValueError(msg) from None


def import_particles(project: Project, path: str, particle_a: float = 0.0, particle_apix: float = 0.0,
                     invert: str = "auto", project_dir: str | None = None, dtype: str = "float16", label: str = "",
                     log=print, poses_job: Job | None = None, ctf: str = "auto", stain: bool = False,
                     apix: float = 0.0, copy: bool = False, progress=None, beam_tilt_groups: str = "input",
                     relion_optics: str = "apply", micrograph_apix: float = 0.0) -> Job:
    with project.batch():                           # one catalog connection (Project.batch: ~120 ms per connection on
        return _import_particles(project, path, particle_a, particle_apix, invert, project_dir, dtype, label, log,
                                 poses_job, ctf, stain, apix, copy, progress, beam_tilt_groups,   # a Windows drive)
                                 relion_optics, micrograph_apix)


def _import_particles(project: Project, path: str, particle_a: float = 0.0, particle_apix: float = 0.0,
                      invert: str = "auto", project_dir: str | None = None, dtype: str = "float16", label: str = "",
                      log=print, poses_job: Job | None = None, ctf: str = "auto", stain: bool = False,
                      apix: float = 0.0, copy: bool = False, progress=None, beam_tilt_groups: str = "input",
                      relion_optics: str = "apply", micrograph_apix: float = 0.0) -> Job:
    """Import a particle set (see the module docstring). particle_a: longest particle dimension (A; the 2D mask is
    1.25 x this; 0: 60 % of the box). particle_apix: Fourier-bin to this pixel size (copies). invert: "auto" (from the
    data), "yes" (protein dark in the input) or "no". copy: write the images into the project (else read in place).
    poses_job: the ImportParticles job, which keeps the input's 3D poses (if any) as its particle table. progress: a
    _Progress (the job's summary while it runs). relion_optics: apply / keep a RELION star's fitted optics
    (ImportParticlesSettings.relion_optics). micrograph_apix: the pixel size of the micrographs a RELION star's
    coordinates are in (ImportParticlesSettings.micrograph_apix; 0: from the star / a micrograph). Returns the Extract
    job."""
    from .jobspec import params_of
    from .particlestore import job_format
    from .pipeline import ExtractSettings, finish
    prog = progress or _Progress(project, None)
    t0 = time.time()
    path = os.path.abspath(path)
    ctf = str(ctf or "auto").lower()
    if ctf not in ("auto", "fit", "flip", "none"):
        raise ValueError(f"ctf {ctf!r}: auto, fit, flip or none")
    if str(invert) not in ("auto", "yes", "no"):
        raise ValueError(f"invert {invert!r}: auto, yes or no")
    relion_optics = str(relion_optics or "apply").lower()
    if relion_optics not in ("apply", "keep"):
        raise ValueError(f"relion_optics {relion_optics!r}: apply or keep")
    # ---------------------------------------------------------------- read the file
    prog("read", source=os.path.basename(path))
    # ctf none: a RELION star is read without its CTF (the reader refuses phase-flipped images otherwise)
    src = open_input(path, project_dir, apix, no_ctf=ctf == "none" and path.lower().endswith(".star"))
    if not src.N:
        raise ValueError(f"{path}: no particles")
    check_even_box(src.box, path)
    if src.optics.no_ctf and ctf in ("fit", "flip"):
        raise ValueError(f"{path}: no CTF parameters (ctf {ctf}): import with ctf auto or none")
    mode = ("none" if src.optics.no_ctf else "fit") if ctf == "auto" else ctf
    mic_note = None
    if micrograph_apix and micrograph_apix > 0 and getattr(src, "kind", "") == "cryosparc":
        src.mic_apix_given = float(micrograph_apix)     # used where the .cs has no location/micrograph_psize_A
    if micrograph_apix and micrograph_apix > 0 and getattr(src, "kind", "") != "cryosparc" and hasattr(src, "_mic_apix"):
        if hasattr(src, "set_micrograph_apix"):
            src.set_micrograph_apix(float(micrograph_apix))
        else:
            src._mic_apix, src.mic_apix_assumed = float(micrograph_apix), False
    elif getattr(src, "mic_apix_assumed", False):
        if getattr(src, "mic_apix_from", "movies") == "images":
            what = ("the particle images' pixel size). For particles downsampled at extraction the micrographs' "
                    "pixels are smaller and every position is too large")
        else:
            what = ("rlnMicrographOriginalPixelSize, the movies'). For super-resolution movies binned in motion "
                    "correction they are in larger pixels and every position is too small (half for binning 2)")
        mic_note = (f"the star file gives no rlnMicrographPixelSize and no micrograph with a usable pixel size could "
                    f"be read: the coordinates were taken in {src._mic_apix:.4g} A pixels ({what}): put the "
                    f"micrographs where the star names them, or set micrograph_apix to the micrographs' pixel size, "
                    f"and import again")
    m = _micrographs(src)
    log(f"[import] {src.N:,} particles of {m['mic'].nunique():,} micrographs in {len(np.unique(src.file_idx)):,} image files, "
        f"box {src.box} px at {src.apix:.4g} A/px, read in {since(t0):.1f} s")
    if mode == "none":
        log("[import] no CTF: " + ("its CTF values ignored" if getattr(src, "ctf_in_file", not src.optics.no_ctf)
                                 else "the input has no CTF values")
            + " - every particle job uses the images as they are (CTF = 1)")
    # ---------------------------------------------------------------- check the image files
    prog("check", particles=src.N, micrographs=int(m["mic"].nunique()), files=int(len(np.unique(src.file_idx))))
    t1 = time.perf_counter()
    chk = check_stacks(src)
    log(f"[import] {chk['files']:,} image files in {chk['folders']:,} folders checked ({chk['bytes'] / 1e9:.1f} GB, "
        f"{time.perf_counter() - t1:.1f} s)")
    box_a = src.box * src.apix
    particle_a_in = particle_a
    particle_a = particle_a or 0.6 * box_a
    b_out = src.box
    from .jobspec import refuse
    if particle_apix and particle_apix < src.apix * 0.999:   # (no upsampling: refused, not dropped silently)
        refuse(f"particle_apix {particle_apix:g} A is finer than the particles' {src.apix:g} A/px: importing "
               "only bins (a coarser pixel) - give 0 or a larger value")
    if particle_apix and particle_apix > src.apix * 1.001:
        b_out = max(16, int(round(src.box * src.apix / particle_apix / 2)) * 2)
        if b_out > src.box:                         # (the 16 px floor above a smaller box: written larger, at a finer
            refuse(f"particle_apix {particle_apix:g} A: binning the {src.box} px box would leave "    # pixel - never
                   f"{int(round(src.box * src.apix / particle_apix / 2)) * 2} px, below the smallest box (16 px): give "
                   f"0 to import the particles at their {src.apix:g} A/px")                           # the one asked)
    copy = bool(copy) or b_out != src.box               # binning: written as new stacks
    if getattr(src, "mixed_sign", False):               # a file of both contrasts: its stacks have no one sign to be
        if not copy:                                    # read in place with - the images are written as new stacks
            log("[import] the file's particles have both contrast signs (blob/sign): the rows unlike the first are "
                "negated and the images are written as new stacks (not read in place)")
        copy = True
    out_apix = box_a / b_out
    # ---------------------------------------------------------------- protein contrast
    prog("contrast")
    if invert == "auto":
        t1 = time.perf_counter()
        ci_ = {}
        given_a = particle_a_in if particle_a_in and particle_a_in > 0 else None    # (0: unknown, not 0.6 x box)
        dec = _flip_sign(src, _contrast_sample(src), None if given_a is None else given_a / 2, ci_, stain=bool(stain),
                         no_ctf=mode == "none")
        if dec is None:
            refuse(contrast_refusal(ci_))
        flip = bool(dec)
        what = "dark in the input: " + ("inverted" if copy else "negated as read") if dec else "white"
        log(f"[import] protein {what} (from the data, rule {ci_.get('rule', '')}: average of {ci_.get('images', 0):,} "
            f"of {ci_.get('sample', 0):,} sampled images, " + contrast_numbers(ci_) + f", background "
            f"{ci_.get('background', '?')}; {time.perf_counter() - t1:.1f} s; if the 2D classes show dark protein, "
            f"import again with invert set)")
    else:
        flip = invert == "yes"
    # ---------------------------------------------------------------- per-particle columns
    prog("write")
    ctfv = src.ctf.copy()
    warns = []                                          # the Extract job's summary warnings (and so the import job's)
    fpx = float(getattr(src, "apix_file", 0) or 0)      # apix given over the file's own pixel size: said (was silent)
    if apix and fpx > 0 and abs(apix - fpx) > 0.01 * fpx:
        warns.append(f"apix {apix:g} A replaces the file's pixel size {fpx:g} A ({100 * (apix / fpx - 1):+.1f} %): "
                     "every particle job reads the images at the given size")
        log(f"[import] warning: {warns[-1]}")
    if mic_note:
        warns.append(mic_note)
        log(f"[import] warning: {mic_note}")
    if not (particle_a_in and particle_a_in > 0):        # (no particle size: the particle is taken as a share of the box)
        warns.append(no_size_warning(box_a))
        log(f"[import] warning: {warns[-1]}")
    if mode != "none" and getattr(src, "optics_defaults", None):
        nm = dict(rlnVoltage="voltage 300 kV", rlnSphericalAberration="Cs 2.7 mm", rlnAmplitudeContrast="amplitude "
                  "contrast 0.1")
        warns.append("the star file gives no " + ", ".join(n for n in src.optics_defaults)
                     + ": taken as " + ", ".join(nm[n] for n in src.optics_defaults)
                     + " - if the data were collected otherwise, add the columns and import again")
        log(f"[import] {warns[-1]}")
    bad_rows = int(getattr(src.parts, "attrs", {}).get("malformed_rows", 0) or 0)
    if bad_rows:
        warns.append(f"{bad_rows} rows of the star file have more or fewer values than its columns and were left out")
        log(f"[import] {warns[-1]}")
    if mode == "none":                                  # no CTF: defocus 0 in the tables (pipeline.no_ctf_fit)
        ctfv[:, :5] = 0.0
        ctfv[:, 5] = 1.0
    extra = {}                                          # per-particle columns beyond the defocus
    groups_in, rows_given, how = _beam_tilt_groups(src, m["mic"].to_numpy(), beam_tilt_groups, log)
    n_groups = len(np.unique(groups_in))
    if n_groups > 1:
        extra["optics_group"] = groups_in
        log(f"[import] {n_groups} optics groups ({how}; one set of voltage / Cs / amplitude contrast used for all)")
    ro = None
    ot = (getattr(src, "blocks", None) or {}).get("optics")
    fitted_in = ot is not None and any(c in ot for c in ("rlnBeamTiltX", "rlnOddZernike", "rlnEvenZernike",
                                                          "rlnMagMat00"))
    if fitted_in:
        if relion_optics == "apply" and mode != "none":
            ro, ctfv = _apply_relion_optics(src, groups_in, n_groups, rows_given, ctfv, out_apix, log)
            for n_ in getattr(src, "optics_notes", None) or []:     # (a cryoSPARC set's fields: CryosparcSource)
                warns.append(n_)
                log(f"[import] warning: {n_}")
        else:
            log(f"[import] the {'.cs file' if getattr(src, 'kind', '') == 'cryosparc' else 'optics table'} has beam "
                "tilt / aberrations / a magnification matrix: kept for a RELION "
                "export and as a CtfRefine's start per optics group (given_tilt; apply: corrected as given), not "
                "applied by Celeris's other jobs (relion_optics keep)")
    if np.any(ctfv[:, 3] != 0):
        extra["phase_shift"] = ctfv[:, 3]               # deg (phase plate; an even Zernike's constant phase)
        log(f"[import] phase shift kept (median {np.median(ctfv[:, 3]):.1f} deg)")
    if np.any(ctfv[:, 4] != 0):                         # rlnCtfBfactor / ctf/bfactor (a CtfRefine bfactor's, RELION's
        extra["ctf_bfactor"] = ctfv[:, 4]               # --fit_bfacs): the CTF of every job reads them
        log(f"[import] CTF B-factors kept (5-95 % {np.percentile(ctfv[:, 4], 5):.1f} .. "
            f"{np.percentile(ctfv[:, 4], 95):.1f} A^2)")
    if np.any(ctfv[:, 5] != 1):                         # rlnCtfScalefactor / ctf/scale
        extra["ctf_scale"] = ctfv[:, 5]
        log(f"[import] CTF scale factors kept (5-95 % {np.percentile(ctfv[:, 5], 5):.3f} .. "
            f"{np.percentile(ctfv[:, 5], 95):.3f})")
    helical = "rlnHelicalTubeID" in src.parts
    if helical:                                         # helical segments: filament id, track length, psi prior
        for col, nm in (("rlnHelicalTubeID", "filament_id"), ("rlnHelicalTrackLengthAngst", "track_len_a"),
                        ("rlnAnglePsiPrior", "psi_prior_deg")):
            if col in src.parts:
                extra[nm] = pd.to_numeric(src.parts[col], errors="coerce").to_numpy(np.float64)
        fil_note = fil_warn = ""
        if m.attrs.get("stand_in"):             # one stand-in micrograph per stack file: tube ids told apart
            ids_, fil_note, fil_warn = stand_in_filaments(src.parts, src.file_idx)
            extra["filament_id"] = ids_.astype(np.float64)
            if fil_note:
                log(f"[import] {fil_note}")
            if fil_warn:
                warns.append(fil_warn)
                log(f"[import] warning: {fil_warn}")
        log("[import] helical segments: filament ids, track lengths and psi priors kept (one filament stays in one "
            "half set)")
    score = np.zeros(src.N, np.float32)                 # the pick score where the input has one
    if "rlnAutopickFigureOfMerit" in src.parts:
        score = pd.to_numeric(src.parts["rlnAutopickFigureOfMerit"], errors="coerce").to_numpy(np.float32)
    elif getattr(src, "kind", "") == "cryosparc" and "pick_stats/ncc_score" in src.cs.dtype.names:
        score = src.cs["pick_stats/ncc_score"].astype(np.float32)
    # ---------------------------------------------------------------- the jobs: Import, MotionCtf, Extract
    name = label or os.path.basename(os.path.dirname(path)) or "particles"
    mic_paths = list(dict.fromkeys(m["mic"]))
    try:
        root = os.path.commonpath([os.path.dirname(p) for p in mic_paths]) if mic_paths else "/"
    except ValueError:                                  # (micrographs on several Windows drives: import_movies' rule)
        root = ""
    made = []
    own = {"made_by": poses_job.id} if poses_job is not None else {}   # the made jobs are part of the import's process:
    try:                                            # running while it runs, stopping one stops it (Project.is_running)
        imp = project.import_movies(mic_paths, root=root, params=dict(particles_from=path, **own),
                                    label=f"{name}_micrographs",
                                    fingerprint="path")
        made.append(imp)
        mv = project.movies()                       # every movie: micrographs this project already had stay in
        at = {pathmap.key(p): i for i, p in enumerate(mv["path"])}     # their first Import job (paths are unique in a
        mv = mv.iloc[[at[pathmap.key(p)] for p in mic_paths]].set_index("path")      # project, compared as it does)
        o = src.optics
        mc = project.new_job("MotionCtf", dict(imported=True, source=path, kv=o.voltage_kv, cs_mm=o.cs_mm,
                                               amp_contrast=o.q0, apix=float(m["mic_apix"].iloc[0]), bin=1.0,
                                               figures="none", ctf=mode, stain=bool(stain), **own), [imp],
                             f"{name}_imported")
        made.append(mc)
        s = ExtractSettings(particle_a=particle_a, raw_box=src.box, box_px=b_out if b_out != src.box else 0,
                            dtype=dtype if copy else "float32", dark=True)   # (stored / read white)
        # (a cryoSPARC set's table only when it carries fitted optics: its other columns are the .cs's own)
        optics_rows = rows_given if rows_given is not None else \
            _optics_rows(src) if getattr(src, "kind", "") == "relion" or fitted_in else []
        if n_groups == 1 and len(optics_rows) > 1:
            # every particle in one group of an optics table with several rows (a subset by optics group): that
            # group's row alone. No optics_group column is written for one group and the export gives such particles
            # group 1, so with all rows kept the particles of group 2 went out with group 1's beam tilt
            g1 = int(np.asarray(groups_in).reshape(-1)[0])
            mine = [r for i, r in enumerate(optics_rows) if int(r.get("rlnOpticsGroup", i + 1)) == g1]
            optics_rows = mine[:1] or optics_rows[:1]
        ex = project.new_job("Extract", dict(params_of(s), imported=True, source=path, micrographs=mc.id, picks=0,
                                             image_offsets=offset_columns(src),
                                             # where particle_a came from: "given", or "box" (NO_SIZE_SHARE x the box)
                                             particle_a_from="given" if particle_a_in and particle_a_in > 0 else "box",
                                             src_box=src.box, box=b_out, out_apix=out_apix, box_a_used=round(box_a, 1),
                                             in_place=not copy, **own,
                                             # (positions made up on a grid: autoselect.detector_classes skips them)
                                             **({"stand_in_positions": True} if m.attrs.get("stand_in") else {}),
                                             # (one group too: its beam tilt / Zernikes / MagMat are the images'
                                             # aberrations, which a RELION export must write back)
                                             **({"optics_groups": optics_rows} if optics_rows else {}),
                                             **({"relion_optics": ro} if ro is not None else {}),
                                             # (copies: in the ImportParticles job's particle_format)
                                             **({"particle_format": job_format(project.job(poses_job))}
                                                if poses_job is not None else {})),
                             [mc], f"{name}_{box_a:.0f}A_{out_apix:.3g}apx")
        made.append(ex)
        prog(import_job=imp.name, micrographs_job=mc.name, particles_job=ex.name)
        # micrographs: one row each (median defocus of its particles), one transaction
        code, _ = pd.factorize(m["mic"])
        mid_of = mv["id"].to_numpy(np.int64)        # by code (mic_paths is the factorize order)
        movie = mid_of[code]
        g = pd.DataFrame(dict(c=code, du=ctfv[:, 0], dv=ctfv[:, 1], an=ctfv[:, 2])).groupby("c").median()
        du, dv, an = (g[k].to_numpy(np.float64) for k in ("du", "dv", "an"))
        first = pd.Series(np.arange(len(m))).groupby(code).first().to_numpy()
        ma, ny, nx = (m[k].to_numpy()[first] for k in ("mic_apix", "ny", "nx"))
        meta = {"ctf": mode} if mode != "fit" else {}
        project.add_micrographs(mc, [(int(mid_of[c]), mic_paths[c], float(ma[c]), (int(ny[c]), int(nx[c])),
                                      SimpleNamespace(defocus_u=float(du[c]), defocus_v=float(dv[c]), angle=float(an[c]),
                                                      fit_res_a=None), meta)
                                     for c in range(len(mic_paths))])
        # particles: uid from the micrograph and the position; a row repeating a uid (the same particle) once
        xy = m[["x_a", "y_a"]].to_numpy(np.float64)
        uids = particle_uids(mv["fingerprint"].to_numpy()[code], xy)
        _, first_u = np.unique(uids, return_index=True)
        keep = np.sort(first_u)
        dup = src.N - len(keep)
        if dup:
            log(f"[import] {dup:,} rows repeat a particle (the same micrograph and position: e.g. a symmetry "
                f"expansion) - imported once")
        if mode != "none":                              # a defocus that is NaN / inf: no CTF for that image
            fin = np.isfinite(ctfv[keep, :3]).all(1)
            if not fin.any():
                raise ValueError("no particle has a finite defocus (rlnDefocusU / V / Angle or ctf/df1_A ...): import "
                                 "with ctf none, or fix the file")
            if not fin.all():
                n_bad = int((~fin).sum())
                warns.append(f"{n_bad:,} particles have no finite defocus (NaN) and were left out")
                log(f"[import] {warns[-1]}")
                keep = keep[fin]
        if "celCopy" in src.parts and len(keep):    # (a Celeris export of symmetry copies: copy 0 is a copy too)
            # each kept row is a particle here; the copy numbers are not kept as a row key - the import and the job
            # holding its poses record that its rows are copies (relax_sym refuses them, warns behind other jobs)
            n_cc = int(len(keep))
            for j_ in dict.fromkeys([ex.id] + ([poses_job.id] if poses_job is not None else [])):
                project.update_params(project.job(j_), imported_copies=n_cc)
            warns.append(f"the file has a symmetry copy column (celCopy: a symmetry-expanding Subtract's export): its "
                         f"{n_cc:,} rows are imported as particles of their own, but may be symmetry copies or images "
                         f"re-centred on a region - relax_sym refuses them")
            log(f"[import] warning: {warns[-1]}")
        cols = dict(uid=uids[keep], x_a=xy[keep, 0].astype(np.float32), y_a=xy[keep, 1].astype(np.float32),
                    score=score[keep], defocus_u=ctfv[keep, 0].astype(np.float32),
                    defocus_v=ctfv[keep, 1].astype(np.float32), defocus_angle=ctfv[keep, 2].astype(np.float32),
                    **{k: np.asarray(v)[keep].astype(np.float32) for k, v in extra.items()})
        if not copy:                                # the files these particles are in (a subset: not all of the list)
            used, sid = np.unique(np.asarray(src.file_idx)[keep], return_inverse=True)
            cols.update(slice=np.asarray(src.slices, np.int64)[keep].astype(np.uint32), stack_id=sid.astype(np.uint32))
            project.write_particles(ex, movie[keep], cols, b_out, out_apix,
                                    stacks=[os.path.normpath(os.path.join(src.root, src.file_list[f])) for f in used],
                                    sign=-1.0 if flip else 1.0)
        else:
            _copy_images(project, ex, src, keep, movie[keep], mv, cols, b_out, out_apix, flip, dtype, prog, log)
        prog("finish")
        finish(project, mc)
        summ = finish(project, ex)
    except BaseException as e:
        for j in made[::-1]:                            # nothing half made stays "running"
            try:
                project.set_status(project.job(j), "failed", dict(error=f"import failed: {e!r}"[:500]))
            except Exception:                           # noqa: BLE001
                pass
        raise
    info = dict(imported_from=path, inverted=flip, **({"contrast_check": ci_} if invert == "auto" else {}), images="copied" if copy else "read in place", ctf=mode,
                optics_groups=n_groups, seconds=round(time.time() - t0, 1))
    if "phase_shift" in extra:
        info["phase_shift"] = True
    if helical:
        info["helical"] = True
    if ro is not None:
        info["relion_optics"] = "applied"
        if ro["fit"].get("beam_tilt_mrad"):
            info["beam_tilt_mrad"] = [[round(float(v), 3) for v in bt] for bt in ro["fit"]["beam_tilt_mrad"]]
    if dup:
        info["duplicates_dropped"] = dup
    if warns:
        info["warnings"] = warns
    project.set_status(ex, "finished", dict(summ, **info))
    log(f"[import] {len(keep):,} particles of {len(mic_paths):,} micrographs, {b_out} px at {out_apix:.3f} A/px, "
        f"{'copied' if copy else 'read in place'} ({since(t0):.1f} s)")
    poses = src.poses()
    if poses_job is not None:
        project.update_params(poses_job, particles=ex.id)
        if poses is not None:
            _write_poses(project, poses_job, {k: np.asarray(v)[keep] for k, v in poses.items()}, uids[keep],
                         movie[keep])
            log(f"[import] 3D poses of {len(keep):,} particles kept in {project.job(poses_job).name}"
                + (" with their half sets" if "half" in poses else " (no half sets: a refinement splits them anew)"))
    elif poses is not None:
        log("[import] the input has 3D poses: import it with an ImportParticles job to keep them")
    return ex


def _copy_images(project, ex, src, keep, movie, mv, cols, b_out, out_apix, flip, dtype, prog, log):
    """copy_images / binning: each micrograph's particles as a white-protein stack in the job's data folder (read and
    written in threads), then the table and chunks in one write."""
    from .particlestore import job_format, stack_path, write_stack
    order = np.argsort(movie, kind="stable")
    rows_all, mov = np.asarray(keep)[order], movie[order]
    cols = {k: np.asarray(v)[order] for k, v in cols.items()}
    ids, starts = np.unique(mov, return_index=True)
    ends = np.append(starts[1:], len(mov))
    slices = np.zeros(len(mov), np.uint32)
    by_id = mv.reset_index().set_index("id")
    stacks: dict = {}

    def one(i):
        a, b = starts[i], ends[i]
        imgs = _bin(_read_rows(src, rows_all[a:b], threads=1), b_out)
        if flip:
            imgs = -imgs
        r = by_id.loc[int(ids[i])]
        stack = stack_path(ex, dict(subdir=r["subdir"], stem=r["stem"]))     # (.mrcs, or .npy: particle_format)
        write_stack(stack, imgs, out_apix, job_format(ex), dtype)
        slices[a:b] = np.arange(b - a, dtype=np.uint32)
        stacks[int(ids[i])] = stack
    t, last = time.time(), time.time()
    with ThreadPoolExecutor(8) as pool:
        for k, _ in enumerate(pool.map(one, range(len(ids)))):
            if time.time() - last > 2:
                last = time.time()
                prog(copied=k + 1)
                log(f"[import] {k + 1:,} / {len(ids):,} micrographs copied ({time.time() - t:.0f} s)")
    cols["slice"] = slices
    project.write_particles(ex, mov, cols, b_out, out_apix, chunk_stacks=stacks)


def _write_poses(project: Project, job, poses: dict, uids: np.ndarray, movie: np.ndarray):
    """The input's 3D poses as the job's particle table, the layout of a Refine3D's (shifts relative to the imported
    Extract job's box centres: the images keep their centres)."""
    cols = dict(uid=uids, **{k: np.asarray(poses[k], np.float32) for k in ("rot", "tilt", "psi", "shift_x_a",
                                                                           "shift_y_a")})
    if "half" in poses:
        cols["half"] = np.asarray(poses["half"], np.uint8)
    if "cls" in poses:
        cols["cls"] = np.asarray(poses["cls"], np.int16)
    cols["used"] = np.ones(len(uids), bool)
    project.table(job, "particles").write(cols, movie)
    j = project.job(job)
    project.set_status(j, j.status, dict(project.summary_of(j), poses=True, half_sets="half" in poses,
                                         **({"classes": int(len(np.unique(poses["cls"][poses["cls"] >= 0])))} if "cls" in poses
                                            else {})))

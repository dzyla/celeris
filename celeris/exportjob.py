# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ExportParticles ("Export particles"): any particle job's rows - an Extract, a Select (kept or rejected), a 2D / 3D
alignment job, a CtfRefine, a Polish, one class of a classification - as files RELION and cryoSPARC import, in a folder
of the job. It uses export.py's tables (the same as export.export) and adds where the images are and what the optics
need. A LIGHT_JOB on the CPU: nothing downstream (holds nothing).

    <job>/export/particles.star     RELION: optics + particles; rlnImageName = n@<path to a stack>
    <job>/export/particles.cs       cryoSPARC: blob, ctf, location, alignments2D / 3D
    <job>/export/particles.csg      cryoSPARC's Import Result Group: every group in particles.cs
    <job>/export/stacks/            one name per stack: links to the project's stacks (stacks "link", default; paths in
                                    the files absolute through these links: they work from any folder on this file
                                    system, while the project stays) or copies (stacks "copy"; paths relative to the
                                    export folder: run there; with the default out_dir the copies are in data/NNN/export,
                                    linked - copy the folder with links followed to move it)
    <job>/export/stacks_corrected/  images rewritten, only when needed (below); the bytes in data/NNN/export
    <job>/export/IMPORT.txt         what the page shows: the commands for each program

Tomography particles (TomoExtract, TomoRefine3D, TomoReconstructParticle): RELION 5 files only, written by the same
writer as export.export (tomo_extract / tomo_refine export_relion) into the particles job's relion/ - with a series
extraction's per-particle stacks after a disk check -; this job's export/ holds IMPORT.txt.

Images rewritten: on-the-fly optics (CtfRefine optics_images on_the_fly) for cryoSPARC (its beam tilt, trefoil and
magnification fields are mapped from our model as export.py's docstring says, a mapping not checked against a
cryoSPARC refinement:
corrected stacks are the safe way; the even aberrations go in ctf/cs_mm and ctf/tetra_A), and for RELION with
relion_optics "corrected"; dark protein in the
files (an import read in place) for RELION, which has no per-particle sign. Otherwise nothing is copied or changed.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from dataclasses import dataclass

import numpy as np

from .jobspec import params_of, settings_of
from .project import PARTICLE_JOBS, Job, Project, logged

FORMATS = ("relion", "cryosparc", "both")
TOMO = ("TomoExtract", "TomoRefine3D", "TomoReconstructParticle")   # tilt-stack particles: RELION 5 only (export.py)
STACKS = ("link", "copy")
OPTICS = ("columns", "corrected")


@dataclass
class ExportParticlesSettings:
    format: str = "both"            # relion, cryosparc or both
    stacks: str = "link"            # link: stacks/ holds links to the project's stacks, the files name them by absolute
                                    # path (no disk used; the project must stay). copy: stacks/ holds copies, the files
                                    # name them relative to the export folder (the folder can be moved: with out_dir
                                    # empty the copies are in the job's data folder, linked - copy with links followed)
    relion_optics: str = "columns"  # on-the-fly optics of a CtfRefine for RELION: columns = in the optics table
                                    # (rlnBeamTilt, rlnOddZernike, rlnEvenZernike, rlnMagMat), images as they are;
                                    # corrected = images rewritten corrected. cryoSPARC: always corrected stacks
    rejected: bool = False          # a Select job: its rejected particles instead of the kept ones
    classes: tuple = ()             # only these classes (1-based) of a classification with poses
    out_dir: str = ""               # the output folder (absolute, or relative to the project); empty: export/ in this
                                    # job's own folder
    precision: str = "float16"      # MRC stacks written from compact stacks (particle_format int8): float16 (values
                                    # beyond its range: float32; RELION >= 4, cryoSPARC >= 4) or float32 (older programs).
                                    # Stacks that are MRC already are linked / copied as they are; corrected or negated
                                    # stacks are written float32
    keep_mrc: bool = False          # compact stacks: off = their MRC copies are written into this export's folder only;
                                    # on = kept in the stacks' jobs' data/NNN/stacks_mrc, reused by later exports and
                                    # linked (copied with stacks copy) from here - a cache the storage card clears


def _link(src: str, dst: str):
    """dst names src: a symbolic link; where the system refuses one (Windows without Developer Mode / admin rights) a
    hard link, else a copy."""
    try:
        os.symlink(src, dst)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)


def exportparticles_job(project: Project, particles, poses, s: ExportParticlesSettings, label: str = "") -> Job:
    if s.format not in FORMATS:
        raise ValueError(f"format {s.format!r}: {' / '.join(FORMATS)}")
    if s.stacks not in STACKS:
        raise ValueError(f"stacks {s.stacks!r}: {' / '.join(STACKS)}")
    if s.relion_optics not in OPTICS:
        raise ValueError(f"relion_optics {s.relion_optics!r}: {' / '.join(OPTICS)}")
    from .particlestore import check_precision
    check_precision(s.precision)
    p = project.job(particles)
    q = project.job(poses) if poses not in (None, "", 0) else None
    if p.type in TOMO:                          # RELION 5 files of the job itself: its own poses, all its particles
        why = tomo_refusal(p, s, q is not None)
        if why:
            raise ValueError(why)
        import dataclasses
        s = dataclasses.replace(s, format="relion")
    if s.rejected and p.type != "Select":
        raise ValueError(f"rejected particles: only a Select job has them, not {p.name}")
    if s.rejected and p.status == "finished" and not len(project.selected_uids(p, rejected=True)):
        raise ValueError(f"{p.name} rejected no particles: there is nothing to export with rejected on")
    ins = [p] + ([q] if q is not None and q.id != p.id else [])
    tag = "+".join(x for x, on in (("relion", s.format != "cryosparc"), ("cryosparc", s.format != "relion")) if on)
    return project.new_job("ExportParticles", dict(params_of(s), particles=p.id, poses=None if q is None else q.id), ins,
                           label or f"{tag}_of{p.id:03d}")


def tomo_refusal(p, s: ExportParticlesSettings, poses_given: bool) -> str:
    """Why an export of tomography particles p cannot run with these settings ("" when it can): RELION 5 files of
    the job as it is, so none of the single-particle settings apply."""
    if s.format == "cryosparc":
        return "Tomography particles are exported to RELION 5 only: choose the format relion."
    d = ExportParticlesSettings()
    for bad, what in ((poses_given, "takes no other poses: clear the poses input"),
                      (s.stacks != d.stacks, "writes no image-file links or copies: set stacks to link"),
                      (bool(s.out_dir), "writes into the particles job's relion/ folder: clear the output folder"),
                      (s.rejected, "has no rejected particles: turn rejected off"),
                      (bool(s.classes), "exports every particle of the job: clear the classes"),
                      (s.relion_optics != d.relion_optics, "has no fitted optics to correct: set relion_optics to "
                                                           "columns"),
                      (s.precision != d.precision or s.keep_mrc != d.keep_mrc,
                       "writes the stacks in their own precision: leave precision and keep_mrc at their defaults")):
        if bad:
            return f"A tomography export of {p.name} {what}."
    return ""


def settings_refusal(project: Project, job, s: ExportParticlesSettings) -> str:
    """Why a made ExportParticles job cannot run with settings s ("" when it can): an edit in place
    (scheduler.change_settings) and the run check what make checked - tomography particles export to RELION 5 only,
    with none of the single-particle settings (a queued export edited to format cryosparc still wrote RELION files)."""
    try:
        p = project.job(job.params["particles"])
    except (KeyError, ValueError, TypeError):
        return ""
    if p.type not in TOMO:
        return ""
    return tomo_refusal(p, s, job.params.get("poses") not in (None, "", 0))


def export_rows(project: Project, particles, poses=None, classes=(), rejected: bool = False) -> tuple:
    """(particle job holding the images, poses table, kind) of what an ExportParticles job exports: as export.aligned_rows
    of the job chosen; with a separate poses job, its rows of these particles, shifts taken to these boxes (as
    jobs._posed_particles)."""
    from .export import aligned_rows
    from .jobs import _centres, polish_track_offsets
    im = project.job(particles)
    if poses in (None, "", 0):
        pj, t, kind = aligned_rows(project, im, rejected)
    else:
        q = project.job(poses)
        pj0, t, kind = aligned_rows(project, q)
        if im.type in ("Select", "ParticleSets"):
            pj = aligned_rows(project, im)[0]
            keep = project.selected_uids(im, rejected=rejected and im.type == "Select")
        elif im.type in PARTICLE_JOBS:
            pj, keep = im, project.table(im, "particles").read(["uid"])["uid"]
        else:
            pj, keep = pj0, None
        if keep is not None:
            m = np.isin(np.asarray(t["uid"], np.int64), np.asarray(keep, np.int64))
            t = {k: v[m] for k, v in t.items()}
        if not len(t["uid"]):
            raise ValueError(f"none of the particles of {im.name} have poses in {q.name}")
        if pj.id != pj0.id and kind:
            u, c = np.asarray(t["uid"], np.int64), t.get("copy")
            cj = None if "copy" not in project.table(pj, "particles").columns else c
            d = _centres(project, pj0, u, c) - _centres(project, pj, u, cj)
            off = polish_track_offsets(project, pj, u, cj, pj0)      # an older Polish: its refined centres
            if off is not None:
                d = d + off
            t = dict(t, shift_x_a=np.asarray(t["shift_x_a"], np.float64) + d[:, 0],
                     shift_y_a=np.asarray(t["shift_y_a"], np.float64) + d[:, 1])
    if classes:
        if "cls" not in t:
            raise ValueError("classes: these particles have no classes")
        m = np.isin(np.asarray(t["cls"], np.int64), np.asarray(classes, np.int64) - 1)
        if not m.any():
            raise ValueError(f"no particle in classes {list(classes)}")
        t = {k: v[m] for k, v in t.items()}
    return pj, t, kind


class _Stacks:
    """The export's image files: a name per stack, unique, .mrcs (RELION reads a stack only by that extension)."""

    def __init__(self, project: Project, job: Job, out: str, default_out: bool, relative: bool,
                 precision: str = "float16", keep_mrc: bool = False):
        from .particlestore import MrcCopies
        self.project, self.job, self.out, self.default_out, self.relative = project, job, out, default_out, relative
        self.names: dict = {}
        self.used: set = set()
        self.keep_mrc = keep_mrc
        self.mrc = MrcCopies(None if keep_mrc else "", precision)   # compact stacks as MRC (folder: per name, below)
        self.converted = 0              # compact stacks (particlestore) named as MRC stacks by place
        self.copied_bytes = 0           # kept copies copied into a moveable export (stacks copy)

    def name(self, src: str) -> str:
        if src not in self.names:
            from .particlestore import mrcs_name
            b = mrcs_name(src)                  # (x.npy, a compact stack: x.mrcs, written as MRC by place)
            k, n = 1, b
            while n in self.used:
                k, n = k + 1, f"{k + 1}_{b}"
            self.used.add(n)
            self.names[src] = n
        return self.names[src]

    def folder(self, sub: str) -> str:
        """Where sub's files are named from. Heavy files of the default folder go in data/NNN/export, linked."""
        link = os.path.join(self.out, sub)
        if not self.default_out or (sub == "stacks" and not self.relative):
            os.makedirs(link, exist_ok=True)
            return link
        real = os.path.join(self.job.data_path, "export", sub)
        os.makedirs(real, exist_ok=True)
        if not os.path.lexists(link):
            try:
                os.symlink(real, link)
            except OSError:             # (Windows without Developer Mode / admin: no symbolic links) - the folder itself
                os.makedirs(link, exist_ok=True)
        return link

    def named(self, sub: str, name: str) -> str:
        p = os.path.join(self.out, sub, name)
        return os.path.join(sub, name) if self.relative else p

    def place(self, srcs, log=print) -> dict:
        """The stacks as they are: link or copy each (a compact .npy stack: an MRC stack of the asked precision,
        written here - or, keep_mrc, kept in its job's data/NNN/stacks_mrc and linked / copied here; RELION and
        cryoSPARC read MRC); {source (as in the rows): the path to name it by}."""
        from .particlestore import is_compact
        d = self.folder("stacks")
        out = {}
        t0 = time.perf_counter()
        w0 = self.mrc.written
        srcs = list(srcs)
        todo = []                                   # the compact stacks' MRC copies, written by several threads
        for s in srcs:                              # (MrcCopies.prepare: the same names as the loop below gives)
            dest, real = os.path.join(d, self.name(s)), self.project.abs(s)
            if not os.path.isfile(real):
                raise ValueError(f"particle stack {real} is not there")
            if is_compact(real):
                if not self.keep_mrc and os.path.islink(dest):
                    os.remove(dest)
                todo.append((real, None if self.keep_mrc else dest))
        self.mrc.prepare([t_[0] for t_ in todo], [t_[1] for t_ in todo])
        for s in srcs:
            n = self.name(s)
            dest, real = os.path.join(d, n), self.project.abs(s)
            if not os.path.isfile(real):
                raise ValueError(f"particle stack {real} is not there")
            if is_compact(real):
                if self.keep_mrc:
                    kept = self.mrc.path(real)
                    if os.path.lexists(dest) and os.path.realpath(dest) != os.path.realpath(kept):
                        os.remove(dest)
                    if not os.path.lexists(dest):
                        if self.relative:
                            shutil.copyfile(kept, dest)
                            self.copied_bytes += os.path.getsize(dest)
                        else:
                            _link(os.path.abspath(kept), dest)
                else:
                    if os.path.islink(dest):
                        os.remove(dest)
                    self.mrc.path(real, dest)
                self.converted += 1
            elif not os.path.lexists(dest):
                if self.relative:
                    shutil.copyfile(real, dest)
                else:
                    _link(os.path.abspath(real), dest)
            out[s] = self.named("stacks", n)
        conv = self.mrc.written - w0
        log(f"[export] {len(out)} stacks {'copied' if self.relative else 'linked'}"
            + (f" ({conv} compact stacks written as MRC, {self.mrc.dtype})" if conv else "")
            + f" ({time.perf_counter() - t0:.1f} s)")
        return out

    def summary(self) -> dict:
        """mrc_files / mrc_gb / mrc_folder ... of the compact stacks named as MRC (nothing when there were none)."""
        r = self.mrc.summary()
        if r and not self.keep_mrc:
            r["mrc_folder"] = self.project.rel(os.path.realpath(os.path.join(self.out, "stacks")))
        if r and self.copied_bytes:
            r["mrc_copied_gb"] = round(self.copied_bytes / 1e9, 3)
        return r


CHUNK_BYTES = 1 << 30      # write_images: images read, corrected and written this many bytes (float32) at a time


def write_images(project: Project, st: _Stacks, sub: str, stack, sl, sign, fit, group, apix: float, box: int, log=print,
                 batch: int = 64, chunk_bytes: int | None = None) -> tuple:
    """The rows' images rewritten into folder sub of the export (per stack, each image once): white protein, corrected
    for fit (optics.correct_images) when given. stack, sl: each row's source and 0-based index; group: its index into
    fit.odd. Each stack is read, corrected and written in chunks of chunk_bytes (CHUNK_BYTES; a consolidated stack of
    100k 512 px images was one 98 GiB array) into a float32 MRC written in parts. Returns each row's (path, new
    index)."""
    import pandas as pd
    import torch
    from . import scratch
    from .optics import correct_images
    from .particlestore import StackWriter, read_images
    d = st.folder(sub)
    out_path = np.empty(len(stack), dtype=object)
    out_idx = np.zeros(len(stack), np.int64)
    t0, done = time.perf_counter(), 0
    box_a = box * apix
    chunk = max(batch, int((chunk_bytes or CHUNK_BYTES) // (4 * box * box)))
    codes, names = pd.factorize(np.asarray(stack, dtype=object), sort=True)     # each stack's rows, grouped once (a
    order = np.argsort(codes, kind="stable")                                  # mask per stack compared every row's
    cuts = np.searchsorted(codes[order], np.arange(len(names) + 1))           # name with every stack's)
    for k, s in enumerate(names):
        rows = order[cuts[k]:cuts[k + 1]]
        un, first, inv = np.unique(sl[rows], return_index=True, return_inverse=True)
        path = scratch.local_path(project.abs(s))
        name = st.name(s)
        w = StackWriter(os.path.join(d, name), len(un), box, apix, fmt="mrcs", dtype="float32")
        try:
            for a in range(0, len(un), chunk):
                b = min(a + chunk, len(un))
                imgs = read_images(path, un[a:b]) * np.asarray(sign[rows[first[a:b]]], np.float32)[:, None, None]
                if fit is not None:
                    for i in range(0, len(imgs), batch):
                        j = min(i + batch, len(imgs))        # (the chunk's own rows: past b were the next chunk's)
                        g = None if group is None else torch.as_tensor(group[rows[first[a + i:a + j]]])
                        imgs[i:j] = correct_images(torch.as_tensor(imgs[i:j]), fit, box_a, g).numpy()
                w.put(np.arange(a, b), imgs)
                done += len(imgs)
            w.close()
        except BaseException:
            w.abort()
            raise
        out_path[rows] = st.named(sub, name)
        out_idx[rows] = inv
        log(f"[export] {sub}: {done:,} images ({time.perf_counter() - t0:.0f} s)")
    return out_path, out_idx


def _row_values(project: Project, pj: Job, uid: np.ndarray, copy, name: str, default: float) -> np.ndarray:
    from .jobs import match_rows
    t = project.table(pj, "particles")
    if name not in t.columns:
        return np.full(len(uid), default, np.float64)
    d = t.read(["uid", name] + (["copy"] if "copy" in t.columns else []))
    row = match_rows(d["uid"], d.get("copy"), uid, copy)
    return np.asarray(d[name], np.float64)[row]


def _with_blobs(a: np.ndarray, path, idx) -> np.ndarray:
    """The .cs table with other blob/path values (the field's length follows them) and indices."""
    enc = [str(x).encode() for x in path]
    n = max(len(x) for x in enc) + 1
    dt = [(k, f"S{n}") if k == "blob/path" else (k, a.dtype[k].base.str, a.dtype[k].shape) if a.dtype[k].shape
          else (k, a.dtype[k].str) for k in a.dtype.names]
    b = np.zeros(len(a), dtype=dt)
    for k in a.dtype.names:
        if k != "blob/path":
            b[k] = a[k]
    b["blob/path"] = enc
    b["blob/idx"] = np.asarray(idx, np.uint32)
    return b


OPTICS_COLUMNS = ("rlnBeamTiltX", "rlnBeamTiltY", "rlnOddZernike", "rlnEvenZernike", "rlnMagMat00", "rlnMagMat01", "rlnMagMat10",
                  "rlnMagMat11")


def poses_sym(project, src_job, q=None, copies: bool = False) -> str:
    """The point group to give the other program with these poses: that of the job they come from (a SubParticles job: its
    local_sym). C1 where each row is one copy already (symmetry expansion), and for a helical or unknown group."""
    from .jobinputs import poses_of
    from .symalign import applied_sym
    j = project.job(q) if q not in (None, "", 0) else src_job
    j = poses_of(project, j) or j
    sym = applied_sym(project, j)
    if j.type == "SymExpand" or (copies and j.type != "SubParticles"):
        return "C1"
    return "C1" if not re.fullmatch(r"[CD][1-9]\d*|T|O|I[1-5]?", sym) else sym


def instructions(r: dict) -> dict:
    """The exact steps for each program, for the page and IMPORT.txt. r: the run's facts."""
    from shlex import quote
    out = {}
    ctf = "" if r["no_ctf"] else " --ctf"
    if r.get("star"):
        cwd = r["out"] if r["relative"] else "any folder (the paths are absolute)"
        star = quote(str(r["star"]))            # (a path with a space or a quote: one shell word)
        sym = r.get("sym") or "C1"
        cmds = [f"relion_star_printtable {star} data_optics",
                f"relion_reconstruct --i {star} --o map.mrc{ctf} --sym {sym}" if r["kind"] == "3d" else None]
        if r["kind"] == "3d":
            # (--auto_refine with --split_random_halves runs under MPI with at least 3 ranks: a leader and one per half)
            cmds.append(f"mpirun -n 3 relion_refine_mpi --i {star} --o Refine3D/run --ref reference.mrc --ini_high 8 "
                        f"--auto_refine --split_random_halves --particle_diameter {r['diameter']:.0f} --sym {sym} "
                        f"--auto_local_healpix_order 4 --healpix_order 4 --offset_step 2 --offset_range 3 --firstiter_cc "
                        f"--zero_mask --flatten_solvent" + ctf + " --dont_combine_weights_via_disc --j 4 --gpu \"\"  "
                        "# local search from the exported poses; set the MPI ranks (at least 3) and GPUs for your machine")
        else:
            cmds.append(f"relion_refine --i {star} --o Class2D/run --K 50 --tau2_fudge 2 --iter 25 --psi_step 10 "
                        f"--offset_range 5 --offset_step 2 --particle_diameter {r['diameter']:.0f} --zero_mask --flatten_solvent"
                        + ctf + " --dont_combine_weights_via_disc --j 4 --gpu \"\"")
        cmds = [c for c in cmds if c]
        out["relion"] = dict(file=r["star"], where=cwd, steps=[
            "No Import job is needed: give this file as the input particles of any job (GUI: Input images STAR file).",
            "The protein is white, as RELION expects (no --invert_contrast)."] + _move_step(r), commands=cmds)
    if r.get("cs"):
        out["cryosparc"] = dict(file=r["cs_star"], data=r["cs_stacks"], cs=r["cs"], csg=r.get("csg"), steps=[
            "New job: Import Particle Stack.",
            f"Particle meta path: {r['cs_star']}",
            f"Particle data path: {r['cs_stacks']}",
            "Leave the voltage, Cs, amplitude contrast and pixel size empty: they are in the file.",
            "Output particles: CTF values" + (" absent (no CTF was fitted)." if r["no_ctf"] else " as here")
            + (f", 3D poses{', half sets' if r['half'] else ''}: a Homogeneous Reconstruct Only gives the map at them."
               if r["kind"] == "3d" else "; its .star import keeps no 2D poses or classes: classify again there."
               if r["kind"] == "2d" else "."),
            "Use the .star, not particles.cs: on cryoSPARC 5.0 Import Particle Stack refuses a .cs, and Import Result Group "
            "needs the .csg inside the cryoSPARC project with image paths relative to that project. The .cs and .csg are "
            "for cryosparc-tools."] + _move_step(r),
            commands=[])
    return out


def _move_step(r: dict) -> list:
    """stacks copy into the default folder: the stacks are in the job's data/NNN/export (heavy files stay purgeable
    there), linked from export/ - a folder moved with its links as they are still names the project's files."""
    d = r.get("linked_from")
    return [f"The image files are in {d}, linked from this folder: to move or send the export, copy it with the links "
            "followed (cp -rL, rsync -rL), or give out_dir for a folder that holds them itself."] if d else []


def _text(ins: dict) -> str:
    lines = []
    for k, v in ins.items():
        where = [f"Run the commands in {v['where']}."] if v.get("where") and v.get("commands") else []
        lines += ([f"== {'RELION' if k == 'relion' else 'cryoSPARC'}: {v['file']}"] + v["steps"] + where + [""]
                  + v["commands"] + [""])
    return "\n".join(lines)


@logged
def run_exportparticles(project: Project, job, log=print) -> dict:
    from .cli import _write_csg
    from .export import (chain_state, cryosparc_array, cryosparc_optics_note, relion_export_blocks, unassigned_note,
                         write_cs, _star)
    from .pipeline import no_ctf, optics_of
    job = project.job(job)
    s = settings_of(job, ExportParticlesSettings)
    t0 = time.time()
    q = job.params.get("poses")
    src_job = project.job(job.params["particles"])
    if src_job.type in TOMO:
        why = settings_refusal(project, job, s)
        if why:
            raise ValueError(why)
        return _run_tomo(project, job, src_job, t0, log)
    pj, t, kind = export_rows(project, src_job, q, s.classes, s.rejected)
    if not len(t["uid"]):                       # (before any file: an empty set wrote particles.star, then crashed)
        raise ValueError(f"no particles to export: {src_job.name} " + ("rejected none" if s.rejected else "holds none"))
    rows = (pj, t, kind)
    default_out = not s.out_dir
    out = os.path.join(job.path, "export") if default_out else project.abs(s.out_dir)
    os.makedirs(out, exist_ok=True)
    relative = s.stacks == "copy"
    st = _Stacks(project, job, out, default_out, relative, s.precision, s.keep_mrc)
    uid = np.asarray(t["uid"], np.int64)
    copy = t.get("copy")
    po = chain_state(project, pj, uid)
    fit = po["fit"]
    notes = unassigned_note(t)
    p0 = project.particles(pj, ["uid"])
    box, apix = int(p0["box"].iloc[0]), float(p0["apix"].iloc[0])
    # the sign of an import read in place is its stacks.json's, which Project.particles gives as the column `sign`
    # (per file for a join); the particle table holds none, and read from the table alone a dark-protein import was
    # exported as white: no negated copies for the .star files, corrected stacks left dark under blob/sign -1
    if "sign" in p0:
        from .jobs import match_rows
        r0 = match_rows(p0["uid"].to_numpy(np.int64), None, uid)
        sign = np.where(r0 >= 0, p0["sign"].to_numpy(np.float64)[r0.clip(0)], 1.0)
    else:
        sign = _row_values(project, pj, uid, copy, "sign", 1.0)
    dark = bool((sign != 1).any())
    if fit is not None:
        notes.append(f"Optics applied on the fly by {', '.join(po['jobs'])} (beam tilt / trefoil / magnification): their "
                     "images are not corrected in the project's stacks. "
                     + ("RELION: in the optics table (beam tilt, Zernike, magnification matrix). " if s.relion_optics ==
                        "columns" and s.format != "cryosparc" else "")
                     + ("Corrected stacks written for cryoSPARC (stacks_corrected/)." if s.format != "relion" else ""))
    from .export import _halves                 # (the half sets the files carry: a Class2D's are its half_2d)
    res = dict(out=out, relative=relative, kind=kind, no_ctf=bool(no_ctf(project, pj)),
               half=_halves(t, kind) is not None, sym=poses_sym(project, src_job, q, copy is not None),
               diameter=float(pj.params.get("particle_a") or 0.8 * box * apix))
    files = {}
    corrected_written = None
    white_written = None

    def corrected(stack, idx):
        """Corrected, white images for every row, written once (RELION corrected + cryoSPARC share them)."""
        nonlocal corrected_written
        if corrected_written is None:
            g = np.asarray(po["group"], np.int64) if fit is not None and po["group"] is not None else None
            corrected_written = write_images(project, st, "stacks_corrected", stack, idx, sign, fit, g, apix, box, log)
        return corrected_written

    def white(stack, idx):
        """Negated images of a dark-protein import, written once, for the .star files."""
        nonlocal white_written
        if white_written is None:
            white_written = write_images(project, st, "stacks_white", stack, idx, sign, None, None, apix, box, log)
            notes.append("Dark protein in the image files (an import read in place): negated copies written for the .star "
                         "files (stacks_white/)")
        return white_written

    def star_blocks(rewrite, for_cs=None):
        """(blocks, images' folder) of a .star; rewrite: its images are the corrected ones, odd optics not in its columns.
        for_cs: the .cs array this .star stands in for at cryoSPARC's import: only plain columns (a list-valued rlnEvenZernike
        crashed its Import Particle Stack, v5.0.6), the fitted Cs as in the .cs."""
        b, n = relion_export_blocks(project, job, rows, "in_stacks" if rewrite else "columns")
        if for_cs is None:
            notes.extend(x for x in n if not x.startswith("dark protein") and x not in notes)
        else:
            op = b["optics"].drop(columns=[c for c in OPTICS_COLUMNS if c in b["optics"]])
            grp = b["particles"]["rlnOpticsGroup"].to_numpy()
            if "ctf/cs_mm" in for_cs.dtype.names:            # (none without CTF: export.cryosparc_array)
                op["rlnSphericalAberration"] = [float(np.median(for_cs["ctf/cs_mm"][grp == g]))
                                                for g in op["rlnOpticsGroup"]]
            b["optics"] = op
        part = b["particles"]
        names = part["rlnImageName"].astype(str).str.split("@", n=1, expand=True)
        idx, stack = names[0].astype(int).to_numpy() - 1, names[1].to_numpy()
        if rewrite:
            paths, new, folder = *corrected(stack, idx), "stacks_corrected"
        elif dark:
            paths, new, folder = *white(stack, idx), "stacks_white"
        else:
            m = st.place(np.unique(stack), log)
            paths, new, folder = np.array([m[x] for x in stack], dtype=object), idx, "stacks"
        part["rlnImageName"] = [f"{i + 1:06d}@{x}" for i, x in zip(new, paths)]
        b["particles"] = part
        return b, folder

    if s.format in ("relion", "both"):
        b, _ = star_blocks(fit is not None and (s.relion_optics == "corrected" or dark))
        res["star"] = _star(os.path.join(out, "particles.star"), b)
        files["relion"] = res["star"]
        res["optics_groups"] = int(len(b["optics"]))
        log(f"[export] RELION: {len(b['particles']):,} rows, {res['optics_groups']} optics group(s): {res['star']}")
    if s.format in ("cryosparc", "both"):
        a = cryosparc_array(project, job, rows, images_corrected=fit is not None)
        notes += cryosparc_optics_note(project, pj, uid, star=True)
        ip = np.array([x.decode() for x in a["blob/path"]], dtype=object)
        ii = a["blob/idx"].astype(np.int64)
        rel = np.array([project.rel(x) if os.path.isabs(x) else x for x in ip], dtype=object)
        if fit is not None:
            paths, new = corrected(rel, ii)
        else:
            m = st.place(np.unique(rel), log)
            paths, new = np.array([m[x] for x in rel], dtype=object), ii
        a = _with_blobs(a, paths, new)
        res["cs"] = write_cs(os.path.join(out, "particles.cs"), a)
        groups = {g: "particles.cs" for g in {k.split("/")[0] for k in a.dtype.names if "/" in k}}
        _write_csg(os.path.join(out, "particles.csg"), "particles", "Particles", "particle", groups, len(a))
        res["csg"] = os.path.join(out, "particles.csg")
        # what cryoSPARC imports: images white (its Import Particle Stack sets blob/sign -1) and corrected, no optics columns
        b, folder = star_blocks(fit is not None, a)
        res["cs_star"] = _star(os.path.join(out, "particles_cryosparc.star"), b, relion_stacks=False)
        res["cs_stacks"] = os.path.join(out, folder)
        files.update(cryosparc=res["cs_star"], cryosparc_cs=res["cs"], cryosparc_group=res["csg"])
        log(f"[export] cryoSPARC: {len(a):,} rows: {res['cs_star']}, {res['cs']}")
    o = optics_of(project, pj)
    if res["no_ctf"]:
        notes.append("No CTF was fitted (MotionCtf ctf none): the files have no CTF values; run the other program without "
                     "CTF correction")
    elif getattr(o, "phase_flip", False):
        notes.append("This chain used phase flip only (MotionCtf ctf flip): the images are not flipped and the files hold "
                     "the fitted CTF; the other program applies it fully unless told otherwise (RELION --only_flip_phases)")
    if pj.type == "Subtract":
        notes.append(f"{pj.name}: subtracted images, poses relative to its re-centred boxes")
    if pj.type == "SubParticles":
        notes.append(f"{pj.name}: sub-particles (one row per particle and copy), each with its own pose, box and "
                     f"height-corrected defocus")
    if st.mrc.files:
        r = st.summary()
        notes.append(f"Compact particle stacks written as MRC ({st.mrc.dtype}) for the other programs: {r['mrc_files']} "
                     f"files, {r['mrc_gb']:.2f} GB in {r['mrc_folder']}"
                     + (" (kept for later exports; the storage card clears them)" if st.keep_mrc else "")
                     + (f", {r['mrc_copied_gb']:.2f} GB copied into the export" if r.get("mrc_copied_gb") else ""))
    for sub in ("stacks", "stacks_corrected", "stacks_white"):     # (folders made as links to data/NNN/export)
        if relative and os.path.islink(os.path.join(out, sub)):
            res["linked_from"] = os.path.join(job.data_path, "export")
    ins = instructions(res)
    with open(os.path.join(out, "IMPORT.txt"), "w", encoding="utf-8") as f:
        f.write(_text(ins))
    for x in notes:
        log(f"[export] {x}")
    summ = dict(particles=int(len(uid)), images=int(len(np.unique(uid))), box=box, apix=round(apix, 4),
                box_a=round(box * apix, 1), poses=kind or "none", half_sets=bool(res["half"]),
                classes=int(len(np.unique(t["cls"][np.asarray(t["cls"]) >= 0]))) if "cls" in t else 0, source=src_job.name, images_of=pj.name,
                stacks=("written as MRC from compact stacks" if st.converted else "copied" if relative else "linked")
                + (" + corrected" if corrected_written is not None else ""), **st.summary(),
                optics="none" if fit is None else "on the fly", relion_optics=s.relion_optics if fit is not None else "",
                optics_groups=res.get("optics_groups", 1), folder=project.rel(out), files={k: project.rel(v) for k, v in files.items()},
                import_steps=ins, notes=notes, seconds=round(time.time() - t0, 1),
                **({"warnings": [x for x in notes if x.startswith(("Optics", "Dark", "cryoSPARC:", "No CTF", "This chain"))]}
                   if notes else {}))
    from .validation import carried
    v_ = carried(project, q if q not in (None, "", 0) else src_job) if kind == "3d" else None
    if v_ is not None:                  # the half-set history of the poses going out: no claim from a job without one
        summ["validation"] = v_
    project.set_status(job, "finished", summ)
    return summ


def tomo_instructions(project: Project, src_job, star: str, opt: str) -> dict:
    """The RELION 5 steps of a tomography export, for the page and IMPORT.txt, with the export's own values:
    relion_tomo_reconstruct_particle's box, crop and binning (its options --b, required, --crop, --bin) as
    the stacks were cut; relion_refine --ios with the particle diameter and symmetry of the job, a local search from
    its poses (a pose job; healpix order 4, about 3.7 deg, from the start) or the global search of a first refinement
    (an extraction), starting at a resolution the job reached (twice its resolution, at least 10 A; 40 A without one)."""
    from .star import read_star
    from .tomo_refine import extraction_of
    ex = extraction_of(project, src_job)
    box, crop, binning = int(ex.params.get("box") or 0), int(ex.params.get("crop") or 0), float(ex.params.get("bin") or 1)
    crop = crop if 0 < crop <= box else box
    optics = read_star(star).get("optics")
    apix = float(optics["rlnImagePixelSize"].iloc[0]) if optics is not None and len(optics) else 0.0
    posed = src_job.type != "TomoExtract"
    sym = str(src_job.params.get("sym") or "C1") if posed else "C1"
    dia = float(src_job.params.get("diameter_a") or 0) if posed else 0.0
    dia = dia or round(0.8 * crop * apix)
    res = float((project.summary_of(src_job) or {}).get("resolution_a") or 0) if posed else 0.0
    ini = round(max(10.0, 2 * res)) if res > 0 else 40
    from shlex import quote
    q_opt = quote(str(opt))                     # (a path with a space or a quote: one shell word)
    search = ("--healpix_order 4 --auto_local_healpix_order 4 --sigma_ang 2 --offset_range 3 --offset_step 1"
              if posed else "--healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2")
    return dict(relion=dict(file=opt, where="any folder (the paths are absolute)", steps=[
        "No Import job is needed: give this optimisation set to a RELION 5 subtomogram job (Refine3D, Reconstruct "
        "particle, CTF refinement or Bayesian polishing for tomography); it names the particles, tomograms and, where "
        "there are any, the particles' motion.",
        f"Particles: {star}.",
        f"Stacks: box {box}, cropped to {crop}, binning {binning:g} ({apix:.3f} A per pixel)."
        + ("" if posed else " The particles have no refined poses: the refinement below searches every orientation.")],
        commands=[
        f"relion_tomo_reconstruct_particle --i {q_opt} --o reconstruct/ --b {box} --crop {crop} --bin {binning:g} "
        f"--sym {sym}",
        f"mpirun -n 3 relion_refine_mpi --ios {q_opt} --o Refine3D/run --ref reconstruct/merged.mrc --auto_refine "
        f"--split_random_halves --particle_diameter {dia:.0f} --sym {sym} --ini_high {ini} {search} --firstiter_cc "
        "--zero_mask --flatten_solvent --ctf --pad 2 --dont_combine_weights_via_disc --j 4 --gpu \"\"  "
        "# set the MPI ranks (at least 3) and GPUs for your machine"]))


def _run_tomo(project: Project, job, src_job, t0: float, log=print) -> dict:
    """A tomography particles job's RELION 5 files (export.export: the same writer as the API and MCP), and
    IMPORT.txt in this job's export/."""
    from .export import export
    from .star import read_star
    rep: dict = {}
    star = export(project, src_job, "relion", report=rep)
    opt = os.path.join(os.path.dirname(star), "optimisation_set.star")
    out = os.path.join(job.path, "export")
    os.makedirs(out, exist_ok=True)
    ins = tomo_instructions(project, src_job, star, opt)
    with open(os.path.join(out, "IMPORT.txt"), "w", encoding="utf-8") as f:
        f.write(_text(ins))
    n = len(read_star(star).get("particles", []))
    notes = list(rep.get("notes") or [])
    log(f"[export] RELION 5: {n:,} particles of {src_job.name}: {project.rel(opt)}")
    from .tomo_refine import extraction_of
    summ = dict(particles=int(n), source=src_job.name, images_of=extraction_of(project, src_job).name,
                poses="3d" if src_job.type != "TomoExtract"
                else "none", folder=project.rel(os.path.dirname(star)),
                files=dict(relion=project.rel(star), relion_optimisation_set=project.rel(opt)), import_steps=ins,
                notes=notes, seconds=round(time.time() - t0, 1), **({"warnings": notes} if notes else {}))
    project.set_status(job, "finished", summ)
    return summ


def key(s: dict) -> str:
    if not s.get("particles"):
        return ""
    return f"{s['particles']:,} ptcls · " + " + ".join(k for k in ("relion", "cryosparc") if k in (s.get("files") or {}))


def spec():
    """The ExportParticles entry of jobs.registry()."""
    from .jobs import _IMPORTED, _PARTICLES, _POSES_CLS
    from .jobspec import Input, JobSpec
    return JobSpec("ExportParticles", "particles of any job as RELION .star / cryoSPARC .cs files, with their poses, "
                   "half sets, classes, CTF and fitted optics, and the commands that import them",
                   ExportParticlesSettings,
                   (Input("particles", _PARTICLES + ("Class2D",) + TOMO, kind="particles",
                          doc="the particles: an Extract, Select, 2D / 3D alignment job, CtfRefine, Polish, one class; "
                              "or tomography particles (TomoExtract, TomoRefine3D, TomoReconstructParticle): RELION 5"),
                    Input("poses", _POSES_CLS + _IMPORTED, optional=True, kind="poses",
                          doc="other poses than the particles job's own (default: its own; none: no poses)")),
                   exportparticles_job, run_exportparticles, key=key, holds=())

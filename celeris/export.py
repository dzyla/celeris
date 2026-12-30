# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION / cryoSPARC files for a job, on request (docs/project-design.md, "Compatibility").

    export(project, job, "relion")      Import: movies.star; MotionCtf: corrected_micrographs.star +
                                        micrographs_ctf.star; Pick: autopick.star + Coordinates/; a particle job
                                        (Extract, Polish, CtfRefine, Subtract) or an alignment job (Class2D, Select,
                                        InitialModel, Refine3D, HeteroRefine, Class3D, LocalRefine, SymExpand,
                                        ImportParticles): particles.star
    export(project, job, "cryosparc")   the same particle / alignment jobs: particles.cs (blob, CTF, location,
                                        alignments2D / alignments3D; uid = Celeris particle uid)

An alignment job's particles are the images its shifts are relative to (Project.aligned_particles: e.g. a Refine3D's
particles job), one row per pose (an expanded job: per copy, the image shared). 3D poses: rlnAngleRot/Tilt/Psi (RELION
Euler, image = A @ volume), rlnOriginX/YAngst = -shift, rlnRandomSubset = half + 1, rlnClassNumber = class + 1 (3D
classes); cryoSPARC alignments3D/pose = rotation vector of A^T, shift = -shift / pixel size, split = half. 2D (Class2D,
a Select of it): rlnAnglePsi = -psi, origin = -shift (cli.py), alignments2D with cli.CS_POSE_SIGN / CS_SHIFT_SIGN.
CtfRefine: its defocus with the poses of the refinement it refined. Phase shift (rlnPhaseShift) and optics groups
(rlnOpticsGroup; an imported set's optics table) are written where the particles have them. Filament segments (a
Pick job's filament mode): rlnHelicalTubeID = filament_id (per micrograph), rlnHelicalTrackLengthAngst = track_len_a,
rlnAnglePsiPrior = psi_prior_deg as is (a 3D Euler psi in RELION's convention, like rlnAnglePsi of 3D poses: not the 2D
-psi rule), rlnAngleTiltPrior 90, rlnAnglePsiFlipRatio 0.5 (the filament's polarity is not known).

Particles without a class (class -1: StatePathway's "no state", any class job's unassigned rows) keep their row in
both formats, never a wrapped value: RELION rlnClassNumber 0 (1-based classes; 0 is RELION's own "no class", as its
autopick files write it), cryoSPARC (class is uint32, 0-based, no "none") class = one past the highest class in the
file with class_posterior 0 - the flag: an assigned class's posterior is never 0. sources.py reads both back as -1, and
the export notes how many there are (`unassigned_note`).

Paths in .star files are relative to the project directory: run RELION there. Particles are stored with white
protein (RELION's --invert_contrast). cryoSPARC needs blob/sign -1 for them: our D2 set particles imported with +1
refined to an inverted map (skew -5.5) at 7 A; with -1 to 4.76 A, positive density (cryoSPARC v5.0.6 NU refinement).
An import read in place with dark protein (particles column sign -1): blob/sign +1; RELION has no such column, so the
ExportParticles job writes such images negated (exportjob.py) and export() warns.

Optics of a CtfRefine (optics.py's model, m(k) = env sin(chi(k) + even(k)) exp(i odd(k)) V(A^T M k)). RELION
(4.0's model, Zivanov et al. 2020; signs checked by relion_reconstruct on simulated images,
scripts/export_optics_check.py):
V(A^T M k) with rlnMagMat = M, the CTF and every Zernike phase at q = M k, -sin(gamma) with gamma + rlnEvenZernike.
So images corrected on the fly (polish.particle_optics) are written as optics-table columns, images untouched: the
mapping is that of optics.correct_images (a corrected image's frequency is q): defocus by transform_defocus, as every
reader of those particles does; the odd phase at q, phi(M^-1 q), coma as rlnBeamTiltX / Y, trefoil in rlnOddZernike;
the k^4 phase at q exactly as engine.quartic_phase has it, as rlnEvenZernike (RELION's radial polynomials have lower
order terms: cancelled with the lower Zernike coefficients, relion_even_zernike). One optics group per input group x
exposure group. A chain's corrections replace an imported set's own optics columns (the fits measured the total).
The other way (ImportParticles relion_optics apply, optics.relion_import): the star's beam tilt / odd Zernike as our odd
phase phi(k) = phi_R(M k) per group, M as the magnification, the even Zernike's u^4 part as Optics.even_u4 and its s^2 /
constant parts in each particle's defocus / phase shift, the defocus put in the detector's frame (M^-1): the first
pending correction of every reader, so this export writes them back as they came (scripts/import_optics_check.py).
cryoSPARC: the same per-group values in its optics fields (ctf/tilt_A, ctf/trefoil_A, ctf/anisomag; the k^4 phase in
ctf/cs_mm + ctf/tetra_A: cryosparc_even_fields), through optics.cryosparc_odd / cryosparc_even (signs and factors of the
odd and even terms and ctf/anisomag measured black-box: optics.py). A plain export(job, "cryosparc") writes the odd
phase and magnification there, the images as they are; ExportParticles writes corrected stacks instead (the safe way),
the even fields in both. Orders beyond what the fields hold (odd 5, even 6) keep their least-squares lower-order part
(noted)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .project import PARTICLE_JOBS, Job, Project, _atomic
from .star import write_star


def _optics(project: Project, job: Job, image_apix: float | None = None, image_size: int | None = None):
    from .pipeline import optics_of
    o = optics_of(project, job) if job.type != "Import" else None
    mc = next((project.job(d) for d in project.lineage(job) if project.job(d).type == "MotionCtf"), None)
    p = mc.params if mc else {}
    row = dict(rlnOpticsGroupName="opticsGroup1", rlnOpticsGroup=1,
               rlnMicrographOriginalPixelSize=p.get("apix", 1.0),
               rlnVoltage=o.voltage_kv if o else p.get("kv", 300.0), rlnSphericalAberration=o.cs_mm if o else 2.7,
               rlnAmplitudeContrast=o.q0 if o else 0.1)
    if mc is not None:
        row["rlnMicrographPixelSize"] = p["apix"] * p["bin"]
    if image_apix:
        row.update(rlnImagePixelSize=image_apix, rlnImageSize=image_size, rlnImageDimensionality=2,
                   rlnCtfDataAreCtfPremultiplied=0)
    ex = project.ancestor(job, "Extract") if job.type != "Import" else None
    groups = (ex.params.get("optics_groups") if ex is not None else None) or []
    if image_apix and groups:                        # an imported set's optics groups (beam tilt, aberrations ...): one
        rows = []                                    # group too - its columns are the images' aberrations
        for g in groups:
            r = dict(row, **{k: v for k, v in g.items() if v is not None})
            r.update(rlnImagePixelSize=image_apix, rlnImageSize=image_size, rlnImageDimensionality=2,
                     rlnCtfDataAreCtfPremultiplied=0)
            if len(groups) == 1:                     # (no per-particle column then: every particle is group 1)
                r["rlnOpticsGroup"] = 1
            rows.append(r)
        return pd.DataFrame(rows)
    return pd.DataFrame([row])


def _star(path, blocks, relion_stacks: bool = True):
    """A .star of the blocks; relion_stacks: the particles' rlnImageName in RELION's form (star.relion_stack_names:
    a .mrc stack as n@file.mrc:mrcs) - not for a .star meant for cryoSPARC's import."""
    from .star import relion_stack_names
    part = blocks.get("particles") if isinstance(blocks, dict) else None
    if relion_stacks and part is not None and "rlnImageName" in part:
        part = part.copy()
        part["rlnImageName"] = relion_stack_names(part["rlnImageName"])
        blocks = dict(blocks, particles=part)
    _atomic(path, lambda t: write_star(t, blocks))
    return path


def export(project: Project, job, fmt: str, precision: str = "float16", mrc_dir: str = "", keep_mrc: bool = False,
           report: dict | None = None) -> str:
    """A job's particles / micrographs as RELION .star or cryoSPARC .cs files (recorded: export.files). Returns the
    path written. Tomography particle jobs (TOMO_RELION_JOBS): their RELION 5 files (relion/particles.star ...); a
    series-layout extraction's per-particle stacks are written first, after the disk check (tomo_extract.NoRoom). Compact particle stacks (particlestore) are named as MRC stacks written for the export:
    precision float16 (values beyond its range: float32) or float32; into mrc_dir (default: stacks_mrc/ beside the
    file written), or with keep_mrc into the stacks' jobs' data/NNN/stacks_mrc (kept for later exports, a cache the
    storage card clears). report (a dict) gets mrc_files / mrc_gb / mrc_folder ... when MRC stacks were named."""
    from .particlestore import MrcCopies, check_precision
    job = job if isinstance(job, Job) else project.job(job)
    check_precision(precision)
    fmt = fmt.lower()
    folder = None if keep_mrc else (project.abs(mrc_dir) if mrc_dir else
                                    os.path.join(os.path.dirname(job.out("particles.star")), "stacks_mrc"))
    mc = MrcCopies(folder, precision)
    notes: list = []                             # (plain sentences on what the receiving program will not reproduce)
    out = _export(project, job, fmt, mc, notes)
    if mc.files:
        print(f"[export] {mc.note()}", flush=True)
    if report is not None:
        report.update(mc.summary())
        if notes:
            report["notes"] = notes
    from . import audit, integrity
    audit.record(project, "export.files", job, format=fmt, path=integrity._key(project, out) if out else out,
                 **({"mrc": mc.summary()} if mc.files else {}))
    return out


TOMO_RELION_JOBS = ("TomoExtract", "TomoRefine3D", "TomoReconstructParticle")   # RELION 5 tomography (2D stacks)


def _export(project: Project, job, fmt: str, mc=None, notes: list | None = None) -> str:
    if job.type in TOMO_RELION_JOBS:             # subtomograms as 2D tilt stacks: RELION 5 only
        if fmt != "relion":
            raise ValueError(f"{job.type} jobs are exported to RELION 5 only (fmt relion): cryoSPARC has no tilt-stack "
                             "particles")
        if job.type == "TomoExtract":            # (a series job: its per-particle stacks, after the disk check)
            from .tomo_extract import export_relion
        else:
            from .tomo_refine import export_relion
        return export_relion(project, job, log=lambda m: print(m, flush=True), notes=notes)
    if job.type in PARTICLE_JOBS + ALIGNMENT_JOBS + ("SymExpand",):
        from .jobs import refuse_refocused       # (refocused images carry their CTF: the files would name them plain,
        refuse_refocused(project, f"a {fmt} export", [job.id], always=True)   # and the CTF be applied again)
    if fmt == "relion":
        fn = dict(Import=_relion_movies, MotionCtf=_relion_micrographs, Pick=_relion_picks,
                  SymExpand=_relion_symexpand, Starred=_relion_starred).get(job.type)
        if fn is None and job.type not in PARTICLE_JOBS + ALIGNMENT_JOBS:
            raise ValueError(f"{job.type} jobs are not exported (RELION: Import, MotionCtf, Starred, Pick, "
                             f"{', '.join(PARTICLE_JOBS + ALIGNMENT_JOBS)}, SymExpand)")
        if fn is None or fn is _relion_symexpand:              # (the ones naming particle stacks)
            return (fn or _relion_particles)(project, job, mc)
        return fn(project, job)
    if fmt == "cryosparc":
        if job.type not in PARTICLE_JOBS + ALIGNMENT_JOBS + ("SymExpand",):
            raise ValueError(f"cryoSPARC export is for particle and alignment jobs ({', '.join(PARTICLE_JOBS)}, "
                             f"{', '.join(ALIGNMENT_JOBS)}, SymExpand); cryoSPARC imports movies / micrographs itself")
        return _cryosparc_particles(project, job, mc)
    raise ValueError(f"export format {fmt!r}: relion or cryosparc")


ALIGNMENT_JOBS = ("Class2D", "Select", "InitialModel", "Refine3D", "HeteroRefine", "Class3D", "LocalRefine",
                  "ImportParticles", "Reconstruct", "Sieve", "ParticleSets")
_POSE_COLS = ("rot", "tilt", "psi", "shift_x_a", "shift_y_a")


def _halves(t: dict, kind) -> np.ndarray | None:
    """The rows' half sets (0 / 1): a refinement's "half", or for 2D alignments the half sets the classification used
    (Class2D's "half_2d": by filament for segments) - the output row's parity named other halves (a selection's rows
    are not the classified indices) and could put one filament in both. None: not known."""
    if "half" in t:
        return np.asarray(t["half"]).astype(np.int64) % 2
    if kind == "2d" and "half_2d" in t:
        return np.asarray(t["half_2d"]).astype(np.int64) % 2
    return None


def _column_from(project, ex, uid: np.ndarray, name: str):
    """A per-particle column of the Extract job ex (e.g. an imported set's phase_shift) for these uids, or None."""
    if ex is None or name not in project.table(ex, "particles").columns:
        return None
    t = project.table(ex, "particles").read(["uid", name])
    o = np.argsort(t["uid"])
    pos = np.clip(np.searchsorted(t["uid"][o], uid), 0, len(o) - 1)
    ok = t["uid"][o][pos] == uid
    return np.where(ok, t[name][o][pos], _MISSING.get(name, 1))


_MISSING = dict(phase_shift=np.nan, ctf_bfactor=0.0, ctf_scale=1.0)   # _column_from's value for a particle not there


def ctf_extra(project, p, ex, uid: np.ndarray) -> dict:
    """The particles' phase shift (deg), CTF B-factor (A^2) and scale beyond the defocus: the job's own columns
    (CtfRefine phase_shift / bfactor, carried on by Polish / Subtract / ParticleSets), else its extraction's (an
    imported set's), as arrays; a name missing from both is left out."""
    out = {}
    for name in ("phase_shift", "ctf_bfactor", "ctf_scale"):
        v = p[name].to_numpy(np.float64) if name in p else _column_from(project, ex, uid, name)
        if v is not None:
            out[name] = np.where(np.isfinite(v), v, 1.0 if name == "ctf_scale" else 0.0)
    return out


def _optics_groups(project, job, p, ex, uid: np.ndarray):
    """The input's optics group of each particle (from 1), or None. A CtfRefine's own column optics_group is its exposure
    group, an index from 0 into its odd terms (polish._groups_of): not an optics group of the files - written as one
    it made rlnOpticsGroup 0, and hid an imported set's groups."""
    if job.type == "Extract" and "optics_group" in p:    # (only an import's Extract has the column as optics groups;
        return p["optics_group"].to_numpy()              # a table derived from a CtfRefine's may carry its exposure group)
    og = _column_from(project, ex, uid, "optics_group")
    if og is None and "movie_id" in p:                   # the beam-tilt groups of the movies' Import jobs
        mg = movie_optics_groups(project, p["movie_id"].to_numpy(np.int64))
        og = None if mg is None else mg[0]
    return og


def movie_optics_groups(project, movie_ids):
    """(optics group from 1 of each row, group names, per group the RELION optics values given) from the beam-tilt
    groups of the movies' Import jobs (beamtilt.py), or None when they have fewer than two."""
    from .beamtilt import movie_groups
    mid = np.asarray(movie_ids, np.int64)
    um, inv = np.unique(mid, return_inverse=True)
    r = movie_groups(project, um) if len(um) else None
    if r is None:
        return None
    used, g = np.unique(r["group"][inv], return_inverse=True)
    if len(used) < 2:
        return None
    return g.astype(np.int64) + 1, [r["names"][i] for i in used], [r["optics"][i] for i in used]


def aligned_rows(project: Project, job: Job, rejected: bool = False):
    """(particle job whose images the rows are, poses table (dict of arrays, one row per pose: uid, copy, rot / tilt /
    psi, shift_x_a / shift_y_a, half, cls, maxprob ... as the job has them) or None, kind "3d" / "2d" / None).
    rejected: a Select's rejected particles instead of its kept ones."""
    from .jobs import pose_particles
    if job.type in PARTICLE_JOBS:
        t = project.table(job, "particles").read()
        if job.type == "CtfRefine" and job.params.get("refine"):   # its defocus with the refinement's poses
            rj = project.job(job.params["refine"])
            if project.aligned_particles(rj).id == job.params.get("particles"):
                from .ctfrefine import class_output
                if class_output(job):               # one class: the poses it fitted at (its class, best copy)
                    from .jobs import refinement_poses
                    q = refinement_poses(project, rj, int(job.params["cls"]))
                else:
                    q = project.table(rj, "particles").read()
                if "copy" in t and "copy" in q and not class_output(job):      # images and poses per symmetry copy
                    row = pd.MultiIndex.from_arrays([np.asarray(q["uid"], np.int64), np.asarray(q["copy"], np.int64)]
                                                    ).get_indexer(pd.MultiIndex.from_arrays(
                                                        [np.asarray(t["uid"], np.int64), np.asarray(t["copy"], np.int64)]))
                else:
                    o = np.argsort(q["uid"], kind="stable")
                    pos = np.clip(np.searchsorted(q["uid"][o], t["uid"]), 0, len(o) - 1)
                    row = np.where(q["uid"][o][pos] == t["uid"], o[pos], -1)
                hit = row >= 0
                t = {k: v[hit] for k, v in t.items()}
                # the refinement's poses also where the images' table has its own (a Subtract carries the poses it
                # subtracted at: older than the refinement's)
                for k in _POSE_COLS + ("half", "cls"):
                    if k in q:
                        t[k] = q[k][row[hit]]
        kind = "3d" if all(k in t for k in _POSE_COLS) else None
        return job, t, kind
    if job.type == "Select":
        src = project.job(job.params["source"])
        uids = project.selected_uids(job, rejected=rejected)
        if src.type in PARTICLE_JOBS or "psi" not in project.table(src, "particles").columns:
            ex = src if src.type in PARTICLE_JOBS else project.ancestor(src, PARTICLE_JOBS)
            return ex, dict(uid=np.asarray(uids, np.int64)), None
        pj, t, kind = aligned_rows(project, src)
        keep = np.isin(t["uid"], uids)
        return pj, {k: v[keep] for k, v in t.items()}, kind
    if job.type == "ParticleSets":                  # its particles in the job holding their images, with the poses it kept
        own = project.table(job, "particles").read()
        ex = project.job(job.params["source"])
        if job.params.get("poses") in (None, "", 0):
            t = {k: v for k, v in own.items() if k != "movie"}
            if "subset" in t:                       # its subsets as classes (RELION rlnClassNumber, cryoSPARC class)
                t["cls"] = np.asarray(t.pop("subset"), np.int64) - 1
            return ex, t, None
        pj0, t, kind = aligned_rows(project, project.job(job.params["poses"]))
        keep = np.isin(t["uid"], own["uid"])
        t = {k: v[keep] for k, v in t.items()}
        if kind and pj0.id != ex.id and len(t["uid"]):
            # the shifts are relative to the poses' own particle job; images cut elsewhere (a Polish: aligned centre +
            # its displacement) need the centre difference, as ExportParticles' explicit poses get it - without it a
            # ParticleSets of Polish -> Refine3D wrote its shift twice
            from .jobs import _centres, polish_track_offsets
            u, c = np.asarray(t["uid"], np.int64), t.get("copy")
            ce = None if "copy" not in project.table(ex, "particles").columns else c
            d = _centres(project, pj0, u, c) - _centres(project, ex, u, ce)
            off = polish_track_offsets(project, ex, u, ce, pj0)      # an older Polish: its refined centres
            if off is not None:
                d = d + off
            t = dict(t, shift_x_a=np.asarray(t["shift_x_a"], np.float64) + d[:, 0],
                     shift_y_a=np.asarray(t["shift_y_a"], np.float64) + d[:, 1])
        return ex, t, kind
    t = project.table(job, "particles").read()
    kind = "3d" if all(k in t for k in _POSE_COLS) else "2d" if "psi" in t else None
    return pose_particles(project, job), t, kind


def _particle_rows(project, job, rows=None):
    """The particle-job blocks of an alignment job's rows (optics, particles with celUid / celCopy) and its poses.
    rows: (particle job, poses table, kind) instead of aligned_rows(job)."""
    from .jobs import match_rows
    pj, t, kind = rows if rows is not None else aligned_rows(project, job)
    b = relion_particle_blocks(project, pj)
    part = b["particles"]
    row = match_rows(part["celUid"].to_numpy(np.int64), part["celCopy"].to_numpy(np.int64) if "celCopy" in part
                     else None, np.asarray(t["uid"], np.int64), t.get("copy"))
    if (row < 0).any():
        raise ValueError(f"{pj.name} lacks {int((row < 0).sum())} particles of {job.name}")
    df = part.iloc[row].reset_index(drop=True)
    if "copy" in t and "celCopy" not in df:
        df["celCopy"] = np.asarray(t["copy"], np.int64)
    b["particles"] = df
    return b, t, kind


def _group_optics(project, job, movie_ids):
    """(rlnOpticsGroup per movie, optics table) with the movies' beam-tilt groups (one row each), else (1, one row)."""
    opt = _optics(project, job)
    mg = movie_optics_groups(project, movie_ids)
    if mg is None:
        return 1, opt
    from .beamtilt import relion_rows
    return mg[0], pd.DataFrame(relion_rows(opt.iloc[0].to_dict(), mg[1], mg[2]))


def _relion_movies(project, job):
    mv = project.movies(job)
    og, opt = _group_optics(project, job, mv["id"].to_numpy(np.int64))
    return _star(job.out("movies.star"),
                 {"optics": opt, "movies": pd.DataFrame(
                     dict(rlnMicrographMovieName=mv["path"], rlnOpticsGroup=og))})


def _micrograph_phase(meta):
    """RELION micrograph columns. A measured zero participates in limits, an absent value does not."""
    phases = [m.get("phase_shift_deg") for m in meta]
    if any(v is not None for v in phases):
        return {"rlnPhaseShift": np.asarray(phases, dtype=float)}
    return {}


def _relion_micrographs(project, job, movies=None, into=None, prefix=""):
    """A MotionCtf job's micrographs as RELION files (movies: only these movie ids; into: written in that job's folder,
    named prefix + the usual names - a Starred job's set)."""
    mi = project.micrographs(job, movies)
    into = into or job
    import json
    meta = [json.loads(m) for m in mi["meta"]]
    og, opt = _group_optics(project, job, mi["movie_id"].to_numpy(np.int64))
    # rlnAccumMotionTotal: pixels of the movie, binned or not, as RELION's own motion correction writes it (measured:
    # a movie drifting 2 px per frame over 12 frames at 2 A/px gives 21.93 with bin 1 and bin 2; its label text says A)
    base = dict(rlnMicrographName=mi["path"], rlnOpticsGroup=og,
                rlnAccumMotionTotal=[(m.get("motion_path_a") or 0) / job.params["apix"] for m in meta])
    _star(into.out(prefix + "corrected_micrographs.star"), {"optics": opt, "micrographs": pd.DataFrame(base)})
    if str(job.params.get("ctf") or "fit") == "none":   # no CTF fitted: no micrographs_ctf.star (RELION: --ctf No)
        return into.out(prefix + "corrected_micrographs.star")
    ctf = pd.DataFrame(dict(base, rlnDefocusU=mi["defocus_u"], rlnDefocusV=mi["defocus_v"],
                            rlnCtfAstigmatism=mi["defocus_u"] - mi["defocus_v"], rlnDefocusAngle=mi["defocus_angle"],
                            rlnCtfFigureOfMerit=[m.get("ctf_score") or 0 for m in meta],
                            rlnCtfMaxResolution=mi["ctf_fit_res"], **_micrograph_phase(meta)))
    return _star(into.out(prefix + "micrographs_ctf.star"), {"optics": opt, "micrographs": ctf})


def _relion_starred(project, job):
    """A Starred job's micrographs (those of its MotionCtf job) as RELION's micrographs_ctf.star (starred.relion)."""
    from .starred import relion
    return relion(project, job)


def _relion_picks(project, job):
    mics = project.micrographs(job.params["micrographs"]).set_index("movie_id")
    rows = []
    for r in project.pick_table(job).itertuples():
        z = project.picks(job, r.movie_id)
        k = z["keep"]
        m = mics.loc[r.movie_id]
        cpath = os.path.join(job.path, "Coordinates", r.subdir or "", r.stem + "_autopick.star")
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        d = dict(rlnCoordinateX=z["xy_a"][k, 0] / m["apix"], rlnCoordinateY=z["xy_a"][k, 1] / m["apix"],
                 rlnAutopickFigureOfMerit=z["score"][k], rlnClassNumber=0, rlnAnglePsi=-999.0)
        if all(c in z for c in ("filament_id", "psi_prior_deg", "track_len_a")) and np.any(z["filament_id"][k] > 0):
            n = int(k.sum())                         # filament segments: RELION's helical columns (as ExportPicks)
            d.update(rlnHelicalTubeID=np.asarray(z["filament_id"][k]).astype(int), rlnAngleTiltPrior=np.full(n, 90.0),
                     rlnAnglePsiPrior=np.asarray(z["psi_prior_deg"][k]),
                     rlnHelicalTrackLengthAngst=np.asarray(z["track_len_a"][k]),
                     rlnAnglePsiFlipRatio=np.full(n, 0.5))
        _star(cpath, {"": pd.DataFrame(d)})
        rows.append(dict(rlnMicrographName=m["path"], rlnMicrographCoordinates=project.rel(cpath)))
    return _star(job.out("autopick.star"), {"coordinate_files": pd.DataFrame(rows)})


def relion_particle_blocks(project, job) -> dict:
    p = project.particles(job)
    if not len(p):                                   # (before any column: an empty table has none - KeyError 'x_a')
        from .miclimits import no_particles_message
        raise ValueError(no_particles_message(project, job))
    part = pd.DataFrame({
        "rlnCoordinateX": p["x_a"] / p["mic_apix"], "rlnCoordinateY": p["y_a"] / p["mic_apix"],
        "rlnImageName": [f"{i + 1:06d}@{s}" for i, s in zip(p["slice"], p["stack"])],
        "rlnMicrographName": p["mic_path"], "rlnOpticsGroup": 1,
        "rlnDefocusU": p["defocus_u"], "rlnDefocusV": p["defocus_v"], "rlnDefocusAngle": p["defocus_angle"],
        "rlnCtfMaxResolution": p["ctf_fit_res"], "rlnAutopickFigureOfMerit": p["score"]})
    if pd.to_numeric(part["rlnCtfMaxResolution"], errors="coerce").isna().all():   # imported particles: no CTF fit
        part = part.drop(columns="rlnCtfMaxResolution")
    from .pipeline import no_ctf
    if no_ctf(project, job):                         # MotionCtf ctf none: no CTF columns (RELION then has none either)
        part = part.drop(columns=[c for c in ("rlnDefocusU", "rlnDefocusV", "rlnDefocusAngle", "rlnCtfMaxResolution")
                                  if c in part])
    # phase shift (phase plate) and optics group of an imported set, also for the particle jobs made from it
    ex = project.ancestor(job, "Extract")
    uid = p["uid"].to_numpy(np.int64)
    xc = ctf_extra(project, p, ex, uid)
    for col, name in (("rlnPhaseShift", "phase_shift"), ("rlnCtfBfactor", "ctf_bfactor"),
                      ("rlnCtfScalefactor", "ctf_scale")):
        v = xc.get(name)
        if v is not None:
            part[col] = v
    og = _optics_groups(project, job, p, ex, uid)
    mg = None
    if og is not None and _column_from(project, ex, uid[:1], "optics_group") is None \
            and not (job.type == "Extract" and "optics_group" in p):
        mg = movie_optics_groups(project, p["movie_id"].to_numpy(np.int64))     # (the movies' beam-tilt groups)
    if og is not None:
        part["rlnOpticsGroup"] = np.asarray(og).astype(np.int64)
    # filament segments (a Pick job's filament mode): RELION's helical columns
    fid = p["filament_id"].to_numpy() if "filament_id" in p else _column_from(project, ex, uid, "filament_id")
    if fid is not None:
        part["rlnHelicalTubeID"] = np.asarray(fid).astype(np.int64)
        for col, name in (("rlnHelicalTrackLengthAngst", "track_len_a"), ("rlnAnglePsiPrior", "psi_prior_deg")):
            v = p[name].to_numpy(np.float64) if name in p else _column_from(project, ex, uid, name)
            if v is not None:
                part[col] = np.asarray(v, np.float64)
        part["rlnAngleTiltPrior"] = 90.0
        part["rlnAnglePsiFlipRatio"] = 0.5
    # membrane picks (Pick membrane): the outward normal of the membrane next to each particle (Class2D
    # membrane_psi_sigma_deg turns it upwards in the class frame)
    mn = p["membrane_normal_deg"].to_numpy(np.float64) if "membrane_normal_deg" in p else \
        _column_from(project, ex, uid, "membrane_normal_deg")
    if mn is not None:
        part["celMembraneNormalDeg"] = np.asarray(mn, np.float64)
    part["celUid"] = uid
    part["celMovie"] = p["movie_id"].to_numpy()
    if "sign" in p and (p["sign"].to_numpy() != 1).any():   # an import read in place, protein dark in its files: the
        part["celSign"] = p["sign"].to_numpy(np.float32)       # particle source negates them as it reads (job_source)
    if "copy" in p:                                  # symmetry-expanded copies (Subtract): (uid, copy) is the key
        part["celCopy"] = p["copy"].to_numpy().astype(np.int64)
    opt = _optics(project, job, float(p["apix"].iloc[0]), int(p["box"].iloc[0]))
    if mg is not None:                               # one row per beam-tilt group, named after it (its given values)
        from .beamtilt import relion_rows
        opt = pd.DataFrame(relion_rows(opt.iloc[0].to_dict(), mg[1], mg[2]))
    elif og is not None:                             # a row for every group the particles name
        have = set(opt["rlnOpticsGroup"].astype(int))
        extra = [dict(opt.iloc[0].to_dict(), rlnOpticsGroup=int(g), rlnOpticsGroupName=f"opticsGroup{int(g)}")
                 for g in np.unique(part["rlnOpticsGroup"]) if int(g) not in have]
        if extra:
            opt = pd.concat([opt, pd.DataFrame(extra)], ignore_index=True)
    return {"optics": opt, "particles": part}


def relion_pose_blocks(project, job, rows=None) -> dict:
    """RELION blocks (optics, particles) of a particle or alignment job's rows with their poses (module docstring).
    rows: (particle job, poses table, kind) instead of aligned_rows(job)."""
    b, t, kind = _particle_rows(project, job, rows)
    df = b["particles"]
    if kind == "3d":
        df["rlnAngleRot"], df["rlnAngleTilt"], df["rlnAnglePsi"] = (np.asarray(t[k], np.float64)
                                                                    for k in ("rot", "tilt", "psi"))
    elif kind == "2d":
        df["rlnAnglePsi"] = (-np.asarray(t["psi"], np.float64) + 180.0) % 360.0 - 180.0
    if kind:
        df["rlnOriginXAngst"] = -np.asarray(t["shift_x_a"], np.float64)
        df["rlnOriginYAngst"] = -np.asarray(t["shift_y_a"], np.float64)
    if "cls" in t:
        df["rlnClassNumber"] = relion_class(t["cls"])
    h = _halves(t, kind)
    if h is not None:
        df["rlnRandomSubset"] = h + 1
    if "maxprob" in t:
        df["rlnMaxValueProbDistribution"] = np.asarray(t["maxprob"], np.float64)
    if "copy" in t and "celCopy" in df:
        df["celCopy"] = np.asarray(t["copy"], np.int64)
    return b


# ---------------------------------------------------------------------------------------- optics in RELION's terms
_RELION_OPTICS = ("rlnBeamTiltX", "rlnBeamTiltY", "rlnOddZernike", "rlnEvenZernike", "rlnMagMat00", "rlnMagMat01",
                  "rlnMagMat10", "rlnMagMat11")


def _vector(v) -> str:
    return "[" + ",".join(f"{float(x):.10g}" for x in v) + "]"


def relion_even_zernike(a: float, b: float, c: float, d: float, e: float) -> list:
    """rlnEvenZernike (9 values, RELION's order Z(0,0) Z(2,-2) Z(2,0) Z(2,2) Z(4,-4) Z(4,-2) Z(4,0) Z(4,2) Z(4,4); s in
    1/A, not on a unit disk) of the phase s^4 (a + b cos 2t + c sin 2t + d cos 4t + e sin 4t): Z(4,0) = 6 s^4 - 6 s^2 + 1
    and Z(4,2) = (4 s^4 - 3 s^2) cos 2t, so their s^2 and constant parts are cancelled with the lower terms."""
    return [a / 3, 3 * c / 4, a / 2, 3 * b / 4, e, c / 4, a / 6, b / 4, d]


def relion_even_values(even, ctf_mag, o) -> list | None:
    """rlnEvenZernike of what engine.quartic_phase adds to the CTF phase beyond RELION's own Cs term (even: (5 u^4
    coefficients, s_max) or None, ctf_mag: its N), at RELION's frequency q = the corrected image's; None when nothing."""
    import dataclasses
    import math
    import torch
    from .engine import quartic_phase
    if even is None and not ctf_mag:
        return None
    opt = dataclasses.replace(o, even_u4=tuple(even[0]) if even else (), even_s_max=float(even[1]) if even else 0.0,
                              ctf_mag=tuple(ctf_mag or ()))
    s_ref = float(even[1]) if even else 1 / 3.0
    r, th = np.meshgrid(np.linspace(0.1, 1.0, 12) * s_ref, np.linspace(0, 2 * np.pi, 48, endpoint=False))
    sx, sy = torch.as_tensor((r * np.cos(th)).ravel()), torch.as_tensor((r * np.sin(th)).ravel())
    cs = o.cs_mm * 1e7
    k2 = 0.5 * math.pi * cs * o.wavelength ** 3
    off = (-k2 * (sx * sx + sy * sy) ** 2 - quartic_phase(opt, sx, sy)).numpy()      # gamma's offset: chi = -gamma
    u4, t = (r.ravel() / s_ref) ** 4, th.ravel()
    B = np.stack([u4, u4 * np.cos(2 * t), u4 * np.sin(2 * t), u4 * np.cos(4 * t), u4 * np.sin(4 * t)], 1)
    if even and len(even[0]) > 5:                   # 6th order (even_zernike 6): every term, numerically
        from .optics import basis_np, even_order, zernike, zernike_index
        x, y = (r * np.cos(th)).ravel(), (r * np.sin(th)).ravel()
        N = even_order(3 + len(even[0]))
        Z = np.stack([zernike(n, m, np.hypot(x, y), np.arctan2(y, x)) for n, m in zernike_index(N, False)], 1)
        z = np.linalg.lstsq(Z, off, rcond=None)[0]           # gamma's offset = sum z Z (as relion_even_zernike)
        return None if np.abs(off).max() < 1e-3 else [float(v) for v in z]
    c = np.linalg.lstsq(B, off, rcond=None)[0]
    if np.abs(c).max() < 1e-3:
        return None
    return relion_even_zernike(*(c / s_ref ** 4))


def odd_at_q(fit, g: int) -> tuple:
    """((coma x, coma y, trefoil cos, trefoil sin), rad at u = s / s_max = 1 in the basis u^2 (ux, uy), ux^3 - 3 ux uy^2,
    3 ux^2 uy - uy^3; the largest phase (rad, |q| <= s_max) they leave out) of fit's applied odd phase in exposure group
    g at the frequency q = M k of RELION's and cryoSPARC's CTF: phi(M^-1 q) (optics.correct_images' phase at k).
    Homogeneous cubics stay in the span (nothing left out); higher orders (odd_zernike 5): their least-squares cubic
    part."""
    from .optics import _odd_np, basis_np, odd_order
    M = np.asarray(fit.mag, np.float64)
    Mi = np.linalg.inv(M)
    sm = float(fit.s_max)
    r, th = np.meshgrid(np.linspace(0.1, 1.0, 12), np.linspace(0, 2 * np.pi, 48, endpoint=False))
    qx, qy = (r * np.cos(th)).ravel() * sm, (r * np.sin(th)).ravel() * sm
    kx, ky = Mi[0, 0] * qx + Mi[0, 1] * qy, Mi[1, 0] * qx + Mi[1, 1] * qy
    c = _odd_np(fit.odd[g]).copy()
    c[:2] = 0.0                                                  # (the shift terms are not applied)
    N = odd_order(len(c))
    ph = basis_np(kx, ky, sm, N, True) @ c
    B = basis_np(qx, qy, sm, 3, True)[:, 2:]                     # coma x, y; trefoil cos 3t, sin 3t
    d = np.linalg.lstsq(B, ph, rcond=None)[0]
    return d, float(np.abs(ph - B @ d).max())


def relion_odd_values(fit, g: int, o) -> tuple:
    """(tilt x, tilt y (mrad), trefoil cos, trefoil sin (rad A^3)) of fit's applied odd phase in exposure group g, at
    RELION's frequency q = M k (odd_at_q)."""
    d, _ = odd_at_q(fit, g)
    sm = float(fit.s_max)
    cs = o.cs_mm * 1e7
    f = 2 * np.pi * cs * o.wavelength ** 2 * sm ** 3
    # beam tilt with the opposite sign to the phase: scripts/export_optics_check.py (relion_reconstruct, FSC to the truth
    # 6-2.6 A: this sign 0.9999, the other 0.24, no tilt 0.68); trefoil as it is (0.9999, 0.54, 0.85). Cs = 0: RELION's
    # beam tilt makes no phase either (its coma is f x tilt), so none is written
    tx, ty = (-d[0] / f * 1e3, -d[1] / f * 1e3) if f != 0 else (0.0, 0.0)
    return tx, ty, d[2] / sm ** 3, d[3] / sm ** 3


def relion_odd_zernike(fit, g: int, o) -> tuple:
    """(tilt x, tilt y (mrad), rlnOddZernike list) of fit's applied odd phase in exposure group g at RELION's q = M k:
    relion_odd_values for the 6-term basis ([0, 0, trefoil sin, 0, 0, trefoil cos]); a higher order (odd_zernike 5), or
    Cs = 0 (a cryoSPARC set's coma: optics.relion_row_from_cryosparc), puts its axial coma into the beam tilt as there
    (none at Cs = 0) and the rest into a Zernike vector of that order (exact: the phase
    refitted at q in our basis, then in RELION's Zernike polynomials, optics.zernike_from_odd)."""
    from .optics import _odd_np, _polar, basis_np, odd_order, zernike_from_odd
    c = _odd_np(fit.odd[g])
    if len(c) <= 6 and o.cs_mm != 0:        # (Cs = 0: RELION's beam tilt makes no phase, the coma goes in Z(3, +-1))
        tx, ty, tc, ts = relion_odd_values(fit, g, o)
        return tx, ty, [0.0, 0.0, ts, 0.0, 0.0, tc]
    M = np.asarray(fit.mag, np.float64)
    Mi = np.linalg.inv(M)
    sm = float(fit.s_max)
    N = odd_order(len(c))
    qx, qy = _polar(sm, 12, 48)
    kx, ky = Mi[0, 0] * qx + Mi[0, 1] * qy, Mi[1, 0] * qx + Mi[1, 1] * qy
    c = c.copy()
    c[:2] = 0.0                                                  # (the shift terms are not applied)
    d = np.linalg.lstsq(basis_np(qx, qy, sm, N, True), basis_np(kx, ky, sm, N, True) @ c, rcond=None)[0]
    cs = o.cs_mm * 1e7
    f = 2 * np.pi * cs * o.wavelength ** 2 * sm ** 3
    tx, ty = (-d[2] / f * 1e3, -d[3] / f * 1e3) if f != 0 else (0.0, 0.0)
    if f != 0:
        d[2] = d[3] = 0.0                                        # (in the beam tilt)
    z = zernike_from_odd(d, sm)
    return tx, ty, [float(v) for v in z]


def chain_state(project, pj, uid) -> dict:
    """What a particle job's images need besides their stacks (polish.particle_optics): fit (composed OpticsFit of the
    on-the-fly CtfRefines, or None), group (each row's index into its odd terms), even, ctf_mag; chain: CtfRefines
    corrected anywhere up the chain (an imported set's optics columns no longer hold)."""
    from .polish import optics_chain, particle_optics
    po = particle_optics(project, pj, np.asarray(uid, np.int64))
    po["chain"] = [cj.name for cj, _ in optics_chain(project, pj)]
    return po


def apply_relion_optics(project, pj, b: dict, mode: str = "columns") -> list:
    """The optics of pj's images into RELION's blocks b (in place); mode columns: the images as they are in the stacks,
    with optics-table columns; in_stacks: the images corrected for the odd phase and magnification by the caller
    (only the CTF's k^4 phases are left to say). Returns notes for the log."""
    from .optics import transform_defocus
    from .pipeline import optics_of
    part, opt = b["particles"], b["optics"]
    uid = part["celUid"].to_numpy(np.int64)
    po = chain_state(project, pj, uid)
    notes = []
    if po["chain"] or po.get("imported"):
        # (an import that applied its RELION optics: they are in fit / even / the defocus now - the input's columns
        # would apply them twice)
        opt = opt.drop(columns=[c for c in _RELION_OPTICS if c in opt])
    fit, even, mag = po["fit"], po["even"], po["ctf_mag"]
    if fit is None and even is None and not mag:
        b["optics"] = opt
        return notes
    o = optics_of(project, pj)
    if fit is not None and "rlnDefocusU" in part:              # the CTF's defocus at q = M k (as export.job_source)
        du, dv, an = transform_defocus(part["rlnDefocusU"].to_numpy(np.float64), part["rlnDefocusV"].to_numpy(np.float64),
                                       part["rlnDefocusAngle"].to_numpy(np.float64), fit.mag)
        part["rlnDefocusU"], part["rlnDefocusV"], part["rlnDefocusAngle"] = du, dv, an
    even_z = relion_even_values(even, mag, o)
    rows = []
    if fit is not None and mode == "columns":
        g = np.asarray(po["group"], np.int64) if len(fit.odd) > 1 else np.zeros(len(part), np.int64)
        og = part["rlnOpticsGroup"].to_numpy(np.int64)
        pairs, new = np.unique(np.stack([og, g], 1), axis=0, return_inverse=True)
        part["rlnOpticsGroup"] = np.asarray(new).reshape(-1) + 1
        for i, (og_, g_) in enumerate(pairs):
            r = opt[opt["rlnOpticsGroup"].astype(int) == int(og_)].iloc[0].to_dict()
            tx, ty, zo = relion_odd_zernike(fit, int(g_), o)
            M = fit.mag
            # a group's own name when it is one exposure group (the beam-tilt groups of an import), else numbered
            name = str(r.get("rlnOpticsGroupName") or "") if (pairs[:, 0] == og_).sum() == 1 else ""
            r.update(rlnOpticsGroup=i + 1, rlnOpticsGroupName=name or f"opticsGroup{i + 1}", rlnBeamTiltX=tx, rlnBeamTiltY=ty,
                     rlnOddZernike=_vector(zo), rlnMagMat00=M[0][0], rlnMagMat01=M[0][1],
                     rlnMagMat10=M[1][0], rlnMagMat11=M[1][1])
            rows.append(r)
        opt = pd.DataFrame(rows)
        notes.append(f"RELION optics columns from {', '.join(po['jobs'])}: {len(rows)} optics group(s), beam tilt "
                     + "; ".join(f"{r['rlnBeamTiltX']:+.3f}, {r['rlnBeamTiltY']:+.3f}" for r in rows[:6])
                     + f" mrad, magnification {[round(float(x), 5) for row in fit.mag for x in row]}")
    if even_z is not None:
        opt = opt.copy()
        opt["rlnEvenZernike"] = _vector(even_z)
        notes.append("RELION: the fitted even aberrations written as rlnEvenZernike")
    b["optics"], b["particles"] = opt, part
    return notes


def relion_export_blocks(project, job, rows=None, mode: str = "columns") -> tuple:
    """(blocks, notes) of a job's rows as a star file holds them: optics applied, Celeris's own columns left out."""
    rows = rows if rows is not None else aligned_rows(project, job)
    b = relion_pose_blocks(project, job, rows)
    notes = apply_relion_optics(project, rows[0], b, mode)
    p = b["particles"]
    if "celSign" in p:
        notes.append("dark protein in these image files (an import read in place): RELION expects white protein; the "
                     "ExportParticles job writes them negated")
    expanded = "celCopy" in p and (p["celCopy"] > 0).any()
    b["particles"] = p.drop(columns=[c for c in ("celUid", "celMovie", "celSign") + (() if expanded else ("celCopy",)) if c in p])
    return b, notes


def _relion_particles(project, job, mc=None):
    b, notes = relion_export_blocks(project, job)
    for n in notes:
        print(f"[export] {n}", flush=True)
    return _star(job.out("particles.star"), _mrc_images(project, job, b, mc))


def _relion_symexpand(project, job, mc=None):
    """A SymExpand job as relion_particle_symmetry_expand writes it: one row per copy, the particle's image (same
    rlnImageName), the expanded angles (rlnAngleRot/Tilt/Psi, image = A @ volume as RELION), rlnOriginX/YAngst = -shift
    (relative to the particle job's box centres), rlnRandomSubset = the particle's half + 1; celCopy keeps the copy
    number (RELION ignores the column; (uid, copy) is the row's key). The rows go through relion_export_blocks as any
    particle job's (the optics of an on-the-fly CtfRefine behind them in the optics table, the defocus in its frame),
    by image, then copy (relion_particle_symmetry_expand's order)."""
    from .jobs import match_rows
    pj, t, kind = aligned_rows(project, job)
    part = relion_particle_blocks(project, pj)["particles"]
    row = match_rows(part["celUid"].to_numpy(np.int64), None, np.asarray(t["uid"], np.int64))
    if (row < 0).any():
        raise ValueError(f"{pj.name} lacks particles of {job.name}")
    o = np.lexsort((np.asarray(t["copy"]), row))
    b, notes = relion_export_blocks(project, job, (pj, {k: np.asarray(v)[o] for k, v in t.items()}, kind))
    for n in notes:
        print(f"[export] {n}", flush=True)
    b["particles"]["celCopy"] = np.asarray(t["copy"])[o].astype(np.int64)
    return _star(job.out("particles.star"), _mrc_images(project, job, b, mc))


def size_known(project, job, part: float) -> bool:
    """Whether a particle job's size (part, A) is one: not none (the mask then 0.8 x the box) nor an import's box
    fallback (ImportParticles particle_a 0: 0.6 x the box, jobs.size_from_box) - refinecore.search_start_res."""
    if not part or part <= 0:
        return False
    try:
        from .jobs import size_from_box
        return size_from_box(project, job) is None
    except Exception:                               # noqa: BLE001 - unknown: not a size
        return False


def job_source(job_dir: str, uids=None, reset=(), **kw):
    """Particles of an Extract job folder as a particle source (RelionSource over the project's own table; no
    file is written). Its parts carry celUid (the Celeris particle uid) and celMovie. uids: only these particles
    (e.g. a Select job's). reset: optics families the reader drops from the chain (a CtfRefine's reset_*:
    optics.reset_terms)."""
    from .sources import RelionSource
    job_dir = os.path.abspath(job_dir).rstrip("/")
    root = os.path.dirname(os.path.dirname(job_dir))
    project = Project(root)
    job = project.job(os.path.relpath(job_dir, root))
    if job.type not in PARTICLE_JOBS:
        from .sources import SourceError
        raise SourceError(f"{job.dir} is not an Extract or Polish job")
    from .clearing import stack_owner, state, info, blocked_text      # stacks cleared to free space (Disk space page):
    own = stack_owner(project, job)                                    # said before the reader opens a missing file
    if own is not None and state(own) and (info(own).get("kinds") or {}).get("particles"):
        raise ValueError(blocked_text([dict(name=own.name, what_text="particle stacks",
                                            bytes=info(own).get("bytes", 0))], job.name))
    src = RelionSource(relion_particle_blocks(project, job), project_dir=root, **kw)
    if "celSign" in src.parts:                       # an import read in place with dark protein: white as read
        src.sign = src.parts["celSign"].to_numpy(np.float32)
    from .pipeline import optics_of
    try:                                             # the CTF mode of its micrographs (MotionCtf ctf): flip -> every
        o = optics_of(project, job)                  # particle job phase-flips only; none -> no CTF columns above
    except ValueError:
        o = None
    if o is not None:
        src.optics.phase_flip = o.phase_flip and not src.optics.no_ctf
        src.optics.no_ctf = src.optics.no_ctf or o.no_ctf
    src.kind = "celeris"
    src.path = job_dir
    if job.params.get("refocus"):                    # Extract refocus: the engine loader windows and whitens (refocused)
        src.refocused = dict(window=float(job.params["refocus"]))    # (Extract: 2 / 3; Polish: its window / box)
    if uids is not None:
        keep = np.flatnonzero(np.isin(src.parts["celUid"].to_numpy(), np.asarray(uids, np.int64)))
        src.subset(keep)
    _refuse_purged(project, job, src)
    # mask: the particle (longest dimension) plus 25 %, so its ends stay clear of the soft edge
    # (pipeline.particle_size: particle_a 0 = 1.3 x the Pick job's diameter; nothing known: 0.8 of the box, never 0 - a
    # Class2D with mask 0 failed in engine._iter_settings, ZeroDivisionError)
    from .pipeline import particle_size
    box_a = float(job.params.get("box_a_used") or 0)
    part = particle_size(project, job)
    src.mask_diameter_a = min(1.25 * part, 0.95 * box_a) if part > 0 else (0.8 * box_a or 200.0)
    src.mask_diameter_known = size_known(project, job, part)
    apply_particle_optics(project, job, src, reset)
    return src


def _refuse_purged(project, job, src):
    """Particles whose stacks a purge moved out (storage.quarantine, the Best micrographs page) cannot be read: say
    which and what to do, instead of a missing-file error halfway through loading."""
    from .storage import purged_rows
    try:
        rows = [r for r in purged_rows(project) if r["kind"] == "stack"]
    except Exception:                                # noqa: BLE001 - an older catalog: nothing purged
        return
    if not rows or not len(src.parts):
        return
    gone = {os.path.realpath(r["path"]): r["tag"] for r in rows}
    with project._db() as c:
        ch = c.execute("SELECT movie_id, stack_path FROM chunks WHERE job_id=?", (job.id,)).fetchall()
    hit = {int(m): gone[os.path.realpath(project.abs(p))] for m, p in ch if p and os.path.realpath(project.abs(p)) in gone}
    if not hit:
        return
    on = np.isin(src.parts["celMovie"].to_numpy(np.int64), np.fromiter(hit, np.int64))
    if on.any():
        raise ValueError(f"{int(on.sum()):,} of these particles lie on {len({m for m in hit})} micrographs whose particle "
                         f"stacks of {job.name} were purged ({', '.join(sorted(set(hit.values())))}): restore that "
                         f"quarantine on its Best micrographs page, or use a particle subset without them (the page's "
                         f"Make particle subset)")


def apply_particle_optics(project, job, src, reset=()):
    """Optics a CtfRefine applies on the fly, or an ImportParticles of a RELION star with relion_optics apply
    (polish.particle_optics): the source's images are corrected as they are read (src.optics_fix, src.optics_fix_group:
    engine's loader), its defocus taken to the corrected frame, and the even aberrations go into its Optics
    (engine.ctf_2d)."""
    import dataclasses
    from .polish import particle_optics
    po = particle_optics(project, job, lambda: src.parts["celUid"].to_numpy(np.int64), reset)
    if po["fit"] is not None:
        from .optics import transform_defocus
        src.optics_fix, src.optics_fix_group = po["fit"], np.asarray(po["group"], np.int64)
        c = np.asarray(src.ctf, np.float64)
        du, dv, an = transform_defocus(c[:, 0], c[:, 1], c[:, 2], po["fit"].mag)
        src.ctf = np.array(src.ctf, copy=True)
        src.ctf[:, 0], src.ctf[:, 1], src.ctf[:, 2] = du, dv, an
    if po["even"] is not None:
        src.optics = dataclasses.replace(src.optics, even_u4=tuple(po["even"][0]), even_s_max=po["even"][1])
    if po["ctf_mag"] is not None:
        src.optics = dataclasses.replace(src.optics, ctf_mag=po["ctf_mag"])
    return src


_A3D = [("alignments3D/split", "<u4"), ("alignments3D/shift", "<f4", (2,)), ("alignments3D/pose", "<f4", (3,)),
        ("alignments3D/psize_A", "<f4"), ("alignments3D/error", "<f4"), ("alignments3D/error_min", "<f4"),
        ("alignments3D/resid_pow", "<f4"), ("alignments3D/slice_pow", "<f4"), ("alignments3D/image_pow", "<f4"),
        ("alignments3D/cross_cor", "<f4"), ("alignments3D/alpha", "<f4"), ("alignments3D/alpha_min", "<f4"),
        ("alignments3D/weight", "<f4"), ("alignments3D/pose_ess", "<f4"), ("alignments3D/shift_ess", "<f4"),
        ("alignments3D/class_posterior", "<f4"), ("alignments3D/class", "<u4"), ("alignments3D/class_ess", "<f4")]


def relion_class(cls) -> np.ndarray:
    """rlnClassNumber of 0-based classes: class + 1, and 0 (no class) for -1 (module docstring)."""
    c = np.asarray(cls).astype(np.int64)
    return np.where(c < 0, 0, c + 1)


def cryosparc_class(cls, posterior=None):
    """(class, class_posterior) of 0-based classes for a .cs: unassigned rows (-1) get one past the highest class and
    posterior 0 (module docstring); posterior: the rows' own (maxprob) or 1."""
    c = np.asarray(cls).astype(np.int64)
    post = np.ones(len(c), np.float32) if posterior is None else np.array(posterior, np.float32, copy=True)
    none = c < 0
    if none.any():
        c = np.where(none, int(c.max()) + 1 if (~none).any() else 0, c)
        post[none] = 0.0
    return c.astype(np.uint32), post


def unassigned_note(t) -> list:
    """A note when some rows have no class (module docstring), else []."""
    if "cls" not in t:
        return []
    c = np.asarray(t["cls"]).astype(np.int64)
    k = int((c < 0).sum())
    if not k:
        return []
    top = int(c.max()) + 1 if (c >= 0).any() else 0
    return [f"{k:,} particles have no class (-1): RELION rlnClassNumber 0; cryoSPARC class {top} (one past the last) with "
            f"class_posterior 0"]


def _copy_uid(uid: np.ndarray, copy) -> np.ndarray:
    """cryoSPARC uids of symmetry-expanded rows: the particle's uid for copy 0, else mixed with the copy number (unique,
    the same on every export)."""
    u = np.asarray(uid).astype(np.uint64)
    if copy is None:
        return u
    with np.errstate(over="ignore"):
        return u ^ (np.asarray(copy).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))


def cryosparc_optics_note(project, pj, uid, star: bool = False) -> list:
    """What a .cs of these particles cannot say (module docstring), for the log. star: also what
    particles_cryosparc.star (ExportParticles: the file cryoSPARC's Import Particle Stack reads) cannot - only the
    spherical aberration of the even terms."""
    po = chain_state(project, pj, uid)
    out = []
    if po["even"] is None:
        return out
    e, sm = np.asarray(po["even"][0], np.float64), float(po["even"][1])
    if len(e) > 5 and np.abs(e[5:]).sum() > 0.05:
        out.append(f"cryoSPARC: the 6th-order even aberrations (up to {np.abs(e[5:]).sum():.2f} rad at {1 / sm:.2f} A) "
                   f"have no field in the .cs: only their 4th-order part is in ctf/cs_mm and ctf/tetra_A")
    if star and (np.hypot(e[1], e[2]) > 0.05 or np.hypot(e[3], e[4]) > 0.05):
        out.append(f"cryoSPARC: 4th-order astigmatism {np.hypot(e[1], e[2]):.2f} rad and tetrafoil "
                   f"{np.hypot(e[3], e[4]):.2f} rad at {1 / sm:.2f} A are in particles.cs (ctf/tetra_A) but NOT in "
                   f"particles_cryosparc.star, which carries only the spherical aberration: run cryoSPARC's Global CTF "
                   f"Refinement for them after an import of the .star")
    return out


def cryosparc_even_fields(po, o) -> tuple:
    """(ctf/cs_mm, ctf/tetra_A) of the k^4 part of the CTF phase a reader of these particles uses (engine.quartic_phase
    with the chain's even terms and ctf_mag: chain_state's), at the frequency of the images as corrected (= cryoSPARC's
    q): Cs and the four tetra_A terms span every quartic, so 4th-order astigmatism, tetrafoil and a Cs error all go in.
    6th-order terms (even_zernike 6) do not: their least-squares quartic part (cryosparc_optics_note says so)."""
    if po["even"] is None and not po.get("ctf_mag"):
        return float(o.cs_mm), [0.0] * 4
    import dataclasses
    import torch
    from .engine import quartic_phase
    from .optics import cryosparc_even
    even = po["even"]
    opt = dataclasses.replace(o, even_u4=tuple(even[0]) if even else (), even_s_max=float(even[1]) if even else 0.0,
                              ctf_mag=tuple(po.get("ctf_mag") or ()))
    s_ref = float(even[1]) if even else 1 / 3.0
    r, th = np.meshgrid(np.linspace(0.1, 1.0, 12) * s_ref, np.linspace(0, 2 * np.pi, 48, endpoint=False))
    sx, sy = (r * np.cos(th)).ravel(), (r * np.sin(th)).ravel()
    ph = quartic_phase(opt, torch.as_tensor(sx), torch.as_tensor(sy)).numpy()
    return cryosparc_even(ph, sx, sy, o)


def _cryosparc_odd_fields(a, fit, group, o, name: str):
    """ctf/tilt_A, trefoil_A and anisomag of the rows of a (in place) from fit's applied odd phase and magnification
    (images not corrected: cryoSPARC applies them, at q = M k as its CTF): each (input exposure group, fit group) pair
    one ctf/exp_group_id (cryoSPARC keeps these fields constant within one)."""
    from .optics import cryosparc_odd
    n = len(a)
    g = np.asarray(group, np.int64) if group is not None and len(fit.odd) > 1 else np.zeros(n, np.int64)
    pairs, new = np.unique(np.stack([a["ctf/exp_group_id"].astype(np.int64), g], 1), axis=0, return_inverse=True)
    new = np.asarray(new).reshape(-1)
    a["ctf/exp_group_id"] = (new + 1).astype(np.uint32)
    left = 0.0
    for i, (_, g_) in enumerate(pairs):
        d, rest = odd_at_q(fit, int(g_))
        tilt, tref = cryosparc_odd(d, fit.s_max, o)
        a["ctf/tilt_A"][new == i] = tilt
        a["ctf/trefoil_A"][new == i] = tref
        left = max(left, rest)
    a["ctf/anisomag"] = (np.asarray(fit.mag, np.float64) - np.eye(2)).ravel()
    if left > 0.05:
        print(f"[export] {name}: odd aberrations beyond 3rd order (up to {left:.2f} rad at {1 / fit.s_max:.2f} A) have no "
              f"cryoSPARC field: only their 3rd-order part is in the .cs", flush=True)


def cryosparc_array(project, job, rows=None, images_corrected: bool = False) -> np.ndarray:
    """The .cs table of a job's rows. images_corrected: the caller's stacks hold the images corrected for the on-the-fly
    optics (ctf defocus in their frame). Otherwise the on-the-fly optics go into cryoSPARC's fields (beam tilt,
    trefoil, magnification: _cryosparc_odd_fields); the even ones (Cs, tetra_A) in both cases."""
    from .cli import _A2D, CS_POSE_SIGN, CS_SHIFT_SIGN
    from .jobs import match_rows
    from .optics import transform_defocus
    from .pipeline import optics_of
    pj, t, kind = rows if rows is not None else aligned_rows(project, job)
    p = project.particles(pj)
    row = match_rows(p["uid"].to_numpy(np.int64), p["copy"].to_numpy(np.int64) if "copy" in p else None,
                     np.asarray(t["uid"], np.int64), t.get("copy"))
    if (row < 0).any():
        raise ValueError(f"{pj.name} lacks {int((row < 0).sum())} particles of {job.name}")
    p = p.iloc[row].reset_index(drop=True)
    copy = t.get("copy", p["copy"].to_numpy() if "copy" in p else None)
    o = optics_of(project, pj)
    n = len(p)
    blen = max(len(project.abs(s).encode()) for s in p["stack"].unique()) + 1      # (bytes: the fields hold UTF-8)
    mlen = max(len(project.abs(s).encode()) for s in p["mic_path"].unique()) + 1
    uid_ = p["uid"].to_numpy(np.int64)
    po = chain_state(project, pj, uid_)
    fit = po["fit"]
    dt = [("uid", "<u8"), ("blob/path", f"S{blen}"), ("blob/idx", "<u4"), ("blob/shape", "<u4", (2,)),
          ("blob/psize_A", "<f4"), ("blob/sign", "<f4"), ("blob/import_sig", "<u8"),
          ("ctf/type", "S8"), ("ctf/exp_group_id", "<u4"), ("ctf/accel_kv", "<f4"), ("ctf/cs_mm", "<f4"),
          ("ctf/amp_contrast", "<f4"), ("ctf/df1_A", "<f4"), ("ctf/df2_A", "<f4"), ("ctf/df_angle_rad", "<f4"),
          ("ctf/phase_shift_rad", "<f4"), ("ctf/scale", "<f4"), ("ctf/scale_const", "<f4"), ("ctf/shift_A", "<f4", (2,)),
          ("ctf/tilt_A", "<f4", (2,)), ("ctf/trefoil_A", "<f4", (2,)), ("ctf/tetra_A", "<f4", (4,)),
          ("ctf/anisomag", "<f4", (4,)), ("ctf/bfactor", "<f4"),
          ("location/micrograph_uid", "<u8"), ("location/exp_group_id", "<u4"), ("location/micrograph_path", f"S{mlen}"),
          ("location/micrograph_shape", "<u4", (2,)), ("location/micrograph_psize_A", "<f4"),
          ("location/center_x_frac", "<f4"), ("location/center_y_frac", "<f4")]
    dt = dt + (_A3D if kind == "3d" else _A2D if kind == "2d" else [])
    a = np.zeros(n, dtype=dt)
    a["uid"] = _copy_uid(p["uid"].to_numpy(), copy)
    a["blob/path"] = [project.abs(s).encode() for s in p["stack"]]
    a["blob/idx"] = p["slice"]
    a["blob/shape"] = np.stack([p["box"], p["box"]], 1)
    a["blob/psize_A"] = p["apix"]
    # white protein: cryoSPARC -1 (module docstring); dark in the file (an import read in place): +1
    a["blob/sign"] = -1.0 if "sign" not in p or images_corrected else -p["sign"].to_numpy(np.float32)
    a["ctf/type"] = b"imported"                             # as cryoSPARC's Import Particle Stack writes (scale_const 0)
    du_, dv_, an_ = p["defocus_u"].to_numpy(float), p["defocus_v"].to_numpy(float), p["defocus_angle"].to_numpy(float)
    if fit is not None:                                     # cryoSPARC's CTF is at q = M k (optics.CS_OPTICS), as
        du_, dv_, an_ = transform_defocus(du_, dv_, an_, fit.mag)   # the corrected images' (images_corrected)
    cs_mm, tetra = cryosparc_even_fields(po, o)
    a["ctf/accel_kv"], a["ctf/cs_mm"], a["ctf/amp_contrast"] = o.voltage_kv, cs_mm, o.q0
    a["ctf/tetra_A"] = tetra
    a["ctf/df1_A"], a["ctf/df2_A"] = du_, dv_
    a["ctf/df_angle_rad"] = np.radians(an_)
    a["ctf/scale"] = 1.0
    a["ctf/scale_const"] = 0.0
    # ctf/anisomag: 0 = none (real .cs files: 0 by default, ~0.01 once refined, so a deviation from the identity)
    a["location/micrograph_uid"] = p["movie_id"].to_numpy().astype(np.uint64)
    a["location/micrograph_path"] = [project.abs(s).encode() for s in p["mic_path"]]
    a["location/micrograph_shape"] = np.stack([p["mic_ny"], p["mic_nx"]], 1)
    a["location/micrograph_psize_A"] = p["mic_apix"]
    a["location/center_x_frac"] = p["x_a"] / (p["mic_nx"] * p["mic_apix"])
    a["location/center_y_frac"] = p["y_a"] / (p["mic_ny"] * p["mic_apix"])
    ex = project.ancestor(pj, "Extract")
    uid = p["uid"].to_numpy(np.int64)
    xc = ctf_extra(project, p, ex, uid)
    if "phase_shift" in xc:
        a["ctf/phase_shift_rad"] = np.radians(xc["phase_shift"])
    if "ctf_bfactor" in xc:                                 # (sources.py reads them back as RELION's B and scale)
        a["ctf/bfactor"] = xc["ctf_bfactor"]
    if "ctf_scale" in xc:
        a["ctf/scale"] = xc["ctf_scale"]
    og = _optics_groups(project, pj, p, ex, uid)
    a["ctf/exp_group_id"] = 1 if og is None else np.asarray(og).astype(np.uint32)
    if fit is not None and not images_corrected:            # the odd phase and magnification as cryoSPARC's fields
        _cryosparc_odd_fields(a, fit, po["group"], o, pj.name)
    a["location/exp_group_id"] = a["ctf/exp_group_id"]
    if kind:
        psize = p["apix"].to_numpy(np.float64)
        sh = np.stack([np.asarray(t["shift_x_a"], np.float64), np.asarray(t["shift_y_a"], np.float64)], 1)
        g = "alignments3D" if kind == "3d" else "alignments2D"
        a[f"{g}/psize_A"] = psize
        h = _halves(t, kind)
        a[f"{g}/split"] = (h if h is not None else np.arange(n) % 2).astype(np.uint32)
        a[f"{g}/class_posterior"] = np.asarray(t["maxprob"], np.float32) if "maxprob" in t else 1.0
        if "cls" in t:
            a[f"{g}/class"], a[f"{g}/class_posterior"] = cryosparc_class(t["cls"], t.get("maxprob"))
            for x in unassigned_note(t):
                print(f"[export] {x}", flush=True)
        a[f"{g}/alpha"] = 1.0
        a[f"{g}/weight"] = 1.0
        if kind == "3d":
            import torch
            from scipy.spatial.transform import Rotation
            from .abinitio import euler_to_matrix
            A = euler_to_matrix(*(torch.as_tensor(np.asarray(t[k], np.float64)) for k in ("rot", "tilt", "psi")))
            a[f"{g}/pose"] = Rotation.from_matrix(A.double().numpy().transpose(0, 2, 1)).as_rotvec()
            a[f"{g}/shift"] = -sh / psize[:, None]
        else:
            a[f"{g}/pose"] = CS_POSE_SIGN * np.deg2rad(np.asarray(t["psi"], np.float64))
            a[f"{g}/shift"] = CS_SHIFT_SIGN * sh / psize[:, None]
    if o.no_ctf:                                            # MotionCtf ctf none: no ctf/ fields (a reader takes their
        keep = [k for k in a.dtype.names if not k.startswith("ctf/")]   # presence for a CTF: defocus 0, Cs 2.7 mm);
        b = np.zeros(n, dtype=[(k, a.dtype[k].base.str, a.dtype[k].shape) for k in keep])  # the exposure groups stay
        for k in keep:                                                                     # in location/
            b[k] = a[k]
        a = b
    return a


def write_cs(path: str, a: np.ndarray) -> str:
    def w(t):
        with open(t, "wb") as f:
            np.save(f, a)
    _atomic(path, w)
    return path


def _cryosparc_particles(project, job, mc=None):
    rows = aligned_rows(project, job)
    a = cryosparc_array(project, job, rows)
    for n in cryosparc_optics_note(project, rows[0], np.asarray(rows[1]["uid"], np.int64)):
        print(f"[export] {n}", flush=True)
    paths = [x.decode() for x in a["blob/path"]]
    m = _mrc_paths(project, job, paths, mc)
    if any(m[x] != x for x in m):                    # compact stacks: MRC copies (cryoSPARC reads MRC)
        new = [str(m[x]).encode() for x in paths]
        n = max(len(x) for x in new) + 1
        dt = [(k, f"S{n}") if k == "blob/path" else (k, a.dtype[k].base.str, a.dtype[k].shape) if a.dtype[k].shape
              else (k, a.dtype[k].str) for k in a.dtype.names]
        b = np.zeros(len(a), dtype=dt)
        for k in a.dtype.names:
            b[k] = new if k == "blob/path" else a[k]
        a = b
    return write_cs(job.out("particles.cs"), a)


def _mrc_paths(project, job, paths, mc=None) -> dict:
    """{path (as given): the path to name}: compact stacks (particlestore, .npy) by their MRC copies (mc: a
    particlestore.MrcCopies; None: stacks_mrc/ beside job's files, float16), MRC stacks as they are."""
    from .particlestore import MrcCopies, is_compact
    paths = list(dict.fromkeys(paths))
    real = {p: project.abs(p) for p in paths}
    if not any(is_compact(real[p]) for p in paths):
        return {p: p for p in paths}
    if mc is None:
        mc = MrcCopies(os.path.join(os.path.dirname(job.out("particles.star")), "stacks_mrc"))
    out = {}
    mc.prepare([real[p] for p in paths])             # (the copies written by several threads; path() then names them)
    for p in paths:
        if is_compact(real[p]):
            d = mc.path(real[p])
            inside = os.path.abspath(d).startswith(os.path.abspath(project.root) + os.sep)
            out[p] = project.rel(d) if inside and not os.path.isabs(p) else os.path.abspath(d)
        else:
            out[p] = p
    return out


def _mrc_images(project, job, b: dict, mc=None) -> dict:
    """The blocks with rlnImageName pointing at MRC files (_mrc_paths) - a .star that RELION reads."""
    part = b.get("particles")
    if part is None or "rlnImageName" not in part:
        return b
    names = part["rlnImageName"].astype(str).str.split("@", n=1, expand=True)
    if names.shape[1] < 2:
        return b
    m = _mrc_paths(project, job, names[1].tolist(), mc)
    if all(m[x] == x for x in m):
        return b
    part = part.copy()
    part["rlnImageName"] = [f"{i}@{m[x]}" for i, x in zip(names[0], names[1])]
    return dict(b, particles=part)

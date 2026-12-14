# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The movie jobs (Import, MotionCtf, Pick, ManualPick, Extract) as job types for the dashboard's New job form and
the queue, so a project can be made from movies to a map in the dashboard alone. They run through pipeline.run (the
scheduler runs a queued MotionCtf -> Pick -> Extract chain as one overlapped run; ManualPick has its own run,
manualpick.py); jobs.registry() keeps the particle jobs.
"""
from __future__ import annotations

import glob
import os
import re
import time
from dataclasses import dataclass

from .jobspec import Input, JobSpec, MOVIE_KEYS
from .project import Job, Project


@dataclass
class ImportSettings:
    movies: str                         # the movies: a folder (all .tif / .tiff / .mrc / .mrcs / .eer in it and
                                        # below) or a pattern such as /data/session1/**/*.tif; Windows paths work
    root: str = ""                      # the folder whose sub-folders are kept in output names (default: the
                                        # movies' common parent)
    beam_tilt_groups: str = "auto"      # beam-tilt (exposure) groups of the movies, for CtfRefine's per-group beam
                                        # tilt and the optics groups of exports (beamtilt.py): auto = relion when
                                        # optics_star is given, else epu_name when the names give >= 2 classes, else
                                        # beam_shift when the metadata gives >= 2 tight clusters, else one group;
                                        # epu_name = the third number of EPU's FoilHole_<hole>_Data_<a>_<b> names, as
                                        # EPU_beamtiltclasses;
                                        # beam_shift = k-means of the beam / image shifts in EPU .xml / SerialEM .mdoc;
                                        # relion = the optics groups of optics_star; none = one group
    n_beam_tilt_groups: int = 0         # beam_shift: number of groups (0: the smallest number of tight clusters)
    optics_star: str = ""               # a RELION movies / micrographs / particles .star whose optics groups (or older
                                        # rlnBeamTiltClass) are the groups, matched to the movies by file-name stem;
                                        # its fitted beam tilt / odd Zernike values start CtfRefine's fits


MOVIE_EXT = (".tif", ".tiff", ".mrc", ".mrcs", ".eer") + tuple(
    e + z for e in (".tif", ".tiff", ".mrc", ".mrcs", ".eer") for z in (".bz2", ".gz", ".xz"))   # (preprocess.read_movie)


def _wsl(path: str) -> str:
    """A Windows path typed into the dashboard on WSL: E:\\x -> /mnt/e/x (whether or not /mnt/e is mounted: the
    message then names /mnt/e). On Windows a WSL path, typed or recorded in a project made on WSL: /mnt/e/x -> E:\\x
    (pathmap.native)."""
    from . import pathmap
    p = os.path.expanduser(str(path).strip())
    if os.name != "nt" and len(p) > 2 and p[1] == ":":
        p = "/mnt/" + p[0].lower() + p[2:].replace("\\", "/")
    return pathmap.native(p)


# gain / dark / defect references beside the movies: the word anywhere in the name, not only at its start
# (EMPIAR-10204's K2-gain170629.mrc, SerialEM's CountRef_ / SuperRef_ / DarkRef_ files)
_REFERENCE = re.compile(r"(^|[^a-z])(gain|norm(?![a-z])|defects?|countref|superref|darkref)", re.I)


def is_reference(path: str) -> bool:
    """A gain / dark / defect reference by its file name (Import leaves it out)."""
    return bool(_REFERENCE.search(os.path.basename(path)))


_GAIN = re.compile(r"(^|[^a-z])(gain|norm(?![a-z])|countref|superref)", re.I)


def gain_files(movies: list[str], limit: int = 20) -> list[str]:
    """Gain references in the movies' folders (Import skips them; the MotionCtf suggestion fills one in)."""
    out = []
    for d in sorted({os.path.dirname(p) for p in movies})[:limit]:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        out += [os.path.join(d, f) for f in names if f.lower().endswith((".mrc", ".tif", ".tiff", ".gain"))
                and _GAIN.search(f) and os.path.isfile(os.path.join(d, f))]
    return out


def movie_paths(movies: str) -> list[str]:
    p = _wsl(movies)
    if os.path.isdir(p):
        out = [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs if f.lower().endswith(MOVIE_EXT)]
    else:
        out = [f for f in glob.glob(p, recursive=True) if os.path.isfile(f)]
    out = sorted(f for f in out if not is_reference(f))
    if not out:
        raise ValueError(f"no movies at {movies}")
    return out


def truncated(path: str) -> bool:
    """An MRC movie shorter than its header says (an interrupted download: EMPIAR-10291 had 9 of 300); other
    formats are not checked here (the movie pipeline skips any movie it cannot read). A compact particle stack (.npy,
    particlestore): shorter than its header's records."""
    if path.lower().endswith((".npy", ".i8z")):
        from .particlestore import check_stack
        return not check_stack(path)
    if not path.lower().endswith((".mrc", ".mrcs")):
        return False
    import warnings
    import mrcfile
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with mrcfile.open(path, header_only=True, permissive=True) as m:
                h = m.header
                bpp = {0: 1, 1: 2, 2: 4, 6: 2, 12: 2}.get(int(h.mode), 4)
                need = 1024 + int(h.nsymbt) + int(h.nx) * int(h.ny) * int(h.nz) * bpp
    except (OSError, ValueError):
        return True
    return os.path.getsize(path) < need


def truncated_many(paths: list[str], workers: int = 8) -> list[str]:
    """The truncated files among paths (truncated), their headers read by `workers` threads: one after the other they
    took 1.1 ms each from a warm cache (3,000 movies 3.4 s) and a seek each from a cold disk - the Import of an EMPIAR
    entry was made in 257 s inside the dashboard's request."""
    paths = list(paths)
    if len(paths) < 16:
        return [p for p in paths if truncated(p)]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(workers) as ex:
        return [p for p, t in zip(paths, ex.map(truncated, paths)) if t]


def import_job(project: Project, s: ImportSettings, label: str = "") -> Job:
    """Registers the movies at once: the job is finished when made (nothing to queue). Truncated MRC files are left
    out, named in the job's warnings."""
    from .webtasks import say
    say("listing the movies")
    paths = movie_paths(s.movies)
    say(f"looking for movies still being written ({len(paths)} files)")
    growing = being_written(paths)
    paths = [p for p in paths if p not in growing]
    say(f"reading the {len(paths)} movies' headers")
    bad = set(truncated_many(paths))
    paths = [p for p in paths if p not in bad]
    bad = sorted(bad)
    if not paths:
        raise ValueError(f"every movie at {s.movies} is truncated, unreadable or still being written")
    from . import beamtilt
    if str(s.beam_tilt_groups or "auto").lower() not in beamtilt.METHODS:
        raise ValueError(f"beam_tilt_groups {s.beam_tilt_groups!r}: one of {', '.join(beamtilt.METHODS)}")
    star = _wsl(s.optics_star) if s.optics_star else ""
    if star and not os.path.isfile(star):
        raise ValueError(f"optics_star {s.optics_star}: no such file")
    if str(s.beam_tilt_groups).lower() == "relion" and not star:
        raise ValueError("beam_tilt_groups relion: give the RELION .star with the optics groups (optics_star)")
    owners = _imported_by(project, paths)
    if len(owners) == len(paths):
        raise ValueError(f"all {len(paths)} movies at {s.movies} are in the project already (Import job "
                         + ", ".join(sorted(set(owners.values()))) + "): use that job, or delete it first")
    say(f"registering {len(paths)} movies (a fingerprint of each)")
    j = project.import_movies(paths, root=_wsl(s.root) if s.root else "",
                              params=dict(movies=s.movies, beam_tilt_groups=s.beam_tilt_groups,
                                          n_beam_tilt_groups=s.n_beam_tilt_groups, optics_star=star), label=label)
    warn = []
    say("grouping the movies by beam tilt")
    try:                                             # the groups never fail the import: a warning instead
        groups = beamtilt.group_import(project, j, s.beam_tilt_groups, s.n_beam_tilt_groups, star, log=lambda *a: None)
    except Exception as e:                           # noqa: BLE001
        groups = {}
        warn.append(f"beam-tilt groups not made: {e}")
    if groups.get("beam_tilt_unmatched"):
        warn.append(f"{groups['beam_tilt_unmatched']} movies are not named in {os.path.basename(star)}: their own "
                    f"group (unmatched)")
    gains = gain_files(paths)
    nf = first_frames(paths)
    summ = dict(project.summary_of(j), **({"gain_files": gains} if gains else {}), **groups)
    if nf:                                           # 1: micrographs (single images) - no motion to correct
        summ.update(frames=nf, single_images=nf == 1)
    if gains or nf or groups:
        project.write_summary(j, summ)
    if bad:
        warn.append(f"{len(bad)} movie files are truncated or unreadable and were left out: "
                    + ", ".join(os.path.basename(p) for p in bad[:12]) + (" ..." if len(bad) > 12 else ""))
    if growing:
        warn.append(f"{len(growing)} movie files were still being written and were left out (a live session takes "
                    "them in once complete): " + ", ".join(os.path.basename(p) for p in growing[:12]))
    if owners:
        warn.append(f"{len(owners)} of the movies were imported before (Import job "
                    + ", ".join(sorted(set(owners.values()))) + ") and stay with that job")
    if warn:
        summ = dict(project.summary_of(j), warnings=warn)
        if bad or growing:
            summ["skipped"] = [os.path.basename(p) for p in bad + growing]
        project.write_summary(j, summ)
    return j


def import_more(project: Project, job, log=print) -> dict:
    """Continue an Import job with new movies: its folder / pattern looked at again, the movies not in the project yet
    (complete: not still being written, not truncated) added to the SAME job - no new Import job, nothing imported
    twice. Later jobs (MotionCtf, Pick, Extract) take them with their own Continue with new movies (or beside, live).
    Returns dict(added, skipped, total)."""
    j = project.job(job)
    if j.type != "Import":
        raise ValueError(f"{j.name} is a {j.type} job: only an Import job takes in new movies")
    if j.status not in ("finished", "running"):
        raise ValueError(f"{j.name} is {j.status}")
    where = j.params.get("movies") or j.params.get("root")
    if not where:
        raise ValueError(f"{j.name} does not say where its movies came from")
    try:
        paths = movie_paths(where)
    except ValueError:
        paths = []
    with project._db() as c:
        have = {r[0] for r in c.execute("SELECT path FROM movies")}
    paths = [p for p in paths if os.path.abspath(p) not in have]
    growing = being_written(paths)
    bad = truncated_many([p for p in paths if p not in growing])
    left = set(growing) | set(bad)
    new = [p for p in paths if p not in left]
    if new:
        project.import_movies(new, job=j, live=j.status == "running")
    total = len(project.movies(j))
    summ = dict(project.summary_of(j))
    summ["continued"] = list(summ.get("continued") or [])[-19:] + [dict(t=time.time(), added=len(new),
                                                                          skipped=len(growing) + len(bad))]
    if growing or bad:
        summ["warnings"] = [w for w in (summ.get("warnings") or []) if "still being written" not in w
                            and "truncated or unreadable" not in w] + (
            [f"{len(growing)} movie files were still being written and were left out: Continue again to take them in "
             "once complete"] if growing else []) + (
            [f"{len(bad)} movie files are truncated or unreadable and were left out: "
             + ", ".join(os.path.basename(p) for p in bad[:12]) + (" ..." if len(bad) > 12 else "")] if bad else [])
    project.write_summary(j, summ)
    log(f"[import] {j.name}: {len(new)} new movies taken in ({total} in all)"
        + (f", {len(growing)} still being written" if growing else "") + (f", {len(bad)} truncated" if bad else ""))
    return dict(added=len(new), skipped=len(growing) + len(bad), total=total)


def first_frames(paths: list[str], n: int = 5) -> int:
    """Frames per movie from the headers of the first few files (the most of them; 1: single images, micrographs; 0:
    unknown, e.g. EER)."""
    from .jobview import _header
    got = [int(_header(p).get("frames") or 0) for p in paths[:n] if not p.lower().endswith(".eer")]
    return max(got) if got else 0


def import_frames(project: Project, imp) -> int:
    """Frames per movie of an Import job (its summary, else the first movies' headers; 0: unknown)."""
    j = project.job(imp)
    nf = int(project.summary_of(j).get("frames") or 0)
    if not nf:
        nf = first_frames(project.movies(j)["path"].tolist())
    return nf


def being_written(paths: list[str], recent_s: float = 60.0, wait_s: float = 0.5) -> list[str]:
    """The files among paths that grow: changed in the last recent_s and of another size wait_s later (a movie the
    microscope is still writing, which would be read with fewer frames than it will have)."""
    now = time.time()
    sizes = {}
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            continue
        if now - st.st_mtime < recent_s:
            sizes[p] = st.st_size
    if not sizes:
        return []
    time.sleep(wait_s)
    out = []
    for p, n in sizes.items():
        try:
            if os.path.getsize(p) != n:
                out.append(p)
        except OSError:
            out.append(p)
    return out


def _imported_by(project: Project, paths: list[str]) -> dict[str, str]:
    """Movies among paths already in the project with an Import job that is not deleted: path -> that job's name."""
    import json
    with project._db() as c:
        rows = c.execute("SELECT m.path, j.name FROM movies m JOIN jobs j ON j.id = m.import_job "
                         "WHERE j.status != 'deleted' AND m.path IN (SELECT value FROM json_each(?))",
                         (json.dumps([os.path.abspath(p) for p in paths]),)).fetchall()
    return dict(rows)


def _run_movies(project: Project, job, log=print):
    from .pipeline import run
    return run(project, [job], log=log)


def movie_registry() -> dict[str, JobSpec]:
    from . import pipeline as pl

    def motion(project, movies, s, label=""):
        return pl.motion_job(project, project.job(movies), s, label)

    def pick(project, micrographs, s, label=""):
        return pl.pick_job(project, project.job(micrographs), s, label)

    def extract(project, picks, s, label=""):
        return pl.extract_job(project, project.job(picks), s, label)

    from . import ctfrefit
    from . import manualpick as mp

    specs = [
        JobSpec("Import", "register movies (they stay where they are)", ImportSettings, (),
                lambda project, s, label="": import_job(project, s, label), lambda project, job, log=print: {},
                key=MOVIE_KEYS["Import"]),
        JobSpec("MotionCtf", "motion correction, dose weighting and CTF fit of every movie", pl.MotionSettings,
                (Input("movies", ("Import",), doc="the movies"),), motion, _run_movies, key=MOVIE_KEYS["MotionCtf"]),
        ctfrefit.spec(),                 # its form makes a MotionCtf job (params refit_from): the CTF fitted again
        JobSpec("Pick", "particle picking: a blob, 2D class averages or map projections as templates",
                pl.PickSettings, (Input("micrographs", ("MotionCtf", "Curate", "Starred", "BestMicrographs"), doc="the micrographs: all of a Motion & CTF job, those a Curate job kept or the starred ones (a Starred job)"),), pick, _run_movies,
                key=MOVIE_KEYS["Pick"]),
        JobSpec("ManualPick", "pick by hand, train a template picker on your picks (2D classes of them), check its "
                "suggestions on a few micrographs, then pick all micrographs with it", mp.ManualPickSettings,
                (Input("micrographs", ("MotionCtf", "Curate", "Starred", "BestMicrographs"), doc="the micrographs: all, those a Curate job kept or the starred ones"),), mp.manualpick_job, mp.run_manualpick,
                key=MOVIE_KEYS["ManualPick"], figures=("templates.png", "overview.png")),
        JobSpec("Extract", "particle images from the picks (box from the particle size and CTF delocalisation)",
                pl.ExtractSettings, (Input("picks", ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "TemplateMatch", "FilamentPick", "FilamentNet", "ImportPicks") + pl.ALIGN_TYPES,
                                         doc="the picks, or a 2D / 3D alignment: its particles, cut at their aligned centres"),), extract, _run_movies,
                key=MOVIE_KEYS["Extract"]),
    ]
    return {sp.type: sp for sp in specs}

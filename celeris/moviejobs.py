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
from .project import SET_JOBS, Job, Project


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


# what microscope software writes beside the movies (a glob as a folder takes none of them; a movie of another name -
# .st, .map: MRC read by preprocess.read_movie - still comes)
NOT_MOVIES = (".mdoc", ".xml", ".txt", ".log", ".json", ".jpg", ".jpeg", ".png", ".csv", ".star", ".dm4", ".bak",
              ".tmp", ".md5", ".gz.part", ".part")


def movie_paths(movies: str) -> list[str]:
    p = _wsl(movies)
    if os.path.isdir(p):
        out = [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs if f.lower().endswith(MOVIE_EXT)]
    else:
        out = [f for f in glob.glob(p, recursive=True) if os.path.isfile(f) and not f.lower().endswith(NOT_MOVIES)]
    out = sorted(f for f in out if not is_reference(f))     # (a glob as a folder: movies only - not the .mdoc / .xml
                                                            # files EPU and SerialEM write beside them)
    if not out:
        raise ValueError(f"no movies at {movies}")
    return out


class FolderLook:
    """movie_paths(movies) asked again and again (the Live import look, every tick) at a cost that does not grow with
    the movies already there: each folder's listing is kept with its modification time and listed again only when
    that changed (a file made, removed or renamed in it changes it); one stat per folder a look. Same answer as
    movie_paths - also its ValueError - for a folder (os.walk's rules: links to folders not followed) and for a
    pattern <folder>/<name pattern> or <folder>/**/<name pattern> (glob's rules: hidden names left out, links to
    folders followed by **); any other pattern is listed whole every time. A listing taken within RACY_NS of its
    folder's time is not trusted (a coarse clock - 1-2 s on FAT / HFS+ - can keep the time of a change made right
    after it), and everything is listed again every FULL_S (a link's target or a network file system's cached times
    changing under a folder that did not)."""
    RACY_NS = 2_000_000_000
    FULL_S = 300.0

    def __init__(self, movies: str):
        self.movies = movies
        self._dirs: dict = {}                    # folder -> ((device, inode, mtime_ns), listed at ns, files, folders,
        #                                          links: (path, name) looked at every time)
        self._links: dict = {}                   # folder with links -> what they gave at the last look
        self._out: list | None = None
        self._form = None
        self._t_full = 0.0

    def _shape(self):
        """("walk", folder) / ("glob", folder, name pattern, recursive) / None (listed whole each time)."""
        p = _wsl(self.movies)
        if os.path.isdir(p):
            return ("walk", p)
        d, name = os.path.split(p)
        if not d or not glob.has_magic(name) or name == "**":
            return None
        if not glob.has_magic(d):
            return ("glob", d, name, False)
        d2, mid = os.path.split(d)
        if mid == "**" and d2 and not glob.has_magic(d2):
            return ("glob", d2, name, True)
        return None

    def _list(self, d: str, form, now_ns: int):
        """One folder: ((device, inode, mtime_ns), listed at, its matching files, the folders to go into), from the
        kept listing when its time has not changed. Links are looked at again every time (a link's target made or
        removed elsewhere does not change this folder's time)."""
        try:
            st = os.stat(d)
        except OSError:
            self._dirs.pop(d, None)
            return None
        key = (st.st_dev, st.st_ino, st.st_mtime_ns)
        got = self._dirs.get(d)
        if got is None or got[0] != key or got[1] <= st.st_mtime_ns + self.RACY_NS:
            names, subs, links = [], [], []
            try:
                with os.scandir(d) as it:
                    for e in it:
                        try:
                            link = e.is_symlink()
                        except OSError:
                            link = False
                        if link:
                            links.append((e.path, e.name))
                        else:
                            self._take(form, e.path, e.name, lambda e=e: e.is_dir(), lambda e=e: e.is_file(),
                                       False, names, subs)
            except OSError:
                self._dirs.pop(d, None)
                return None
            got = self._dirs[d] = (key, now_ns, names, subs, links)
        if not got[4]:
            return got
        names, subs = list(got[2]), list(got[3])
        for path, name in got[4]:
            self._take(form, path, name, lambda p=path: os.path.isdir(p), lambda p=path: os.path.isfile(p), True,
                       names, subs)
        return (got[0], got[1], names, subs, got[4])

    @staticmethod
    def _take(form, path: str, name: str, isdir, isfile, link: bool, names: list, subs: list):
        """One entry of a folder by movie_paths' rules: os.walk's (a non-folder is a file; a link to a folder is not
        gone into) or glob's (hidden names left out unless the name pattern is hidden itself, hidden folders never
        gone into by **, links to folders followed by **; files only, no side files)."""
        try:
            d = isdir()
        except OSError:
            d = False
        if form[0] == "walk":
            if d:
                if not link:
                    subs.append(path)
            elif name.lower().endswith(MOVIE_EXT) and not is_reference(path):
                names.append(path)
            return
        import fnmatch
        hidden = name.startswith(".")
        if d and form[3] and not hidden:
            subs.append(path)
        if hidden and not form[2].startswith("."):
            return
        try:
            f = isfile()
        except OSError:
            f = False
        if f and fnmatch.fnmatch(name, form[2]) and not name.lower().endswith(NOT_MOVIES) and not is_reference(path):
            names.append(path)

    def paths(self) -> list[str]:
        form = self._shape()
        if form is None:
            self._dirs, self._out, self._form = {}, None, None
            return movie_paths(self.movies)
        now = time.time()
        if form != self._form or now - self._t_full >= self.FULL_S:
            self._dirs, self._links, self._out, self._form, self._t_full = {}, {}, None, form, now
        now_ns = time.time_ns()
        before = dict(self._dirs)
        out, todo, seen, changed = [], [(form[1], frozenset())], set(), False
        while todo:
            d, up = todo.pop()
            got = self._list(d, form, now_ns)
            if got is None:
                continue
            ino = got[0][:2]
            if ino in up:                        # (a link back to a folder above, under **: glob goes round it until
                continue                         # the path is too long, the same movies under ever longer names - the
                #                                  one place the answer differs: not gone into)
            seen.add(d)
            changed |= before.get(d) is not self._dirs.get(d)     # (listed again)
            if got[4]:                           # (a folder with links: changed when what its links give changed)
                now_of = (tuple(got[2]), tuple(got[3]))
                changed |= self._links.get(d) != now_of
                self._links[d] = now_of
            else:
                self._links.pop(d, None)
            out += got[2]
            todo += [(x, up | {ino}) for x in got[3]]
        if set(before) - seen:                   # (folders gone or no longer under it)
            changed = True
            for d in set(self._dirs) - seen:
                del self._dirs[d]
                self._links.pop(d, None)
        if changed or self._out is None:
            self._out = sorted(out)
        if not self._out:
            raise ValueError(f"no movies at {self.movies}")
        return self._out


def folder_problem(movies: str) -> str | None:
    """Why the place an Import watches cannot be read now - the folder (a glob's folder: the part before its first
    wildcard) is gone or unreadable (an unmounted drive, a renamed session folder) - or None. An empty folder is
    no problem: the microscope has not written yet."""
    p = _wsl(movies)
    base = p
    for i, ch in enumerate(p):
        if ch in "*?[":
            base = os.path.dirname(p[:i]) or "."
            break
    if not os.path.isdir(base):
        return (f"the movie folder {base} is not there (unmounted, moved or renamed?): new movies are not taken in "
                "until it is back" if not os.path.exists(base) else f"{base} is not a folder")
    if not os.access(base, os.R_OK | os.X_OK):
        return f"the movie folder {base} cannot be read (permissions): new movies are not taken in"
    return None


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
    try:
        paths = movie_paths(s.movies)
    except ValueError:
        if why := folder_problem(s.movies):
            raise ValueError(why.split(":")[0] + f" ({s.movies})") from None
        raise ValueError(f"no movies at {s.movies} yet (.tif / .tiff / .mrc / .mrcs / .eer): make the Import once "
                         "the first movie is written - Live then takes in each new one as it comes") from None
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
    from .movieio import is_eer
    got = [int(_header(p).get("frames") or 0) for p in paths[:n] if not is_eer(p)]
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
    from .pipeline import optics_note, run
    if getattr(job, "type", "") == "MotionCtf":
        try:
            if w := optics_note(project, job):
                log(f"[optics] {w}")
        except Exception:                             # noqa: BLE001 - a warning never fails a job
            pass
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
                pl.PickSettings, (Input("micrographs", ("MotionCtf",) + SET_JOBS, doc="the micrographs: all of a Motion & CTF job, or those a micrograph set keeps (Curate, Starred, Best micrographs, Micrograph subset)"),), pick, _run_movies,
                key=MOVIE_KEYS["Pick"]),
        JobSpec("ManualPick", "pick by hand, then either use your picks alone or train a template picker on them (2D "
                "classes of your picks), check its suggestions and pick all micrographs with it", mp.ManualPickSettings,
                (Input("micrographs", ("MotionCtf",) + SET_JOBS, doc="the micrographs: all, or those a micrograph set keeps (Curate, Starred, Best micrographs, Micrograph subset)"),), mp.manualpick_job, mp.run_manualpick,
                key=MOVIE_KEYS["ManualPick"], figures=("templates.png", "overview.png")),
        JobSpec("Extract", "particle images from the picks (box from the particle size and CTF delocalisation)",
                pl.ExtractSettings, (Input("picks", ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "TemplateMatch", "FilamentPick", "FilamentNet", "ImportPicks") + pl.ALIGN_TYPES,
                                         doc="the picks, or a 2D / 3D alignment: its particles, cut at their aligned centres"),), extract, _run_movies,
                key=MOVIE_KEYS["Extract"]),
    ]
    return {sp.type: sp for sp in specs}

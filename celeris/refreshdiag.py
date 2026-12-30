# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Draw an older refinement's diagnostics again with the current code, from the files it wrote (no particles, no
GPU): the angular distribution from its views.json counts, the job's own sharpening and local resolution (when the
job sharpened its maps: settings sharpen / local_res / mtf / anisotropic_sharpen as it ran; sharpened.mrc,
localres.mrc, localres_filtered.mrc, postprocess.png, the summary's `sharpened`), and the directional FSC (cFAR,
sphericity) from its unfiltered half maps and the mask it measured them in (diagnostics.directional_fsc_3d, corrected
for the mask per cone: uncorrected, a tight mask could carry every cone to Nyquist). The summary's
`sharpened`, `directional_fsc` and its directional warnings are replaced; nothing else in the job changes (resolution,
half maps, poses). One-model jobs only (Refine3D, LocalRefine, Reconstruct, InitialModel with one model ...); a class
job's per-class files are left as they are. The map views (map_views.png: the map not masked with the mask's outline;
map_views_masked.png: the map x the mask - plots3d.map_views_pair) are drawn again for refinements of one model from
map_nomask.mrc (else map.mrc, said so in the heading) and mask.mrc, and for classifications (HeteroRefine, Class3D,
InitialModel with classes) per class from classNN_map_nomask.mrc and classNN_mask.mrc (class_summary_pair); an
InitialModel without the class layout keeps its own figure. Local resolution of older jobs could read the window's size in
compact blobs inside the best density (localres.FIRST_SHELL); refreshing such a job replaces them.

FSC curves cut short (refresh_fsc): in older jobs sharpen.content_end read a fall of the half maps'
noise at the CTF zeros (halves reconstructed from images of nearly one defocus: TomoRefine3D, some helical and
sub-particle refinements) as the end of their data, and fscset.fsc_set set every curve of the FSC set to NaN past it:
fsc.json / .star / .xml and fsc.png stop at 13 - 30 A, and the set's secondary numbers (resolution_tight / loose /
spherical_a, resolution_shell / interp_a, the mask-edge check, the regularised halves) read the cut. A finished
one-model job whose fsc.json is an FSC set (main curve corrected) gets the set again from the files it was measured
from - half1_unfil.mrc / half2_unfil.mrc and the mask of its headline (fsc_mask.mrc when the job wrote one:
TomoRefine3D with an automatic mask, whose mask.mrc is the last iteration's; else mask.mrc) - with the same options
(helical, the sphere's diameter, the regularised halves, mask-edge and band-edge checks as the file and summary had
them), the job's own FSC bridge rule and leakage correction (maputil.bridge_rule_scope) and the resolution rule its
file was read with (fsc_rule), through fscset.report_halves: the corrected curve is the corrected FSC in that mask
computed here (Refine3D's, TomoRefine3D's, Reconstruct's own is the same calculation; secondary curves outside the set
- iteration_mask, helical_mask - were never cut and are kept as written).

Left alone, with the reason (the summary is not written; for a job whose page shows the cut-short note -
cut_note, = fscage.js cutShort - the reason is kept beside its fsc.json in .fsc_refresh_skipped.json, a dot file
outside the integrity record, which the page shows instead of the note): job types it does not handle (handled:
project.has_classes, an InitialModel of several models; fscage.js handled() mirrors it); curves that reach Nyquist
(from the file alone); curves that end within one shell of where the half maps' data end now (fscset.content_shell on
the files: a band-limited reconstruction, or a GPU / CPU difference of one shell); files whose shells are other
frequencies than the stored set's (another box_a: LocalRefine's crop box - not re-cropped; files on a finer grid of the
same box_a, TomoRefine3D's automatic working box, are measured on their own grid: the stored shells are its leading
shells); files whose tight and unmasked FSC differ from the stored curves by more than FSC_REPRODUCE over the stored
shells (not the files it was measured from); jobs that are not finished; a job another refresh holds (its lock).

The headline (resolution_a, resolution_solvent_mask_a, fsc.json's resolution_a = fsc_set resolution_corrected_a) never
changes. Most jobs read it from the uncut curve (Refine3D, TomoRefine3D, Reconstruct, Sieve, SubParticles,
SubtomoRefine); the redrawn curve's own reading, when more than HEADLINE_TOL from it, is kept as
fsc_refreshed.resolution_recomputed_a. Jobs that read the headline from the cut curve itself (HEADLINE_FROM_CUT:
LocalRefine; any job whose headline lies at the cut) keep it too, and
fsc_refreshed.headline_from_cut_curve plus a summary warning say so with both numbers: the stored one was capped by
the cut, the full curve's is resolution_recomputed_a (LocalRefine's corrected curve is also corrected from its own
shell, not computed here). resolution_shell_a / resolution_interp_a are read from the curve the summary names
(resolution_info_curve: SubtomoRefine's loose curve when its mask-leak guard fired), with the stored rule. The rule
keys (resolution_rule, fsc_bridge_rule, fsc_leakage ...) stay as stored; the current code's are recorded in
fsc_refreshed.current_rules. Every summary key the old set gave (SET_KEYS) moves into fsc_refreshed.before and the new
set's go in; the set's warnings are replaced.

Safety: one refresh of a job at a time (an flock on data/.fsc_refresh.lock, held by refresh() from its summary read
to its last write, and by --undo; a job whose lock is held is left alone at once). The new files are made in a hidden
folder of the job first (removed at the end, whatever happens). The plan - the files that exist now and will be
replaced (with copies in data/fsc_before_refresh/<name>.before, the summary in summary.json.before; a copy is not
overwritten while it is there: the files before the first refresh since the last --undo), the names that may be made,
whether the job is sharpened again - goes into a marker beside fsc.json (.fsc_refresh.pending.json); then each file
goes in through a copy in its own folder and os.replace (fsc.json last), the summary, the sharpening, the integrity
rows of exactly these files (integrity.refresh for the rewritten ones - a recorded mismatch elsewhere, or of these,
stays - integrity.register for the files made, checked to exist, and the copies), an audit entry job.fsc_refreshed;
the marker goes last. If any step after the files were replaced fails (the sharpening too), the originals are put
back, the files made removed, the copies this run made removed, the summary written as it was and the marker
removed: the job is as before and the error is returned. A process killed part way leaves the marker; the next run
finishes what it planned (its sharpening choice, from the originals and the summary as they were); a marker whose
copies are gone is reported as an error and kept. refreshdiag --undo puts a refreshed job back from the copies
(undo_fsc; audit job.fsc_refresh_undone), removes the files the refresh made and moves the copies it used to
fsc_before_refresh/undone_<time>/; it refuses a job with a marker (run the refresh again to finish it first).
A job that
sharpened its maps is sharpened again (resharpen: sharpen_fsc.* and the in-job B were cut the same way). Class jobs'
per-class files (classNN_fsc.json) are left as they are. The job page reads the files and summary as they are on disk
(fsc.json is served with Cache-Control no-cache, the summary re-read when write_summary bumps the catalog): no
dashboard restart.

    python -m celeris.refreshdiag PROJECT_ROOT JOB [JOB ...]      (job numbers or names; "all" = every finished job
                                                                   that has these files)
    python -m celeris.refreshdiag --no-sharpen PROJECT_ROOT JOB   (only the views and the directional FSC, as before)
    python -m celeris.refreshdiag --fsc PROJECT_ROOT all          (only FSC curves cut short, and the sharpening of
                                                                   those jobs: nothing else redrawn)
    python -m celeris.refreshdiag --no-fsc PROJECT_ROOT JOB       (everything but the FSC set)
    python -m celeris.refreshdiag --undo PROJECT_ROOT JOB         (an FSC refresh taken back from its copies; "all":
                                                                   every refresh made before the write record, also
                                                                   one whose catalog step was complete - a refresh
                                                                   made by an earlier version; harmless: --fsc
                                                                   PROJECT_ROOT all then refreshes each again, with
                                                                   full curves, .star / .xml and the write record)
    python -m celeris.refreshdiag --repair-catalog PROJECT_ROOT all   (only the catalog step of refreshes whose
                                                                   integrity rows / audit entry are missing: no file
                                                                   written - catalog_repair)

Runs on the CPU (beside running jobs; ~1 min for a 256^3 map with local resolution), and only where the project's
catalog may be written - on the machine of the dashboard that serves the project, when one does (its catalog on a
network file system is written by that machine alone: catalogdb.write_refusal), not on a cluster node's copy. Anywhere
else the whole run is refused before any job is touched (exit status 3, the reason printed). A refusal of the catalog
during a job's own catalog step (a dashboard started meanwhile) is a failure of that job: it is rolled back.

The refresh writes every file report_halves made beside the staged fsc.json (fsc.star and fsc.xml too: earlier
versions staged and dropped them, so the deposited .xml and the RELION .star kept the cut curves), and after its
last write records the size, mtime_ns and SHA-256 of every file it wrote, made or copied and of summary.json in
data/fsc_before_refresh/.written.json (a dot file, outside the integrity record; moved with the copies by --undo).

The record is taken again after the last summary write of a plain run (the directional FSC writes the summary
after the FSC set).

catalog_repair (run by --repair-catalog, and by a later --fsc run on evidence) does the catalog step of a refresh that
is missing from this catalog - one run under another project's catalog that shares the job's folder (a sandbox's
jobs/NNN linked to another project's: one set of files under several catalogs), or one whose catalog refused part
way - from that record only, never touching a file: a row is brought up to date only for a file still exactly as
recorded, any other is reported and left; the repaired audit entry is written only when it set rows. Rows a check has
already marked mismatch / missing stay as they are, as evidence (named in the log and the result): nothing here
accepts them - whoever has looked at such a file and wants it of record registers it again (integrity.register, which
keeps the old SHA-256 in the row's note). Run it in a project before any integrity check there, so its rows are not
marked mismatch first.

A refresh made before the record existed (by an earlier version: e.g. a cluster run under a refused catalog, whose
.star / .xml also kept the cut curves) is not repaired: --fsc and --repair-catalog report it ("refreshed before the
write record ..."). Put it back with --undo where the catalog may be written - the copies restore the files' bytes and
modification times (shutil.copy2), so the rows recorded before the refresh match them again; the files it made are
removed and their rows trashed; the summary keys are restored and summary.json's row refreshed; audit
job.fsc_refresh_undone - then refresh it again with --fsc (full curves, .star / .xml included, and the record). A
folder linked into several projects is undone and refreshed in one of them; --repair-catalog in each other project
then brings its rows up to date from the record.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from contextlib import contextmanager

import numpy as np
from . import pathmap

# job types whose map_views.png is refinement_report's / a class summary of their own files (other jobs - ImportMap,
# VolumeTools, ModelMap ... - draw other maps there)
VIEW_TYPES = ("Refine3D", "HeteroRefine", "LocalRefine", "Reconstruct", "Sieve", "SubParticles", "TomoRefine3D",
              "TomoReconstructParticle", "SubtomoRefine", "Class3D", "InitialModel")
_DIR_WARN = ("anisotropic resolution", "directional FSC:", "directional FSC not measured",
             "note: the micrographs were collected tilted")     # (diagnostics.NOTE + directional_summary's tilt note)
# warnings fscset.report_halves gives for an FSC set (set_warnings, dip notes, the mask-edge and band-edge checks): an
# FSC set made again replaces these (the directional FSC's stay: refresh_fsc does not measure it)
_SET_WARN = ("the tight-mask FSC (", "the corrected FSC rises again", "the loose FSC rises again",
             "the corrected FSC fell below 0.143", "a separate check - a correction made here",
             "mask too tight for the mask correction", "the spherical-mask curve:", "mask-edge check:",
             "band-edge check:")
_SET_CURVES = ("corrected", "tight", "loose", "spherical", "unmasked")
_OWN_CURVES = _SET_CURVES + ("regularised", "core", "edge_shell", "randomised", "corrected_masked")
FSC_REPRODUCE = 0.02        # the tight / unmasked FSC from the files vs the stored curves: largest difference on a shell
HEADLINE_TOL = 0.01         # A: the redrawn corrected curve's reading vs the stored headline (rounding: 2 - 3 decimals)
CONTENT_SLACK = 1           # shells: content_shell now may exceed the stored end by this much and the set is complete
HEADLINE_FROM_CUT = ("LocalRefine",)      # its headline is read from the cut curve itself
# summary keys report_halves gives for a set (jobs.refinement_report keeps all but resolution_unmasked / corrected):
# the old set's move into fsc_refreshed.before
SET_KEYS = ("resolution_spherical_a", "resolution_loose_a", "resolution_tight_a", "fsc_set", "fsc_guard", "mask_edge",
            "resolution_mask_core_a", "resolution_mask_edge_a", "resolution_mask_core_interp_a",
            "resolution_mask_edge_interp_a", "resolution_regularised_a", "resolution_regularised_interp_a",
            "resolution_regularised_note", "band_edge", "fsc_dip", "fsc_dip_spherical", "resolution_from",
            "resolution_relion_a", "resolution_relion_interp_a", "resolution_relion_apart")
READING_KEYS = ("resolution_shell_a", "resolution_interp_a")      # maputil.resolution_info's readings of the curve
RULE_KEYS = ("resolution_rule", "resolution_rule_text", "fsc_bridge_rule", "fsc_bridge_rule_text", "fsc_leakage",
             "fsc_relion")
BACKUP_DIR = "fsc_before_refresh"           # in the job's data/ folder: <file name>.before
LOCK_SKIP = "another refresh of this job is running"
PENDING = ".fsc_refresh.pending.json"       # beside fsc.json while files are replaced (a dot file: not of record)
SKIPPED = ".fsc_refresh_skipped.json"       # beside fsc.json: why a job whose page shows the note was left alone
CUT_SHELLS = 2                              # = fscage.js CUT_SHELLS (the page's cut-short note)
WRITTEN = ".written.json"                   # in BACKUP_DIR: size, mtime_ns, SHA-256 of every file a refresh wrote
LEGACY = ("refreshed before the write record (data/fsc_before_refresh/.written.json): not repaired - run --undo, "
          "then --fsc, on the host that may write this catalog")
# the files resharpen writes (sharpen.sharpen_in_job), backed up when a refresh sharpens again
SHARPEN_FILES = ("sharpen_fsc.json", "sharpen_fsc.star", "sharpen_fsc.xml", "guinier.json", "sharpened.mrc",
                 "sharpened_masked.mrc", "localres.mrc", "localres_filtered.mrc", "localres.json", "postprocess.png",
                 "postprocess.plot.json", "localres.png", "localres.plot.json", "sharpen_mask.mrc")
CUT_HEADLINE_WARN = "headline from a cut FSC curve"

def resharpen(prj, job, s: dict, log=print) -> dict | None:
    """The job's own sharpening and local resolution again with its settings (jobs._sharpen_job_maps), when it
    sharpened its map when it ran (summary `sharpened` without an error, one model). Returns {before, after} numbers or
    None; s (the summary) gets the new `sharpened`."""
    from types import SimpleNamespace
    from .jobs import _sharpen_job_maps
    from .project import has_classes
    p, old = job.params, s.get("sharpened")
    if not p.get("sharpen") or not isinstance(old, dict) or "error" in old or not old or has_classes(job):
        return None
    st = SimpleNamespace(sharpen=True, local_res=bool(p.get("local_res", True)), mtf=p.get("mtf") or "",
                         mtf_apix=float(p.get("mtf_apix") or 0.0),
                         anisotropic_sharpen=bool(p.get("anisotropic_sharpen", False)))
    from . import maputil
    from .refinecore import stored_shared_limit
    with maputil.shared_band_scope(_half_box_a(job), stored_shared_limit(s)):     # (as the job sharpened)
        new = _sharpen_job_maps(prj, job, st, log=log)
    if not new or "error" in new:
        return dict(error=(new or {}).get("error", "not sharpened"))
    s["sharpened"] = new

    def nums(x):
        lr = x.get("local_resolution") or {}
        return dict(resolution_fsc05_a=x.get("resolution_fsc05_a"), b_factor=x.get("b_factor"),
                    local_median_a=lr.get("median_a"), local_p05_a=lr.get("p05_a"), local_p95_a=lr.get("p95_a"))
    return dict(before=nums(old), after=nums(new))


def _last_shell(v) -> int:
    """Index of the last shell with a value (None / NaN = no data), -1 for none."""
    a = np.array([np.nan if x is None else x for x in v], float)
    ok = np.flatnonzero(np.isfinite(a))
    return int(ok[-1]) if ok.size else -1


def _fit(v, n: int) -> np.ndarray:
    """A curve of n shells: cut, or padded with NaN (no data)."""
    a = np.array([np.nan if x is None else x for x in v], float)[:n]
    return np.concatenate([a, np.full(n - a.size, np.nan)])


def _mask_path(job):
    """The mask of a one-model job's headline FSC: fsc_mask.mrc when written (TomoRefine3D's mask.mrc is then its last
    iteration's), else mask.mrc; None without one."""
    return job.find("fsc_mask.mrc") or job.find("mask.mrc")


def _half_box_a(job) -> float | None:
    """The physical box (A) of the job's unfiltered half map file (its header), None without one."""
    p = job.find("half1_unfil.mrc")
    if not p:
        return None
    try:
        import mrcfile
        with mrcfile.open(p, header_only=True, permissive=True) as f:
            return float(f.header.nx) * float(f.voxel_size.x)
    except (OSError, ValueError):
        return None


def _fsc_inputs(job):
    """(half1, half2, mask, apix, mask file) of the files a one-model job measured its FSC set from: its unfiltered
    half maps and the mask of its headline (_mask_path), or None."""
    import torch

    from .maputil import read_mrc
    h1p, h2p, mp = job.find("half1_unfil.mrc"), job.find("half2_unfil.mrc"), _mask_path(job)
    if not (h1p and h2p and mp):
        return None
    (h1, apix), (h2, _), (m, _) = read_mrc(h1p), read_mrc(h2p), read_mrc(mp)
    if not (h1.shape == h2.shape == m.shape) or not float(np.std(h1)) > 0:
        return None
    return (torch.as_tensor(h1).float(), torch.as_tensor(h2).float(), torch.as_tensor(m).float().clamp(0, 1),
            float(apix), os.path.basename(mp))


def _data_dir(job) -> str:
    return os.path.dirname(job.find("fsc.json") or job.out("fsc.json"))


def _dest(job, name: str) -> str:
    """Where a result named `name` sits: job.out's folder, figures/ for a figure's companions (x.plot.json,
    x.light.png sit beside x.png); an older job's flat file where it is."""
    p = job.find(name)
    if p is not None:
        return p
    if ".plot." in name or ".light." in name:
        return os.path.join(os.path.dirname(job.out("fsc.png")), job.prefix + name)
    return job.out(name)


def _snapshot(job) -> dict:
    """{path: (size, mtime_ns)} of the job's files, without the refresh's own (backups, temporary files, dot files)."""
    out = {}
    for d, dirs, files in os.walk(job.path):
        dirs[:] = [x for x in dirs if not x.startswith(".") and x != BACKUP_DIR]
        for f in files:
            if not f.startswith("."):
                p = os.path.join(d, f)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                out[p] = (st.st_size, st.st_mtime_ns)
    return out


def _put(src: str, dest: str) -> None:
    """src copied over dest atomically: a temporary copy in dest's own folder (same file system, also when the job's
    folders are links to other disks), then os.replace."""
    import shutil
    tmp = os.path.join(os.path.dirname(dest), f".{os.path.basename(dest)}.tmp{os.getpid()}")
    shutil.copy2(src, tmp)
    pathmap.replace(tmp, dest)


def _write_json(path: str, obj) -> None:
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    pathmap.replace(tmp, path)


def _backup(job, paths) -> tuple:
    """Copies of paths in data/fsc_before_refresh/<name>.before; an existing copy (the original kept by an earlier
    refresh) is kept. Returns ({path relative to the job: its copy relative to the job}, [copies made now]). Maps
    over 64 MB are hard links where the file system allows (maputil.write_mrc replaces a file, so the link keeps the
    old one)."""
    import shutil
    d = os.path.join(_data_dir(job), BACKUP_DIR)
    os.makedirs(d, exist_ok=True)
    out, made = {}, []
    for p in paths:
        q = os.path.join(d, os.path.basename(p) + ".before")
        if not os.path.exists(q):
            tmp = q + f".tmp{os.getpid()}"
            try:
                if p.endswith(".mrc") and os.path.getsize(p) > 64 << 20:
                    try:
                        os.link(p, q)
                        tmp = None
                    except OSError:
                        shutil.copy2(p, tmp)
                else:
                    shutil.copy2(p, tmp)
                if tmp is not None:
                    pathmap.replace(tmp, q)
            finally:                                 # (a copy cut short - no space - never stays behind)
                if tmp is not None and os.path.exists(tmp):
                    os.remove(tmp)
            made.append(q)
        out[os.path.relpath(p, job.path)] = os.path.relpath(q, job.path)
    return out, made


@contextmanager
def _locked(job):
    """The job's refresh lock (flock on data/.fsc_refresh.lock, every process); yields False when another refresh of
    the job holds it."""
    from . import flocks as fcntl
    p = os.path.join(_data_dir(job), ".fsc_refresh.lock")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def handled(job) -> bool:
    """Whether refresh_fsc handles the job's type: one-model jobs (not project.has_classes; not an InitialModel of
    several models, either layout). fscage.js handled() mirrors it (CLASS_TYPES; tests/test_refreshdiag.py)."""
    from .project import has_classes
    p = job.params or {}
    if job.type == "InitialModel" and int(p.get("n_models") or 1) > 1:
        return False
    return not has_classes(job)


def cut_note(d: dict) -> bool:
    """Whether the job page shows its cut-short note for this fsc.json (fscage.js cutShort): a main curve corrected
    that stops at least CUT_SHELLS shells before the shell of the resolution it reports."""
    cv = (d or {}).get("curves") or {}
    y, r, box_a = cv.get("corrected"), (d or {}).get("resolution_a"), (d or {}).get("box_a")
    if d.get("main_curve", "corrected") != "corrected" or not cv.get("loose") or not y or not r or not box_a:
        return False
    last = _last_shell(y)
    return 1 <= last < len(y) - 1 and round(float(box_a) / float(r)) - last >= CUT_SHELLS


def _skip(job, fj: str, d: dict, why: str, **kw) -> dict:
    """A refusal: returned; for a job whose page would show the cut-short note, also kept beside its fsc.json in
    .fsc_refresh_skipped.json (not a file of record: integrity skips dot files; the summary is not written), which the
    page shows instead of the note."""
    rec = dict(skipped=why, **kw)
    if cut_note(d):
        p = os.path.join(os.path.dirname(fj), SKIPPED)
        try:
            old = json.load(open(p, encoding="utf-8")).get("reason")
        except (OSError, ValueError):
            old = None
        if old != why:
            _write_json(p, dict(reason=why, date=time.strftime("%Y-%m-%d")))
    return rec


class _Rule:
    """with _Rule(rule): maputil.FSC_RULE (the resolution rule every reading and fsc.json's fsc_rule use) set to rule,
    restored after (refreshdiag runs one job at a time in one thread)."""

    def __init__(self, rule):
        self.rule = rule

    def __enter__(self):
        from . import maputil
        self.old = maputil.FSC_RULE
        if self.rule in maputil.FSC_RULES:
            maputil.FSC_RULE = self.rule
        return self

    def __exit__(self, *exc):
        from . import maputil
        maputil.FSC_RULE = self.old
        return False


def _diameter(job, d: dict) -> tuple:
    """(sphere diameter in A or None, where it came from) of a stored set: its mask definition (rounded to 1 A as
    written), else the job's diameter_a setting, else None (fscset: the mask's own extent)."""
    m_ = re.search(r"soft sphere ([0-9]+(?:\.[0-9]+)?) ?(?:A|Å)", str((d.get("masks") or {}).get("spherical", "")))
    if m_:
        return float(m_.group(1)), "the stored set's sphere"
    try:
        v = float((job.params or {}).get("diameter_a") or 0)
    except (TypeError, ValueError):
        v = 0.0
    return (v, "the job's diameter_a") if v > 0 else (None, "the mask's extent")


def _fix_headline(path_json: str, path_star: str | None, headline: float) -> float | None:
    """fsc.json's resolution_a (and resolutions.resolution_corrected_a, the .star's _rlnFinalResolution) set to the
    kept headline; returns the value report_halves had written when it differed (fscset.resolutions reads a curve that
    rises again past its crossing from before the rise), else None."""
    d = json.load(open(path_json, encoding="utf-8"))
    was = d.get("resolution_a")
    if was is not None and abs(float(was) - headline) < 1e-9:
        return None
    d["resolution_a"] = headline
    d.setdefault("resolutions", {})["resolution_corrected_a"] = headline
    from .project import put_json             # (a finished job's record, rewritten: never cut off)
    put_json(path_json, d)
    if path_star and os.path.exists(path_star):
        txt = open(path_star, encoding="utf-8").read()
        if "_rlnFinalResolution" in txt:
            txt = re.sub(r"_rlnFinalResolution [^\n]*", f"_rlnFinalResolution {headline:.4f}", txt)
        open(path_star, "w", encoding="utf-8").write(txt)
    return was


def catalog_refusal(prj) -> str:
    """Why this process may not write the project's catalog ("" when it may): a cluster node's copy, or
    catalogdb.write_refusal (damaged, being repaired, or served by a dashboard on another machine over a network file
    system). The refresh writes integrity rows and audit entries there, so it runs only where it may."""
    if prj.remote:
        return "this is a cluster node's copy of the project: its catalog is not written here"
    from . import catalogdb
    return catalogdb.write_refusal(prj.root)


def _registered(prj, job, rewritten, new, log, strict: bool = False) -> None:
    """The refresh's files in the integrity record: rows of the files it wrote again take their new size and time
    (integrity.refresh: a recorded mismatch / missing row stays as evidence), the files it made are registered; no
    other row is touched. strict: a failure (CatalogRefused ...) raises - the refresh's own catalog step, rolled back;
    else logged (a rollback or an undo putting files back goes on)."""
    from . import integrity
    try:
        if not strict:
            why = catalog_refusal(prj)
            if why:
                raise RuntimeError(why)
        for p in rewritten:
            integrity.refresh(prj, job, p)
        new = [p for p in new if os.path.exists(p)]
        if new:
            integrity.register(prj, new, job, "output", "result")
    except Exception as e:                           # noqa: BLE001 - see strict
        if strict:
            raise
        log(f"[refresh] {job.name}: integrity record not updated ({e!r})")


def _audit(prj, action: str, job, **details) -> None:
    """An audit entry that raises when it cannot be written (audit.record prints and goes on)."""
    from . import audit
    with prj._db() as c:
        audit.append(c, action, job, details, remote=prj.remote)


def _written_path(job) -> str:
    return os.path.join(_data_dir(job), BACKUP_DIR, WRITTEN)


def _read_bytes(p: str) -> bytes | None:
    try:
        return open(p, "rb").read()
    except OSError:
        return None


def _restore_bytes(p: str, b: bytes | None) -> None:
    """p as it was (b: its content, None: absent)."""
    if b is None:
        if os.path.exists(p):
            os.remove(p)
        return
    tmp = p + f".tmp{os.getpid()}"
    open(tmp, "wb").write(b)
    pathmap.replace(tmp, p)


def _read_record(job) -> dict | None:
    try:
        w = json.load(open(_written_path(job), encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return w if isinstance(w, dict) and isinstance(w.get("files"), dict) else None


def _write_record(prj, job, paths, started_ns=None, replace=False, **extra) -> None:
    """WRITTEN: {project, started_ns, ended_ns, files: {path relative to the job: [size, mtime_ns, SHA-256]}} of the
    files a refresh wrote, made or copied and of summary.json, taken after its last write (summary.json's own state
    cannot be inside summary.json); replace: a new refresh's record, else these files' entries updated. What
    catalog_repair takes as written by the refresh."""
    from . import integrity
    w = None if replace else _read_record(job)
    w = w or dict(version=1, project=os.path.abspath(prj.root), started_ns=started_ns, files={})
    w.update(extra)
    for p in dict.fromkeys(paths):
        st = integrity._stat(p)
        if st is not None:
            w["files"][os.path.relpath(p, job.path)] = [st[0], st[1], integrity.sha256_file(p)]
    w["ended_ns"] = time.time_ns()
    _write_json(_written_path(job), w)


def catalog_repair(prj, job, rec: dict, log=print, explicit: bool = False) -> dict | None:
    """The catalog step of a finished refresh (rec: the summary's fsc_refreshed) done again where it is missing: a
    refresh run under another project's catalog that shares this job's folder (a linked jobs/NNN), or one whose
    catalog refused part way. Writes integrity rows and at most one audit entry, never a file. Only from the record of
    what the refresh wrote (WRITTEN: size, mtime_ns, SHA-256 of each file it rewrote, made or copied and of
    summary.json): a file whose row already gives its size and time is done; a row is set to the recorded state
    (status done) only for a file that still has exactly that size, time and SHA-256; a file that differs is reported
    (changed_since) and its row left as it is - a later edit is never made of record.

    A refresh without WRITTEN (made before it existed: by an earlier version, e.g. a cluster run under a refused
    catalog) is not repaired at all: reported once ({legacy: LEGACY}) - put it back with --undo (its copies restore
    the files' bytes and times, so their old rows match again) and refresh it again, on the host that may write the
    catalog. Rows a check has already marked mismatch / missing are evidence and stay as they are (left_as_evidence):
    nothing here accepts them; a person who has looked at the file and wants it of record registers it again
    (integrity.register, which keeps the old SHA-256 in the row's note). Without explicit (inside --fsc) it acts only
    on evidence - no job.fsc_refreshed entry for the refresh in this catalog, or rows that do not give files still as
    recorded - and writes the repaired entry only when it set rows; the entry (covering summary.json) names the
    catalog the refresh ran under when it was another one (ran_under) and the linked folder. Returns None when nothing
    is missing."""
    from . import audit
    from . import integrity
    W = _read_record(job)
    if W is None:
        log(f"[refresh] {job.name}: FSC refresh of {rec.get('date')} {LEGACY}")
        return dict(legacy=LEGACY)
    j_ = lambda r: os.path.join(job.path, r)                      # noqa: E731
    origs = rec.get("originals") or {}
    made = [j_(r) for r in list(rec.get("created") or []) + list(origs.values())
            + ([rec["summary_backup"]] if rec.get("summary_backup") else [])]
    wf = W["files"]
    files = [p for p in dict.fromkeys([j_(r) for r in wf] + made) if os.path.exists(p)]
    with prj._db() as c:
        rows = {r[0]: r[1:] for r in c.execute("SELECT path, size, mtime_ns, sha256, status FROM files WHERE job_id=? "
                                               "AND role='output'", (int(job.id),))}
    ents = {a: [e for e in audit.entries(prj, job=job.id, action=a) if not (e.get("details") or {}).get("part")]
            for a in ("job.fsc_refreshed", "job.fsc_refresh_undone")}
    last = {a: max([e.get("seq") or 0 for e in es] or [0]) for a, es in ents.items()}
    no_entry = last["job.fsc_refreshed"] <= last["job.fsc_refresh_undone"]
    exact, changed, evidence = {}, [], []
    for p in files:
        rel = os.path.relpath(p, job.path)
        r = rows.get(integrity._key(prj, p))
        if r is not None and r[3] in ("trashed", "purged"):
            r = None
        if r is not None and r[3] in ("mismatch", "missing"):
            evidence.append(rel)
            continue
        st = integrity._stat(p)
        if r is not None and tuple(r[:2]) == tuple(st):
            continue                                 # (its row is up to date)
        if r is None and p not in made:
            continue                                 # (a rewritten file of no record here: nothing to bring up to date)
        if rel not in wf or tuple(wf[rel][:2]) != tuple(st) or integrity.sha256_file(p) != wf[rel][2]:
            changed.append(rel)
        else:
            exact[p] = tuple(wf[rel])
    if not explicit and not exact:                   # (no evidence of a missing catalog step: an ordinary run)
        return None
    if not (exact or no_entry or changed):
        return None
    if exact:
        _set_exact(prj, job, exact, rec)
    ran_under = W.get("project") or rec.get("project")
    here = os.path.abspath(prj.root)
    entry = no_entry and bool(exact)
    if entry:
        link = os.path.realpath(job.path)
        _audit(prj, "job.fsc_refreshed", job, repaired=True, refreshed=rec.get("date"),
               ran_under=ran_under if ran_under and ran_under != here else "this project",
               job_folder=link if link != os.path.abspath(job.path) else None,
               summary="covered: summary.json as the refresh wrote it (its job.summary_changed entry is this one)",
               originals=origs, created=rec.get("created"), headline_a=rec.get("resolution_a"),
               shells_before=rec.get("shells_before"), shells_after=rec.get("shells_after"),
               rows_set=sorted(os.path.relpath(p, job.path) for p in exact), changed_since=changed,
               left_as_evidence=evidence,
               reason=("the catalog step of an FSC refresh run under another project's catalog that shares this "
                       f"job's folder ({ran_under}), done here" if ran_under and ran_under != here else
                       "the catalog step of an FSC refresh missing from this catalog, done again")
               + " from its record of what it wrote: integrity rows and this entry, no file changed")
    out = dict(rows_set=[os.path.relpath(p, job.path) for p in exact], audit_entry=entry)
    for k, x in (("changed_since", changed), ("left_as_evidence", evidence)):
        if x:
            out[k] = x
    log(f"[refresh] {job.name}: catalog step of the FSC refresh of {rec.get('date')}: {len(exact)} rows set to the "
        f"recorded files, audit entry {'written' if entry else 'not needed' if not no_entry else 'not written'}"
        + (f"; changed since the refresh (rows left as they are): {', '.join(changed)}" if changed else "")
        + (f"; rows marked mismatch / missing by a check left as evidence: {', '.join(evidence)}" if evidence else ""))
    return out


def _set_exact(prj, job, exact: dict, rec: dict) -> None:
    """Rows of files that still are exactly as the refresh wrote them: the recorded size, time and SHA-256, done
    (registered first where the file has no row). Raises on a refusal (the strict catalog step)."""
    from . import integrity
    new = [p for p in exact]
    integrity.register(prj, new, job, "output", "result")      # (a row with the same size / time stays as it is)
    now = time.time()
    with prj._db() as c:
        c.executemany("UPDATE files SET size=?, mtime_ns=?, sha256=?, status='done', hashed=?, note=? WHERE path=? AND "
                      "job_id=? AND role='output' AND status IN ('pending', 'done', 'error')",
                      [(s_, m_, h_, now, f"as written by the FSC refresh of {rec.get('date')} (refreshdiag catalog "
                        "repair)", integrity._key(prj, p), int(job.id)) for p, (s_, m_, h_) in exact.items()])


def repair_catalog(prj, ref, log=print) -> dict | None:
    """catalog_repair of one job and nothing else (refreshdiag --repair-catalog), under the job's refresh lock; None
    when its catalog is complete or it holds no refresh record, {skipped: why} when it may not run."""
    why = catalog_refusal(prj)
    if why:
        return dict(skipped=why)
    job = prj.job(ref)
    with _locked(job) as got:
        if not got:
            return dict(skipped=LOCK_SKIP)
        fj = job.find("fsc.json")
        if fj and os.path.exists(os.path.join(os.path.dirname(fj), PENDING)):
            return dict(skipped=f"an FSC refresh of this job was interrupted ({PENDING}): run refreshdiag --fsc")
        rec = prj.summary_of(job).get("fsc_refreshed")
        if not isinstance(rec, dict) or "originals" not in rec:
            return None
        return catalog_repair(prj, job, rec, log=log, explicit=True)


def _forget(prj, job, paths, note: str, log=print) -> None:
    """Rows of result files the refresh made and has removed again: trashed (not missing evidence). Never raises (a
    rollback or an undo goes on; a catalog that refuses it is logged)."""
    from . import integrity
    keys = [integrity._key(prj, p) for p in paths]
    if not keys:
        return
    try:
        why = catalog_refusal(prj)
        if why:
            raise RuntimeError(why)
        with prj._db() as c:
            c.executemany("UPDATE files SET status='trashed', note=? WHERE job_id=? AND role='output' AND path=? AND "
                          "status IN ('pending', 'done', 'error')", [(note, int(job.id), k) for k in keys])
    except Exception as e:                           # noqa: BLE001 - see above
        log(f"[refresh] {job.name}: integrity rows of removed files not marked trashed ({e!r})")


def _put_back(prj, job, plan: dict, log) -> list:
    """The originals of plan (as they were before the first refresh) copied back, the files it made removed; returns
    the paths restored. The integrity rows follow (rewritten: refresh; made: trashed)."""
    back = []
    for rel, relb in (plan.get("originals") or {}).items():
        src = os.path.join(job.path, relb)
        if os.path.exists(src):
            _put(src, os.path.join(job.path, rel))
            back.append(os.path.join(job.path, rel))
        else:
            log(f"[refresh] {job.name}: no copy of {rel} to put back ({relb})")
    made = [os.path.join(job.path, r) for r in plan.get("created") or []]
    gone = []
    for p in made:
        if os.path.exists(p):
            os.remove(p)
            gone.append(p)
    _registered(prj, job, back, [], log)
    _forget(prj, job, gone, "removed again by refreshdiag (FSC refresh undone)", log)
    return back


def refresh_fsc(prj, job, s: dict, log=print, sharpen: bool = True, locked: bool = False) -> dict | None:
    """The FSC set of a finished one-model job again from its files when its stored curves stop before the half maps'
    data do (module docstring: what is left alone, the headline rule, the order of the writes). sharpen: the job's own
    sharpening again too when it sharpened (resharpen; its files backed up first). Returns None (no FSC-set file, a
    class job), {skipped: why[, content_shell]}, {error, restored} (a step after the files were replaced failed: the
    job's files and summary were put back) or the record also kept as s["fsc_refreshed"] (with "sharpened":
    resharpen's numbers when it ran); s gets the new set's numbers. Takes the job's refresh lock (locked: the caller
    holds it - refresh(), which read s under it)."""
    import shutil
    fj = job.find("fsc.json")
    if fj is None or not handled(job):
        return None
    if job.status != "finished":
        return dict(skipped=f"not finished (status {job.status})")
    if not locked:
        with _locked(job) as got:
            if not got:
                return dict(skipped=LOCK_SKIP)
            return refresh_fsc(prj, job, s, log=log, sharpen=sharpen, locked=True)
    try:
        return _refresh_fsc(prj, job, s, fj, log, sharpen)
    finally:                                         # (the staging folder never stays behind)
        shutil.rmtree(os.path.join(job.path, ".fsc_refresh_tmp"), ignore_errors=True)


def _refresh_fsc(prj, job, s, fj, log, sharpen):
    import copy
    import shutil

    import torch

    from . import fscset
    from . import maputil
    from . import plots3d
    from .abinitio import fsc_maps
    from .jobs import fsc_set_curves
    ddir = os.path.dirname(fj)
    pend_p = os.path.join(ddir, PENDING)
    plan = None
    src = fj
    if os.path.exists(pend_p):                       # an earlier refresh stopped part way: finish what it planned
        try:
            plan = json.load(open(pend_p, encoding="utf-8"))
        except (OSError, ValueError) as e:
            return dict(error=f"an interrupted FSC refresh cannot be finished: its marker {pend_p} does not read "
                              f"({e!r}); kept as it is")
        rel, sbr = (plan.get("originals") or {}).get(os.path.relpath(fj, job.path)), plan.get("summary_backup")
        gone = [x or "(not in the marker)" for x in (rel, sbr) if not x or not os.path.exists(os.path.join(job.path, x))]
        if gone:
            return dict(error="an interrupted FSC refresh cannot be finished: its copies " + ", ".join(gone)
                              + f" are missing; its marker {pend_p} is kept")
        src = os.path.join(job.path, rel)
        s.clear()
        s.update(json.load(open(os.path.join(job.path, plan["summary_backup"]), encoding="utf-8")))
        sharpen = bool(plan.get("sharpening"))
        log(f"[refresh] {job.name}: an earlier refresh stopped part way ({PENDING}): finished as it planned, "
            "from the originals")
    try:
        d = json.load(open(src, encoding="utf-8"))
    except (OSError, ValueError):
        return None
    cv = d.get("curves") or {}
    if d.get("main_curve") != "corrected" or not all(k in cv for k in _SET_CURVES):
        return None                                  # (not an FSC set: DensityModify, an older job's plain curves)
    n_old, k_old = len(cv["unmasked"]), _last_shell(cv["unmasked"])
    if k_old >= n_old - 1 and plan is None:
        return dict(skipped="complete: the curves reach Nyquist")
    got = _fsc_inputs(job)
    if got is None:
        return _skip(job, fj, d, "no unfiltered half maps and mask to measure from")
    h1, h2, m, apix, mname = got
    n = int(h1.shape[0])
    box_a, ns = n * apix, n // 2 + 1
    box_old = float(d.get("box_a") or 0.0)
    if abs(box_old - box_a) > 1e-3 * box_a or n_old > ns:
        return _skip(job, fj, d, f"the files' shells are other frequencies than the stored set's (files: box {n}, "
                                 f"{box_a:.1f} A; the set: {box_old:.1f} A, {n_old} shells - a crop box): not "
                                 "re-cropped")
    k_new = fscset.content_shell(h1, h2)
    if k_new <= k_old + CONTENT_SLACK and plan is None:
        return _skip(job, fj, d, f"complete: the half maps hold data to shell {k_new}, where the curves end",
                     content_shell=k_new)
    helical = "z faces tapered" in str((d.get("masks") or {}).get("unmasked", ""))
    with torch.no_grad():
        remade = dict(tight=fsc_maps(h1 * m, h2 * m).numpy())
        if not helical:                              # (a helical set's unmasked curve is face-tapered: not remade here)
            remade["unmasked"] = fsc_maps(h1, h2).numpy()
    diff = {}
    for k, v in remade.items():
        old = _fit(cv[k], ns)[1:k_old + 1]
        new = np.asarray(v, float)[:ns][1:k_old + 1]
        ok = np.isfinite(old) & np.isfinite(new)
        diff[k] = round(float(np.abs(old[ok] - new[ok]).max()) if ok.any() else 0.0, 4)
    if max(diff.values()) > FSC_REPRODUCE:
        log(f"[refresh] {job.name}: FSC set not redrawn - the curves from {mname} and the half maps differ from the "
            f"stored ones by up to {max(diff.values()):.3f} over shells 1-{k_old} (not the files it was measured from)")
        return _skip(job, fj, d, f"the files do not remake the stored curves (largest difference "
                                 f"{max(diff.values()):.3f})", content_shell=k_new, difference=diff)
    diameter, dia_from = _diameter(job, d)
    headline = d.get("resolution_a")
    if headline is None:
        headline = s.get("resolution_solvent_mask_a") or s.get("resolution_a")
    headline = float(headline) if headline is not None else None
    stored_rule = d.get("fsc_rule") or "first_below"     # (files without it were read with the first shell below)
    extra = {k: _fit(v, ns) for k, v in cv.items() if k not in _OWN_CURVES}     # (never cut: kept as written)
    s0 = copy.deepcopy(s)                            # (the summary as found: put back if a later step fails)
    stored = d.get("resolutions") or {}
    before = {k: s[k] for k in SET_KEYS + READING_KEYS if k in s}
    before.update({k: v for k, v in stored.items() if k in SET_KEYS and k not in before})
    log(f"[refresh] {job.name}: FSC curves end at shell {k_old} of {n_old - 1} ({box_a / max(k_old, 1):.2f} A); the "
        f"half maps hold data to shell {k_new} ({box_a / max(k_new, 1):.2f} A): the FSC set again in {mname}")
    # 1. the new files in a hidden folder of the job (nothing the page reads changes yet)
    started_ns = time.time_ns()
    tmp = os.path.join(job.path, ".fsc_refresh_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.join(tmp, "data"))
    os.makedirs(os.path.join(tmp, "fig"))
    final = {}                                       # new file -> where it goes

    def out_tmp(name):
        p = _dest(job, name)
        q = os.path.join(tmp, "data", os.path.basename(p))
        final[q] = p
        return q
    rule_job = maputil.job_bridge_rule(job.params)
    leak_job = maputil.job_fsc_leakage(job.params)
    from .refinecore import stored_shared_limit         # (the band its record declares shared from one start)
    with _Rule(stored_rule), maputil.bridge_rule_scope(rule_job, leak=leak_job,
                                                       relion=maputil.job_fsc_relion(job.params)), \
            maputil.shared_band_scope(box_a, stored_shared_limit(s)):
        rep = fscset.report_halves(out_tmp, "", h1, h2, m, apix, d.get("title") or job.name, diameter,
                                   corrected=None, resolution_a=headline, directional=False, device="cpu",
                                   extra_curves=extra or None, helical=helical, regularised="regularised" in cv,
                                   band_edge="band_edge" in s, mask_edge="core" in cv or "mask_edge" in s, log=log)
        tj = out_tmp("fsc.json")
        for f_ in sorted(os.listdir(os.path.join(tmp, "data"))):  # (write_fsc's .star / .xml beside the .json, and
            q = os.path.join(tmp, "data", f_)                       #  anything else report_halves staged)
            if q not in final:
                nm = f_[len(job.prefix):] if f_.startswith(job.prefix) else f_
                final[q] = job.find(nm) or os.path.join(os.path.dirname(final[tj]), f_)
        cv2, curves, styles = fsc_set_curves(tj)
        recomputed = fscset._res(fscset.rise_guard(cv2["corrected"])[0], box_a)
        curve_name = s.get("resolution_info_curve") or "corrected"
        cur = cv2.get(curve_name, cv2["corrected"])
        readings = {k: maputil.resolution_info(cur, box_a, rule=stored_rule)[k] for k in READING_KEYS}
    final = {q: p for q, p in final.items() if os.path.exists(q)}
    reading_was = None
    if headline is not None:
        reading_was = _fix_headline(tj, next((q for q in final if q.endswith("fsc.star")), None), headline)
        if reading_was is not None and isinstance(rep.get("fsc_set"), dict):
            rep["fsc_set"]["resolution_corrected_a"] = headline
    if job.find("fsc.png"):
        fp = job.find("fsc.png")
        plots3d.fsc_figure(os.path.join(tmp, "fig", os.path.basename(fp)), curves, box_a, apix,
                           d.get("title") or job.name, styles=styles)
        for f_ in os.listdir(os.path.join(tmp, "fig")):              # (the png and its .plot.json / light copies)
            final[os.path.join(tmp, "fig", f_)] = os.path.join(os.path.dirname(fp), f_)
    kh = round(box_a / headline) if headline else None
    cut_headline = bool(headline) and (job.type in HEADLINE_FROM_CUT or (kh is not None and kh >= k_old - 1))
    # 2. the plan (originals as they are now, the files to be made, the sharpening) in the marker, the originals
    #    copied, then the files in place (fsc.json last)
    sharpening = sharpen and bool((job.params or {}).get("sharpen")) and isinstance(s.get("sharpened"), dict) \
        and "error" not in s["sharpened"]
    targets = list(dict.fromkeys(list(final.values()) + ([_dest(job, nm) for nm in SHARPEN_FILES] if sharpening
                                                         else [])))
    if plan is None:
        existing = [p for p in targets if os.path.exists(p)]
        originals, made = _backup(job, existing)
        sb = os.path.join(ddir, BACKUP_DIR, "summary.json.before")
        if not os.path.exists(sb):
            _write_json(sb, s0)
            made.append(sb)
        plan = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"), sharpening=sharpening, originals=originals,
                    created=[os.path.relpath(p, job.path) for p in targets if not os.path.exists(p)],
                    summary_backup=os.path.relpath(sb, job.path), backups_made=[os.path.relpath(p, job.path)
                                                                               for p in made])
        _write_json(pend_p, plan)
    snap = _snapshot(job)
    w_old = _read_bytes(_written_path(job))
    try:
        for q, p in sorted(final.items(), key=lambda kv: kv[1].endswith("fsc.json")):
            _put(q, p)
        shutil.rmtree(tmp, ignore_errors=True)
        rec = _finish(prj, job, s, plan, locals(), log)
    except Exception as e:                           # noqa: BLE001 - put the job back as it was, then report
        log(f"[refresh] {job.name}: FSC refresh failed after its files were replaced ({e!r}): putting them back")
        shutil.rmtree(tmp, ignore_errors=True)
        _put_back(prj, job, plan, log)
        own = [os.path.join(job.path, r) for r in plan.get("backups_made") or []]
        for q in own:                                # (this run's copies of what is in place again)
            if os.path.exists(q):
                os.remove(q)
        _forget(prj, job, own, "a copy of a rolled-back FSC refresh, removed", log)
        _restore_bytes(_written_path(job), w_old)
        s.clear()
        s.update(s0)
        prj.write_summary(job, s)
        os.remove(pend_p)
        return dict(error=repr(e), restored=True)
    os.remove(pend_p)
    sk = os.path.join(ddir, SKIPPED)
    if os.path.exists(sk):
        os.remove(sk)
    return rec


def _finish(prj, job, s, plan, v, log) -> dict:
    """refresh_fsc after its files are in place: the summary (the old set's keys into before, the new set's in), the
    sharpening as planned, the integrity rows of what was written or made, the audit entry. v: refresh_fsc's
    locals. Raises on any failure, a catalog that refuses the rows or the entry too (refresh_fsc then puts the job
    back)."""
    from . import maputil
    from .project import code_version
    rep, readings, before, box_a, k_old, k_new = (v[k] for k in ("rep", "readings", "before", "box_a", "k_old",
                                                                   "k_new"))
    headline, recomputed, ns = v["headline"], v["recomputed"], v["ns"]
    s0 = v["s0"]
    warnings = rep.pop("warnings", [])
    for k in SET_KEYS + READING_KEYS:
        s.pop(k, None)
    s.update({k: x for k, x in rep.items() if k not in ("resolution_unmasked_a", "resolution_corrected_a")})
    if any(k in before for k in READING_KEYS):       # (refinement_report's reading of the curve)
        s.update(readings)
    keep = [w for w in s.get("warnings", []) if not str(w).startswith(_SET_WARN + (CUT_HEADLINE_WARN,))]
    s["warnings"] = keep + [w for w in warnings if w not in keep]
    cv_ = code_version()
    rec = dict(date=time.strftime("%Y-%m-%d"), commit=(cv_.get("commit") or "")[:10], version=cv_.get("version") or "",
               reason=(f"the curves ended at shell {k_old} ({box_a / max(k_old, 1):.2f} A) while the half maps hold "
                       f"data to shell {k_new} ({box_a / max(k_new, 1):.2f} A): the end of the data was misread "
                       "by an earlier version (sharpen.content_end); the set is measured again from the job's half maps "
                       f"and {v['mname']}"),
               mask=v["mname"], shells_before=k_old + 1, shells_after=k_new + 1, shells=ns,
               data_to_a_before=round(box_a / max(k_old, 1), 3), data_to_a=round(box_a / max(k_new, 1), 3),
               resolution_a=headline, reading_curve=v["curve_name"], sphere_diameter_a=v["diameter"],
               sphere_from=v["dia_from"],
               rules=dict(fsc_rule=v["stored_rule"], fsc_bridge_rule=v["rule_job"], fsc_leakage=v["leak_job"]),
               current_rules=dict(fsc_rule=maputil.FSC_RULE, fsc_bridge_rule=maputil.BRIDGE_RULE,
                                  fsc_leakage=maputil.FSC_LEAKAGE, fsc_relion=maputil.RELION_CURVE),
               before=before, after={k: s.get(k) for k in set(before) | set(SET_KEYS) | set(READING_KEYS) if k in s},
               max_difference_on_stored_shells=v["diff"], originals=plan["originals"], created=plan["created"],
               summary_backup=plan["summary_backup"], started=plan["started"], project=os.path.abspath(prj.root),
               written=os.path.relpath(_written_path(job), job.path),
               backup_of="the files as they were before the first FSC refresh of this job since its last --undo")
    if headline is not None and abs(recomputed - headline) > HEADLINE_TOL:
        rec["resolution_recomputed_a"] = recomputed
        if v["cut_headline"]:
            rec["headline_from_cut_curve"] = True
            w = (f"{CUT_HEADLINE_WARN}: {headline:.2f} A was read from the FSC curve cut at "
                 f"{box_a / max(k_old, 1):.2f} A (by an earlier version); the full curve reads {recomputed:.2f} A - the "
                 "stored number is kept; run the job again for a headline measured on the whole curve")
            s["warnings"].append(w)
            log(f"[refresh] {job.name}: {w}")
        else:
            log(f"[refresh] {job.name}: the headline stays {headline:.3f} A; the redrawn corrected curve reads "
                f"{recomputed:.3f} A (fsc_refreshed.resolution_recomputed_a)")
    if v["reading_was"] is not None:
        rec["corrected_reading_a"] = v["reading_was"]
    if plan["sharpening"]:
        r = resharpen(prj, job, s, log=log)
        if r is None or "error" in r:
            raise RuntimeError(f"the sharpening could not be made again: {(r or {}).get('error', 'not sharpened')}")
        rec["sharpened"] = r
    rec["created"] = [x for x in plan["created"] if os.path.exists(os.path.join(job.path, x))]   # (made, checked)
    s["fsc_refreshed"] = rec
    rec["summary_keys"] = sorted(k for k in set(s) | set(s0) if s.get(k, "\0") != s0.get(k, "\0"))
    prj.write_summary(job, s)
    # the integrity record: rows of rewritten files refreshed, made files registered, nothing else touched
    now = _snapshot(job)
    snap = v["snap"]
    orig = {os.path.join(job.path, r) for r in plan["originals"]}
    made = [os.path.join(job.path, r) for r in rec["created"]] + \
        [os.path.join(job.path, r) for r in plan.get("backups_made") or []]
    unplanned = sorted(p for p, st in now.items() if snap.get(p) != st and p not in orig and p not in made
                       and not p.endswith("summary.json"))
    if unplanned:                                     # (written by the sharpening but not in SHARPEN_FILES)
        log(f"[refresh] {job.name}: also written, without a copy of the original: "
            + ", ".join(os.path.relpath(p, job.path) for p in unplanned))
        rec["unplanned"] = [os.path.relpath(p, job.path) for p in unplanned]
        prj.write_summary(job, s)
    _write_record(prj, job, sorted(orig) + made + unplanned + [os.path.join(job.path, r) for r in
                                                                 list(plan["originals"].values()) + [plan["summary_backup"]]]
                  + [os.path.join(job.path, "summary.json")], started_ns=v["started_ns"], replace=True)
    _registered(prj, job, sorted(orig) + [p for p in unplanned if p in snap],
                made + [p for p in unplanned if p not in snap], log, strict=True)
    _audit(prj, "job.fsc_refreshed", job, files=sorted(os.path.relpath(p, job.path) for p in v["final"].values()),
           originals=plan["originals"], created=rec["created"], headline_a=headline,
           shells_before=k_old + 1, shells_after=k_new + 1,
           reason="FSC curves cut by an earlier version measured again from the job's half maps and mask")
    log(f"[refresh] {job.name}: FSC set to shell {k_new}; headline {headline} A kept; "
        + ", ".join(f"{k} {before.get(k)} -> {rec['after'].get(k)}" for k in sorted(set(before) & set(rec["after"]))
                    if isinstance(before.get(k), (int, float)) and before.get(k) != rec["after"].get(k)))
    return rec


def undo_fsc(prj, ref, log=print, legacy_only: bool = False) -> dict:
    """A refresh_fsc taken back: the job's files as they were before it (the copies in data/fsc_before_refresh/), the
    files it made removed, the summary keys it changed as they were, fsc_refreshed removed; the integrity rows follow
    and the audit records job.fsc_refresh_undone. The copies it used move to fsc_before_refresh/undone_<time>/ (a
    later refresh copies the files as they are then). Holds the job's refresh lock throughout. legacy_only (--undo
    all): only refreshes made before the write record (no .written.json) - a folder linked into several projects is
    undone once, by the first, and its new refresh is not undone by the next project's --undo all. Returns {restored:
    files, removed, archived} or {skipped: why}."""
    import shutil
    why = catalog_refusal(prj)
    if why:
        return dict(skipped=why)
    job = prj.job(ref)
    with _locked(job) as got:
        if not got:
            return dict(skipped=LOCK_SKIP)
        fj = job.find("fsc.json")
        if fj and os.path.exists(os.path.join(os.path.dirname(fj), PENDING)):
            return dict(skipped=f"an FSC refresh of this job was interrupted ({PENDING} beside fsc.json): run the "
                                "refresh again to finish it (refreshdiag --fsc), then --undo")
        s = prj.summary_of(job)
        rec = s.get("fsc_refreshed")
        if not isinstance(rec, dict) or "originals" not in rec:
            return dict(skipped="no FSC refresh with copies of the originals recorded")
        if legacy_only and _read_record(job) is not None:
            return dict(skipped="refreshed with a write record (not undone by --undo all: name the job to undo it)")
        sb = os.path.join(job.path, rec.get("summary_backup") or "\0")
        if not os.path.exists(sb):
            return dict(skipped=f"the summary's copy is gone ({rec.get('summary_backup')})")
        old = json.load(open(sb, encoding="utf-8"))
        back = _put_back(prj, job, rec, log)
        for k in rec.get("summary_keys") or []:
            if k in old:
                s[k] = old[k]
            else:
                s.pop(k, None)
        s.pop("fsc_refreshed", None)
        prj.write_summary(job, s)
        bdir = os.path.dirname(sb)                   # the copies used: archived, out of the next refresh's way
        arch = os.path.join(bdir, "undone_" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(arch, exist_ok=True)
        used = [os.path.join(job.path, r) for r in list((rec.get("originals") or {}).values()) + [rec["summary_backup"]]]
        used.append(_written_path(job))              # (the record of what the refresh wrote goes with them)
        moved = []
        for q in used:
            if os.path.exists(q):
                shutil.move(q, os.path.join(arch, os.path.basename(q)))
                moved.append(os.path.join(arch, os.path.basename(q)))
        _forget(prj, job, used, "a copy archived by refreshdiag --undo", log)
        _registered(prj, job, [], moved, log)
        from . import audit
        audit.record(prj, "job.fsc_refresh_undone", job, restored=sorted(os.path.relpath(p, job.path) for p in back),
                     removed=rec.get("created") or [], refreshed=rec.get("date"),
                     archived=os.path.relpath(arch, job.path))
    log(f"[refresh] {job.name}: FSC refresh of {rec.get('date')} undone ({len(back)} files put back; the copies in "
        f"{os.path.relpath(arch, job.path)})")
    return dict(restored=[os.path.relpath(p, job.path) for p in back], removed=rec.get("created") or [],
                archived=os.path.relpath(arch, job.path))


def _sharpen_cut(job, content: int | None) -> bool:
    """Whether the job's own sharpening FSC (sharpen_fsc.json) stops before the half maps' data (content: their last
    shell when known, else measured here)."""
    from . import fscset
    p = job.find("sharpen_fsc.json")
    if p is None:
        return False
    try:
        cv = json.load(open(p, encoding="utf-8")).get("curves") or {}
    except (OSError, ValueError):
        return False
    v = cv.get("corrected") or cv.get("unmasked")
    if not v or _last_shell(v) >= len(v) - 1:
        return False
    if content is None:
        got = _fsc_inputs(job)
        if got is None:
            return False
        content = fscset.content_shell(got[0], got[1])
    return _last_shell(v) + CONTENT_SLACK < content


def _sphere_px(prj, job, path: str, apix: float) -> float | None:
    """The particle sphere's radius in voxels for a job without a mask (viewframe.frame_of's particle diameter), or
    None."""
    if prj is None or not path:
        return None
    try:
        from .viewframe import frame_of
        fr = frame_of(prj, path, job) or {}
        d = float(fr.get("diameter_a") or 0.0)
        return 0.5 * d / apix if d > 0 and apix > 0 else None
    except Exception:                                    # noqa: BLE001 - the window outline still shows it
        return None


def map_views(prj, job, s: dict, log=print) -> list | None:
    """map_views.png (before the solvent mask, the mask's outline and the window's edge) and map_views_masked.png
    (x the mask) again from the job's files (VIEW_TYPES only). The map before masking: <pre>map_nomask.mrc, else
    <pre>map.mrc (the heading says it is the map as written; so too a map_nomask.mrc lying exactly in the job's mask,
    which older jobs wrote as the map x the mask: plots3d.masked_already - one figure then). An
    InitialModel of one model, or of several from before the class layout (map_1.mrc ..., no class files), keeps its own figure (abinitio's: all its maps).
    Returns the files written, or None when the job has no such views."""
    import numpy as np

    from . import plots3d
    from .maputil import read_mrc
    from .project import has_classes
    if job.type not in VIEW_TYPES or not job.find("map_views.png"):
        return None
    classes = has_classes(job)
    if job.type == "InitialModel" and not classes:
        return None

    def rd(name):
        p = job.find(name)
        return (read_mrc(p) + (p,)) if p else (None, None, None)
    if classes:
        tab = s.get("class_table") or []
        ks = [int(r["cls"]) for r in tab]
        if not ks:                                  # (no class table: the class maps on disk)
            import re
            d = os.path.join(job.path, "maps")
            ks = sorted({int(m_.group(1)) for f in (os.listdir(d) if os.path.isdir(d) else [])
                         if (m_ := re.search(r"class(\d+)_map_nomask\.mrc$", f))})
        maps, masks, labels, pops, res = [], [], [], [], []
        by = {int(r["cls"]): r for r in tab}
        known, apix, path = True, 0.0, None
        for k in ks:
            v, ap, p = rd(f"class{k:02d}_map_nomask.mrc")
            m = rd(f"class{k:02d}_mask.mrc")[0]
            if v is not None and m is not None and m.shape == v.shape and plots3d.masked_already(v, m):
                known = False                       # (older jobs: map_nomask = the map x the mask)
            if v is None:
                v, ap, p = rd(f"class{k:02d}_map.mrc")
                known = known and (v is None or not np.any(v))
            if v is None:
                continue
            apix, path = ap, path or p
            r = by.get(k, {})
            maps.append(v)
            masks.append(m if m is not None and m.shape == v.shape else None)
            labels.append(f"class {k}")
            pops.append(int(r.get("particles") or 0))
            rr = r.get("resolution_solvent_mask_a") or r.get("resolution_a")
            res.append(float(rr) if rr else float("nan"))
        if not maps:
            return None
        sph = None if any(m is not None for m in masks) else _sphere_px(prj, job, path, apix)
        files = plots3d.class_summary_pair(job.out("map_views.png"), maps, labels, pops, res, job.name, masks,
                                           sphere_px=sph, known=known)
    else:
        v, apix, path = rd("map_nomask.mrc")
        known = v is not None
        if v is None:
            v, apix, path = rd("map.mrc")
        if v is None:
            return None
        m = rd("mask.mrc")[0]
        m = m if m is not None and m.shape == v.shape else None
        if known and m is not None and plots3d.masked_already(v, m):
            known = False                           # (older jobs: map_nomask = the map x the mask)
        files = plots3d.map_views_pair(job.out("map_views.png"), [np.asarray(v, np.float32)], ["map"], job.name,
                                       None if m is None else [m],
                                       sphere_px=None if m is not None else _sphere_px(prj, job, path, apix),
                                       known=known)
    log(f"[refresh] {job.name}: map views {', '.join(os.path.basename(f) for f in files)}")
    return files


def refresh(prj, ref, log=print, sharpen: bool = True, fsc: bool = True, only_fsc: bool = False) -> dict:
    """Redraw `ref`'s FSC set when its curves were cut short (fsc: refresh_fsc), its views figure, its own sharpening
    and local resolution (sharpen), its directional FSC and its map views (masked and not). only_fsc: the FSC set
    alone, and the sharpening only when the FSC set or sharpen_fsc.json was cut. A job that is not finished is left
    alone; a failure of the FSC step is reported and the other redraws still run. Everything - the summary read
    through the last write - holds the job's refresh lock; a job whose lock another refresh holds is left alone at
    once. Returns what was done ({fsc, views, sharpened: {before, after}, directional: numbers, map_views: files}) or
    {skipped: why}."""
    why = catalog_refusal(prj)
    if why:
        log(f"[refresh] nothing redrawn: {why}")
        return dict(skipped=why)
    job = prj.job(ref)
    if job.status != "finished":
        log(f"[refresh] {job.name}: not finished (status {job.status}): nothing redrawn")
        return dict(skipped=f"not finished (status {job.status})")
    with _locked(job) as got:
        if not got:
            log(f"[refresh] {job.name}: {LOCK_SKIP}: nothing redrawn")
            return dict(skipped=LOCK_SKIP)
        return _refresh(prj, job, log, sharpen, fsc, only_fsc)


def _refresh(prj, job, log, sharpen, fsc, only_fsc) -> dict:
    """refresh() under the job's refresh lock."""
    s = prj.summary_of(job)
    done = {}
    f = None
    if fsc or only_fsc:
        fj = job.find("fsc.json")
        try:
            rec0 = s.get("fsc_refreshed")
            if isinstance(rec0, dict) and "originals" in rec0 \
                    and not (fj and os.path.exists(os.path.join(os.path.dirname(fj), PENDING))):
                c = catalog_repair(prj, job, rec0, log=log)        # (only with evidence; never a file)
                if c:
                    done["catalog_repair"] = c
            f = refresh_fsc(prj, job, s, log=log, sharpen=sharpen, locked=True)
        except Exception as e:                       # noqa: BLE001 - the other redraws still run
            log(f"[refresh] {job.name}: FSC set not redrawn ({e!r})")
            f = dict(error=repr(e))
            s = prj.summary_of(job)
    if f is not None:
        if "sharpened" in f:                         # (a copy: f is the summary's own fsc_refreshed, written again
            f = dict(f)                              # by _redraw_rest)
            done["sharpened"] = f.pop("sharpened")
        done["fsc"] = f
    acted = f is not None and "skipped" not in f and "error" not in f
    if sharpen and not acted and "error" not in (f or {}) \
            and (not only_fsc or _sharpen_cut(job, (f or {}).get("content_shell"))):
        r = resharpen(prj, job, s, log=log)
        if r is not None:
            done["sharpened"] = r
            if "error" not in r:
                prj.write_summary(job, s)
    if only_fsc:
        log(f"[refresh] {job.name}: {done or 'nothing to redraw'}")
        return done
    try:
        return _redraw_rest(prj, job, s, log, done)
    finally:
        if acted:                                    # (the record's summary.json as the last write left it)
            _write_record(prj, job, [os.path.join(job.path, "summary.json")])


def _redraw_rest(prj, job, s, log, done) -> dict:
    """refresh()'s redraws after the FSC set: views, directional FSC, map views."""
    from . import diagnostics as dg
    from . import plots3d
    from .maputil import read_mrc
    vj = job.find("views.json")
    if vj and os.path.exists(job.find("views.png") or ""):
        v = json.load(open(vj, encoding="utf-8"))
        if "counts" in v:
            stats = {k: v[k] for k in ("scf", "occupied", "top10_share", "warnings") if k in v}
            plots3d.views_figure(job.out("views.png"), None, None, job.name, stats, counts=v,
                                 limit_tilt=s.get("search_limits") or 0.0, sym=str(job.params.get("sym") or ""))
            done["views"] = True
    h1p, h2p, mp = job.find("half1_unfil.mrc"), job.find("half2_unfil.mrc"), _mask_path(job)    # (the headline's mask)
    if h1p and h2p and mp and job.find("fsc_directional.json"):
        h1, apix = read_mrc(h1p)
        h2, _ = read_mrc(h2p)
        m, _ = read_mrc(mp)
        if h1.shape == h2.shape == m.shape:
            with dg.collection(prj, job):            # (the wrong-map clause asks whether the collection was tilted)
                d = dg.write_directional_fsc(job.out, h1, h2, apix, m, title_=job.name, device="cpu", log=log)
            old = s.get("directional_fsc") or {}
            s["directional_fsc"] = d
            w = [x for x in s.get("warnings", []) if not x.startswith(_DIR_WARN)]
            s["warnings"] = w + list(d.get("warnings", []))
            s["directional_refreshed"] = dict(cfar_before=old.get("cfar"), cfar=d.get("cfar"))
            prj.write_summary(job, s)
            done["directional"] = dict(cfar_before=old.get("cfar"), cfar=d.get("cfar"),
                                       sphericity=d.get("sphericity"), min_res_a=d.get("min_res_a"),
                                       max_res_a=d.get("max_res_a"))
    mv = map_views(prj, job, s, log=log)
    if mv:
        done["map_views"] = [os.path.basename(f) for f in mv]
    log(f"[refresh] {job.name}: {done or 'nothing to redraw'}")
    return done


UNDO_ALL_NOTE = ("[refresh] --undo all: every FSC refresh made before the write record is undone, also one whose catalog step "
                 "was complete (nothing is lost: run --fsc PROJECT_ROOT all after it to refresh them again, with full curves, "
                 ".star / .xml and the write record); refreshes with a record are left (name a job to undo one).")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    sharpen = "--no-sharpen" not in argv
    fsc, only_fsc, undo = "--no-fsc" not in argv, "--fsc" in argv, "--undo" in argv
    repair = "--repair-catalog" in argv
    argv = [a for a in argv if a not in ("--no-sharpen", "--fsc", "--no-fsc", "--undo", "--repair-catalog")]
    if len(argv) < 2:
        print(__doc__)
        return 2
    from . import gpu
    gpu.host_only(True, "refreshdiag: on the CPU, beside running jobs")
    from .project import Project
    prj = Project(argv[0])
    why = catalog_refusal(prj)
    if why:                                          # (before any job: nothing written)
        print(f"[refresh] nothing done: {why}. Run refreshdiag where the project's catalog may be written - on the "
              "machine of the dashboard that serves the project.")
        return 3
    refs = argv[1:]
    every = refs == ["all"]
    if every and undo and not repair:
        print(UNDO_ALL_NOTE)
    if every:
        rows = prj.jobs()
        refs = [int(r.id) for r in rows.itertuples() if getattr(r, "status", "") == "finished"]
    for r in refs:
        try:
            ref = int(r) if str(r).isdigit() else r
            if repair:
                print(f"[refresh] {r}: {repair_catalog(prj, ref) or 'catalog complete'}")
            elif undo:
                print(f"[refresh] {r}: {undo_fsc(prj, ref, legacy_only=every)}")
            else:
                refresh(prj, ref, sharpen=sharpen, fsc=fsc, only_fsc=only_fsc)
        except Exception as e:                              # one job's problem never stops the others
            print(f"[refresh] {r}: skipped ({e!r})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

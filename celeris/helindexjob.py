# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HelicalIndex ("Helical symmetry from layer lines"): candidate helical symmetries from the layer lines of filament
segments and / or of a map, a symmetry the user chooses from them, and that choice as an input of a helical
refinement.

Inputs (at least one; both allowed):

  segments  a filament 2D classification (or a Select of its classes, or a filament Extract / Polish / CtfRefine job):
            the sum of the segments' power spectra and the power spectrum of the sum, per class and over all
            segments (helspectra.py). A Class2D's stored spectra (jNNN_helical_spectra.npz, written at the end of its
            run, or an on-request computation of the Layer lines card by older versions) are reused when their grid reaches
            `res_a`; else they are computed from the particle images. A Select keeps the classes it selected (group 0
            = the counts-weighted mean of those classes); a Select made by rules (no classes) its own segments, in
            the classes they are in (computed from their images).
  map       any map job ("job:class" via `cls`): the map's axis put on z (`axis` auto: the principal axis of its
            density, helical._principal_axis; z: as it is), the map Fourier-cropped to the spectra's grid, projected
            along y at `azimuths` angles about the axis (side views, axis vertical), and from those projections the same
            two pictures: the mean of their power spectra (incoherent, = the sum of power spectra) and the power
            spectrum of their mean (coherent). Groups: 0 = all azimuths, then `azimuth_groups` sectors of 180 deg / k
            (a projection at phi + 180 is the mirror of the one at phi: the same power spectrum mirrored).

Each set of spectra is indexed by helindex.index_spectra (segments: the consensus of all segments and the largest
classes when `consensus` is on; a map: all azimuths, the radius from its radial density profile) and written in this
job's folder in helspectra's format (data/jNNN_helical_spectra.npz, data/jNNN_helical_spectra_map.npz), so the Layer
lines viewer (web/helspectra.js) and its endpoints (helspectra_api.py: state / view / index with tag "segments" or
"map") work on this job as on a Class2D. The map with its axis on z is maps/jNNN_aligned.mrc (the 3D view of the page).

The job proposes; it never applies a symmetry. The user chooses one on its page (a candidate row, or rise / twist /
point group typed): choose() stores summary `chosen` = {rise_a, twist_deg, sym, source, t} and appends to
`chosen_history`. From then on the job holds "helix" (jobinputs.OPTIONAL_HOLDS), and a Refine3D's `helix` input
takes it: jobinputs.apply fills helical_rise_a / helical_twist_deg / helical_sym left at their defaults and refuses
other values (the twist of either sign: a power spectrum does not show the hand). A HelicalSearch job holds "helix" too
(its best family, unless the user chose another on its page). A choice is changed in place while no job made with it
exists and no started HelicalSearch read it as its index (users_of); after that, choose(copy=True) makes a copy of this
job (its files, a new number) carrying the new choice.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from . import pathmap
from . import helindex as hi
from . import helspectra as hs
from .jobrules import HELIX_TYPES
from .jobspec import params_of, settings_of
from .project import Job, Project, logged

# HELIX_TYPES (jobrules): the jobs that hold "helix" (a chosen symmetry; the last three: jobs made before
# HelicalSymmetry took their work, helsymjob.py)
REFINED_TYPES = ("Refine3D",)     # ... and a finished helical refinement that refined its rise and twist (helical_search):
HELD_BY = HELIX_TYPES + REFINED_TYPES     # the symmetry it ended with (summary helical: the mean of the halves')
SEGMENT_TYPES = ("Class2D", "Select", "Extract", "Polish", "CtfRefine")
DITHER = 0.1              # map_spectra: white noise added to the map (x its voxels' sd; see there)
INDEX_FILES = {"segments": "helical_index_segments.json", "map": "helical_index_map.json"}


@dataclass
class HelicalIndexSettings:
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    res_a: float = 0.0              # segments: Nyquist of the spectra's grid (A); 0: the classification's own grid (its
                                    # stored spectra, no images read) or the stack's. Map: 0 = the map's own Nyquist
                                    # (the grid is at most 512 points wide with the 2x padding)
    rise_min_a: float = 1.0         # rise range indexed (A per subunit)
    rise_max_a: float = 30.0        # ...
    point_group: str = "C1"         # the point group about the axis, as you state it: one fixed
                                    # group (C1, C2, ...: e.g. C1 for a C1 refinement): only its lattices are indexed
    radius_a: float = 0.0           # the filament's outer radius (A); 0: segments - half the picking's filament width,
                                    # else the class average's edge; map - from its radial density profile
    consensus: bool = True          # segments: rank by the consensus of all segments and the largest classes (off: all
                                    # segments alone)
    coarse_res_a: float = 0.0       # the coarse operators listed are coarser than this (A; a C1 map's resolution). 0:
                                    # the map's resolution for the map, the spectra's Nyquist for the segments
    axis: str = "auto"              # map: auto (the principal axis of the density put on z) or z (the map's z axis)
    azimuths: int = 72              # map: side views at this many azimuths about the axis (over 360 deg)
    azimuth_groups: int = 4         # map: groups of neighbouring azimuths shown apart, beside all of them
    lowpass_a: float = 0.0          # map: low-pass before the projections (A); 0: as it is


# --------------------------------------------------------------------------------------------- what the job holds
def chosen_of(job: Job, summary: dict | None = None) -> dict | None:
    """The helical symmetry a finished HelicalSymmetry / HelicalIndex / HelicalScan / HelicalSearch job holds: the
    user's choice (summary `chosen`), for a HelicalSearch - and a HelicalSymmetry that searched a map - its best
    family when nothing was chosen; None when there is none (not finished, nothing chosen)."""
    if job.type not in HELD_BY or job.status != "finished":
        return None
    if summary is None:
        try:
            with open(os.path.join(job.path, "summary.json"), encoding="utf-8") as fh:
                summary = json.load(fh)
        except (OSError, ValueError):
            return None
    if job.type in REFINED_TYPES:
        return refined_of(summary)
    c = summary.get("chosen")
    if isinstance(c, dict) and float(c.get("rise_a") or 0) > 0:
        return dict(rise_a=float(c["rise_a"]), twist_deg=float(c["twist_deg"]), sym=str(c.get("sym") or "C1"),
                    source=c.get("source"))
    if job.type in ("HelicalSearch", "HelicalSymmetry") and float(summary.get("rise_a") or 0) > 0:
        return dict(rise_a=float(summary["rise_a"]), twist_deg=float(summary["twist_deg"]),
                    sym=str(summary.get("helical_sym") or "C1"), source="best family")
    return None


def refined_of(summary: dict) -> dict | None:
    """The symmetry a helical refinement refined (summary `helical` with search on: the mean of the two halves' final
    rise and twist, its point group); None for a refinement that kept the given values or was not helical."""
    h = summary.get("helical") if isinstance(summary, dict) else None
    if not isinstance(h, dict) or not h.get("search") or float(h.get("rise_a") or 0) <= 0:
        return None
    return dict(rise_a=float(h["rise_a"]), twist_deg=float(h["twist_deg"]), sym=str(h.get("sym") or "C1"),
                source="refined")


def chosen_only(job: Job) -> dict | None:
    """The symmetry the user chose on a job's page (summary `chosen`), never a search's best family: what an index
    input carries into a search (helsearch.index_file_seeds) - for a HelicalIndex the same as chosen_of."""
    if job.status != "finished":
        return None
    try:
        with open(os.path.join(job.path, "summary.json"), encoding="utf-8") as fh:
            c = json.load(fh).get("chosen")
    except (OSError, ValueError):
        return None
    if isinstance(c, dict) and float(c.get("rise_a") or 0) > 0:
        return dict(rise_a=float(c["rise_a"]), twist_deg=float(c["twist_deg"]), sym=str(c.get("sym") or "C1"),
                    source=c.get("source"))
    return None


def helix_text(h: dict) -> str:
    return f"rise {h['rise_a']:.4f} Å · twist {h['twist_deg']:.3f}° · {h['sym']}"


HELIX_FIELDS = (("helical_rise_a", "rise_a", 0.0), ("helical_twist_deg", "twist_deg", 0.0), ("helical_sym", "sym", "C1"))


def _entries(g) -> list | None:
    """A per-class helical setting as typed: its entries (a list or tuple; a text of values separated by , or ;; one
    value). An empty entry is a class left empty, wherever it is in a list; in a text, empty ones at the end are no
    entries (a trailing comma). A list keeps every position: (-94, "") is two classes, the second left empty (its
    trailing blank dropped made it one value, given to every class - the second class refined with the other hand).
    None: nothing given."""
    if g is None:
        return None
    if isinstance(g, str):
        g = [x.strip() for x in g.replace(";", ",").split(",")]
        while len(g) > 1 and g[-1] == "":
            g.pop()
        return g
    return list(g) if isinstance(g, (list, tuple)) else [g]


def _blank(x, sym: bool = False) -> bool:
    """An entry that states nothing: empty, the number 0 of either sign in any spelling, C1 for a point group. Text
    that is no number is not blank (float() refuses it where it is read)."""
    t = "" if x is None else str(x).strip()
    if t == "" or (sym and t.upper() == "C1"):
        return True
    try:
        return float(t) == 0
    except ValueError:
        return False


def fill_settings(project: Project, spec, ref, given: dict) -> tuple[int, dict]:
    """A `helix` input (jobinputs.apply): (the job's id, the helical settings it fills). Settings left at their
    defaults are filled; one given with another value is refused (the twist of either sign: the hand is the user's).
    A consumer whose helical settings are one per class (HeteroRefine) gets one value for every class; a list given
    there passes only when every entry is the held value (or the default)."""
    import dataclasses
    from .jobinputs import parse_ref
    per_class = any(f.name == "helical_rise_a" and isinstance(f.default, tuple)
                    for f in dataclasses.fields(spec.settings))
    if per_class:
        orig, given = dict(given), dict(given)
        for f, _, default in HELIX_FIELDS:
            g = _entries(given.get(f))
            if g is not None:
                try:
                    vals = {str(x).strip().upper() if f == "helical_sym" else
                            (abs(float(x)) if f == "helical_twist_deg" else float(x)) for x in g
                            if not _blank(x, f == "helical_sym")}
                except (TypeError, ValueError):
                    raise ValueError(f"{spec.type}: {f} = {g!r} is not a list of numbers") from None
                if len(vals) > 1:
                    raise ValueError(f"{spec.type}: {f} gives several values ({', '.join(map(str, sorted(vals)))}) "
                                     "but the helix input holds one for every class: clear one or the other")
                given[f] = next(iter(vals)) if vals else None
        # the twists as typed, one entry per class: the same entries and the same rule for an empty one as above (a
        # -0.0 counted as a second value there and as empty here; "94," was one value there and two classes here)
        tw = _entries(orig.get("helical_twist_deg"))
        tw = [] if tw is None else tw
        blank = [_blank(x) for x in tw]
        jid, out = fill_settings(project, _Scalar(spec), ref, given)
        out = {k: (v,) for k, v in out.items()}
        if tw and not all(blank):
            # a hand typed (one value, or one per class): kept, with the held |twist|. One typed value lost its sign
            # here (-94 became the held +94: the mirrored screw refined), and a class left at 0 between typed ones
            # was dropped from the list; it takes the held twist, in its place.
            held = fill_settings(project, _Scalar(spec), ref, dict(given, helical_twist_deg=None))[1]["helical_twist_deg"]
            out["helical_twist_deg"] = tuple(held if b else math.copysign(abs(held), float(x))
                                             for x, b in zip(tw, blank))
        return jid, out
    from .jobinputs import parse_ref
    j = project.job(parse_ref(ref)[0])
    if j.type not in HELD_BY:
        raise ValueError(f"{spec.type}: the helix input takes a Helical symmetry job (or a HelicalIndex, HelicalSearch "
                         f"or HelicalScan job), or a helical Refine3D that refined its rise and twist, not {j.name}")
    h = chosen_of(j)
    what = f"{j.type} {j.id:03d}"
    if j.status == "deleted":
        raise ValueError(f"{spec.type}: {what} was deleted: clear the helix input (the helical values stay as typed)")
    if h is None and j.type in REFINED_TYPES:
        raise ValueError(f"{spec.type}: {what} " + ("has not finished" if j.status != "finished" else
                         "did not refine a helical symmetry (helical_search off, or not a helical refinement)") +
                         ": clear the helix input, or choose a refinement that searched the rise and twist")
    if h is None:
        if j.status != "finished":
            raise ValueError(f"{spec.type}: {what} has not finished: once it has, choose a symmetry on its page "
                             "(Choose…), then make this job")
        raise ValueError(f"{spec.type}: choose a symmetry on {what}'s page first (Choose… on a candidate, or the "
                         "rise and twist typed): it holds candidates, none is chosen")
    out = {}
    for f, k, default in HELIX_FIELDS:
        g = given.get(f)
        want = h[k]
        if g in (None, ""):
            out[f] = want
            continue
        if f == "helical_sym":
            gs = str(g).strip().upper()
            if gs in ("", default):
                out[f] = want
            elif gs != str(want).upper():
                raise ValueError(f"{spec.type}: {f} is {gs}, but {what} holds {want} ({helix_text(h)}). Leave it, or "
                                 "clear the helix input to type your own")
            continue
        try:
            gv = float(g)
        except (TypeError, ValueError):
            raise ValueError(f"{spec.type}: {f} = {g!r} is not a number") from None
        if gv == default:
            out[f] = want
        elif f == "helical_rise_a" and abs(gv - want) > 5e-4 * want + 1e-6 or \
                f == "helical_twist_deg" and abs(abs(gv) - abs(want)) > 5e-3:
            raise ValueError(f"{spec.type}: {f} is {gv:g}, but {what} holds {helix_text(h)}. Choose that value on "
                             f"its page (Choose…), or clear the helix input to type your own")
        else:
            out[f] = gv                       # (its own value: the other hand of the twist, a rounding)
    return j.id, out


class _Scalar:
    """A spec seen with scalar helical settings (fill_settings on a per-class consumer)."""
    def __init__(self, spec):
        self.type = spec.type

        @dataclass
        class _S:
            helical_rise_a: float = 0.0
        self.settings = _S


def segment_particles(project: Project, job: Job):
    """The particles job of a HelicalSymmetry's (HelicalIndex's, HelicalScan's) segments for a helical refinement (a
    Class2D's extraction, a Select or an extraction itself; None without segments)."""
    sid = (job.params or {}).get("segments")
    if job.type not in ("HelicalSymmetry", "HelicalIndex", "HelicalScan") or sid in (None, "", 0):
        return None
    try:
        sj = project.job(sid)
    except (KeyError, ValueError):
        return None
    return sj.params.get("particles") if sj.type == "Class2D" else sj.id


def users_of(project: Project, job: Job) -> list[dict]:
    """The jobs that used this job's chosen symmetry: made with it (param helix = its id: its values are in their
    settings) and not failed / cancelled / deleted, or started with it - a HelicalSearch whose index it is (param
    index: it reads the choice when it runs) once started, and any of them failed / stopped after it had started
    (param run_started: its results came from that choice). Its choice is then not changed in place (choose)."""
    out = []
    for r in project.jobs().itertuples():
        try:
            p = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        made = str(p.get("helix") or "") == str(job.id)
        read = str(p.get("index") or "") == str(job.id) and r.type in ("HelicalSearch", "HelicalSymmetry")
        if r.status == "deleted" or not (made or read):
            continue
        started = r.status in ("running", "finished") or (r.status in ("failed", "cancelled") and
                                                           bool(p.get("run_started")))
        if started or (made and r.status not in ("failed", "cancelled")):
            out.append(dict(id=int(r.id), name=r.name, type=r.type, status=r.status))
    return out


NOTHING_CHOSEN = "nothing is chosen yet"      # the start of the warning a finished index / scan gives until a choice


def choose(project: Project, ref, rise_a: float, twist_deg: float, sym: str = "C1", source=None,
           copy: bool = False) -> dict:
    """The user's choice of a helical symmetry on a finished HelicalIndex / HelicalSearch job: summary `chosen` (and
    `chosen_history`). Refused for an invalid symmetry. When jobs were already made with this job's choice, nothing
    changes and the answer is dict(needs_choice=True, users, chosen); with copy=True a copy of this job (its files, a
    new job number) carries the new choice instead. Returns dict(job, chosen, copied)."""
    from .helical import parse_point_group
    j = project.job(ref)
    if j.type not in HELIX_TYPES:
        raise ValueError(f"{j.name}: a symmetry is chosen on a Helical symmetry job (or a HelicalIndex, HelicalSearch "
                         "or HelicalScan job)")
    if j.status != "finished":
        raise ValueError(f"{j.name} has not finished")
    rise, tw = float(rise_a), float(twist_deg)
    if not (rise > 0 and math.isfinite(rise)) or not (math.isfinite(tw) and -180.0 < tw <= 180.0):
        raise ValueError("a helical symmetry: rise > 0 Å, twist in (-180, 180] deg")
    sym = str(sym or "C1").strip().upper()
    parse_point_group(sym)
    new = dict(rise_a=round(rise, 5), twist_deg=round(tw, 5), sym=sym, source=source if source not in ("", None)
               else "typed", t=round(time.time(), 1))
    old = project.summary_of(j).get("chosen")
    if isinstance(old, dict) and all(old.get(k) == new[k] for k in ("rise_a", "twist_deg", "sym")):
        return dict(job=j.name, chosen=old, copied=False, unchanged=True)
    held = chosen_of(j)                         # (a search's best family: what its users were made with)
    same = held is not None and abs(held["rise_a"] - new["rise_a"]) < 1e-4 and \
        abs(held["twist_deg"] - new["twist_deg"]) < 1e-4 and str(held["sym"]).upper() == sym
    users = [] if same else users_of(project, j)     # the same values made the choice: nobody's input changes
    if users and not copy:
        return dict(needs_choice=True, users=users, chosen=chosen_of(j), job=j.name)
    s = project.summary_of(j)
    hist = list(s.get("chosen_history") or []) + [new]
    warns = [w for w in (s.get("warnings") or []) if not str(w).startswith(NOTHING_CHOSEN)]    # (chosen now)
    if users:                                   # a copy finished with the new choice already in its summary
        target = copy_job(project, j, dict(chosen=new, chosen_history=hist, warnings=warns))
        return dict(job=target.name, chosen=new, copied=True)
    s["chosen_history"], s["chosen"], s["warnings"] = hist, new, warns
    project.write_summary(j, s)
    return dict(job=j.name, chosen=new, copied=False)


def copy_job(project: Project, j: Job, extra: dict | None = None) -> Job:
    """A finished job copied under a new number (its result files, prefixes renamed; summary kept with copied_from):
    a symmetry chosen again after the first one was used."""
    p = {k: v for k, v in (j.params or {}).items() if not k.startswith("run_")}
    new = project.new_job(j.type, p, [project.job(n).id for n in _inputs(project, j)], (j.label or "") + "_copy")
    for sub in ("maps", "figures", "data", "models"):
        d = os.path.join(j.path, sub)
        if not os.path.isdir(d):
            continue
        for root, _, files in os.walk(d):
            for f in files:
                rel = os.path.relpath(os.path.join(root, f), j.path)
                name = os.path.basename(rel)
                name = new.prefix + name[len(j.prefix):] if name.startswith(j.prefix) else name
                dst = os.path.join(new.path, os.path.dirname(rel), name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(os.path.join(root, f), dst)
    s = project.summary_of(j)
    s["copied_from"] = j.id
    s.update(extra or {})
    project.set_status(new, "finished", s)
    return project.job(new.id)


def _inputs(project: Project, j: Job) -> list:
    r = project.jobs()
    row = r[r["id"] == j.id]
    return json.loads(row["inputs"].iloc[0]) if len(row) else []


# --------------------------------------------------------------------------------------------- making the job
def helical_index_job(project: Project, segments, map_in, s: HelicalIndexSettings, label: str = "") -> Job:
    """A HelicalIndex job on filament segments (a Class2D / Select / Extract of them), a map job, or both."""
    from .jobinputs import need
    if segments in (None, "", 0) and map_in in (None, "", 0):
        raise ValueError("HelicalIndex: give the filament segments (a 2D classification or extraction of them), a map, "
                         "or both")
    if not 0 < s.rise_min_a < s.rise_max_a:
        raise ValueError("rise range: 0 < rise_min_a < rise_max_a")
    if str(s.axis).lower() not in ("auto", "z"):
        raise ValueError("axis: auto or z")
    if not 8 <= int(s.azimuths) <= 720:
        raise ValueError("azimuths: 8 to 720 side views")
    if not 1 <= int(s.azimuth_groups) <= 12:
        raise ValueError("azimuth_groups: 1 to 12")
    from . import helindex as hi                    # a wrong group failed after the spectra (as HelicalScan refuses it)
    hi.point_groups(hi.IndexSettings(point_group=str(s.point_group or "C1")))
    params, ins = dict(params_of(s)), []
    if segments not in (None, "", 0):
        sj = project.job(segments)
        if sj.type not in SEGMENT_TYPES:
            raise ValueError(f"HelicalIndex: segments must be a {'/'.join(SEGMENT_TYPES)} job, not {sj.name}")
        if sj.status == "finished" and not hs.is_filament(project, sj) and not _filaments(project, sj):
            raise ValueError(f"HelicalIndex: {sj.name} holds no filament segments (no psi priors from a filament "
                             "picking)")
        ins.append(sj)
        params["segments"] = sj.id
    if map_in not in (None, "", 0):
        mj = need(project, map_in, ("map",), "HelicalIndex")
        ins.append(mj)
        params["map"] = mj.id
    tag = (f"_on{params['segments']:03d}" if "segments" in params else "") + \
        (f"_map{params['map']:03d}" if "map" in params else "")
    return project.new_job("HelicalIndex", params, ins, label or ("layerlines" + tag))


def _filaments(project, j) -> bool:
    from .jobinputs import _filaments as f
    return f(project, j)


# --------------------------------------------------------------------------------------------- the segments
def _linear(d: dict) -> dict:
    """A stored (log10) result back to linear power, as _result holds it."""
    def lin(a):
        a = np.asarray(a, np.float64)
        return np.where(np.isfinite(a), 10.0 ** np.where(np.isfinite(a), a, 0.0), 0.0)
    return dict(sum_ps=lin(d["sum_ps"]), ps_sum=lin(d["ps_sum"]), avg=np.asarray(d["avg"], np.float32),
                meta=json.loads(json.dumps(d["meta"])))


def _subset(res: dict, classes: list[int]) -> dict:
    """The groups of the given 1-based classes, group 0 made again from them (counts-weighted)."""
    m = res["meta"]
    lab = [int(c) for c in m["classes"]]
    gs = [g for g in range(1, len(lab)) if lab[g] in set(classes)]
    if not gs:
        raise ValueError(f"none of the classes {classes} is in the spectra")
    counts = np.asarray(m["counts"], np.float64)[gs]
    s0, p0, a0 = hs._all_group(res["sum_ps"][gs], counts, res["avg"][gs], int(m["box"]), int(m["pad"]))
    out = dict(sum_ps=np.concatenate([s0[None], res["sum_ps"][gs]]), ps_sum=np.concatenate([p0[None], res["ps_sum"][gs]]),
               avg=np.concatenate([a0[None], res["avg"][gs]]), meta=dict(m))
    out["meta"].update(counts=[int(counts.sum())] + [int(c) for c in counts], classes=[0] + [lab[g] for g in gs],
                       angles=[0.0] + [m["angles"][g] for g in gs])
    return out


def segment_spectra(project: Project, sj: Job, s: HelicalIndexSettings, dev, log=print) -> tuple[dict, dict]:
    """The segments' spectra (_result, linear) and where they came from: a stored set of the classification (or of
    the extraction) whose grid reaches s.res_a, else computed from the images (helspectra.compute)."""
    from .jobinputs import selection_origin
    src, keep, uids = sj, None, None
    if sj.type == "Select":
        o = selection_origin(project, sj)
        if o is not None and o.type == "Class2D":
            src, keep = o, [int(k) for k in sj.params.get("classes") or []] or None
            if keep is None:                       # chosen by rules, not classes: its own particles, in their classes
                uids = np.asarray(project.selected_uids(sj), np.int64)
    info = dict(job=sj.name, spectra_of=src.name, classes=keep)
    want = float(s.res_a or 0)
    vs = hs.variants(project, src) if uids is None else []     # (stored spectra hold all the classes' segments)
    ok = [v for v in vs if (v["tag"] == "job" and not want) or (want and v["meta"]["nyquist_a"] <= want * 1.01)]
    if uids is not None:
        log(f"[helindex] {sj.name}: {len(uids):,} segments chosen by rules - their spectra from the particle images "
            f"of {src.name}, in the classes they are in")
        res = hs.compute(project, src, want, hs.PAD, dev, log, uids=uids)
        info.update(reused=None, particles=int(len(uids)))
        keep = [int(c) for c, k in zip(res["meta"]["classes"], res["meta"]["counts"]) if int(c) > 0 and int(k) > 0]
        if not keep:
            raise ValueError(f"{sj.name}: none of its particles is in a class of {src.name}")
        info["classes"] = keep
    elif ok:                                       # the coarsest one that reaches the grid asked for
        v = ok[0] if not want else max(ok, key=lambda x: x["meta"]["nyquist_a"])
        res = _linear(hs.load(v["path"]))
        info["reused"] = pathmap.rel(v["path"], project.root)
        log(f"[helindex] the spectra of {src.name} as stored ({info['reused']}, Nyquist "
            f"{res['meta']['nyquist_a']:.2f} A): no images read")
    else:
        log(f"[helindex] {src.name}: the spectra from the particle images" + (f" (Nyquist {want:g} A)" if want else ""))
        res = hs.compute(project, src, want, hs.PAD, dev, log)
        info["reused"] = None
    if keep:
        res = _subset(res, keep)
        log(f"[helindex] {sj.name} keeps classes {', '.join(map(str, keep))}: {res['meta']['counts'][0]:,} segments"
            + (" (its own)" if uids is not None else ""))
    res["meta"].update(job=sj.name, spectra_of=src.name)
    return res, info


# --------------------------------------------------------------------------------------------- the map
def fourier_crop(v: torch.Tensor, b: int) -> torch.Tensor:
    """A cubic map on a b^3 box by Fourier cropping (the same field of view; voxel values kept), its centre voxel
    n // 2 -> b // 2. An odd size goes through voltools.fourier_resize (about the centre voxel): about voxel 0, as
    below, an odd box put the centre (n // 2) b / n, up to half a voxel from b // 2 (jobs.map_to_box's rule)."""
    n = v.shape[0]
    if b >= n:
        return v
    if n % 2 or b % 2:
        from .voltools import fourier_resize
        return fourier_resize(v, b)
    f = torch.fft.fftshift(torch.fft.fftn(v))
    o = n // 2 - b // 2
    c = f[o:o + b, o:o + b, o:o + b]
    return torch.fft.ifftn(torch.fft.ifftshift(c)).real * (b / n) ** 3


def side_views(v: torch.Tensor, azimuths_deg) -> torch.Tensor:
    """Projections along y of a map (z, y, x) turned about z by each azimuth: (n, z, x), the axis along the rows."""
    from .engine import rot_grid
    bz, by, bx = v.shape
    x = v[:, None]
    out = []
    for a in azimuths_deg:
        g = rot_grid(torch.tensor([float(a)], device=v.device), by, by)
        r = F.grid_sample(x, g.expand(bz, -1, -1, -1), mode="bilinear", padding_mode="zeros", align_corners=False)
        out.append(r[:, 0].sum(1))
    return torch.stack(out)


def window(b: int, radius_px: float, dev) -> torch.Tensor:
    """The side views' window (rows z, columns x): the whole length along the axis with a cosine taper over its last
    8 % at each end, across it the filament's radius + 8 % of the box with a cosine edge of 5 %. The views are not
    turned, so a rectangle is as good as a circle here and keeps the full length: a circle shortened the filament
    near the box edge and broadened every layer line."""
    def edge(c, inner, w):
        t = ((c.abs() - inner) / max(w, 1e-3)).clamp(0, 1)
        return 0.5 + 0.5 * torch.cos(math.pi * t)
    c = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    half = 0.5 * b
    wz = edge(c, half - 0.08 * b - 1, 0.08 * b)
    rx = min(radius_px + 0.08 * b, half - 0.05 * b - 1)
    wx = edge(c, rx, 0.05 * b)
    return wz[:, None] * wx[None, :]


def map_spectra(vol, apix: float, s: HelicalIndexSettings, dev, log=print) -> tuple[dict, torch.Tensor, dict]:
    """The spectra of a map's side views (_result kind "map", linear), the map with its axis on z (on the spectra's
    box) and what was done (axis, radius, grid)."""
    from . import helical as hx
    from .helsearch import _outer_radius
    t0 = time.perf_counter()
    v = torch.as_tensor(np.asarray(vol, np.float32) if not torch.is_tensor(vol) else vol, dtype=torch.float32).to(dev)
    n0 = int(v.shape[0])
    b = hs.grid_box(n0, float(apix), float(s.res_a or 0))
    v = fourier_crop(v, b)
    ap = n0 * float(apix) / b
    if s.lowpass_a:
        v = hx._lowpass(v, ap, float(s.lowpass_a))
    axis = dict(mode=str(s.axis).lower())
    if axis["mode"] == "auto":
        a, com = hx._principal_axis(v)
        v = hx.moved_map(v, hx._rot_to(a), com)
        axis.update(tilt_deg=round(math.degrees(math.acos(min(1.0, abs(float(a[2]))))), 2),
                    offset_a=round(float(com[:2].norm()) * ap, 2))
    outer = float(s.radius_a) or _outer_radius(v, ap)
    G = max(1, int(s.azimuth_groups))
    n = int(s.azimuths)
    az = np.arange(n) * 360.0 / n
    sector = (np.floor((az % 180.0) / (180.0 / G)).astype(np.int64)).clip(0, G - 1)
    img = side_views(v, az)                                   # (n, b, b): rows z, columns x
    # a little white noise (DITHER x the map's sd per voxel, projected: x sqrt(b); seeded): a map without noise - a
    # model's map, a masked or symmetrised one - has a power spectrum falling by many decades, and in its log the
    # window's side lobes between the layer lines read as lines (synthetic C3 helix: 0 lines found without, 7 with
    # 0.1, the truth first); far below the noise of any map from images
    g = torch.Generator(device="cpu").manual_seed(0)
    sd = DITHER * float(v.std()) * math.sqrt(b)
    img = img + sd * torch.randn(img.shape, generator=g).to(img.device)
    c = (torch.arange(b, device=img.device, dtype=torch.float32) - b // 2) * ap
    bgc = c.abs() > outer
    if int(bgc.sum()) < 4:
        bgc = c.abs() > 0.4 * b * ap
    img = img - img[:, :, bgc].mean((1, 2))[:, None, None]
    img = img * window(b, outer / ap, img.device)
    acc = hs.Accumulator(G + 1, b, hs.PAD, img.device, coherent=True)
    ft = torch.fft.rfft2(img, norm="forward")
    for i in range(0, n, 16):
        sl = slice(i, i + 16)
        acc.add(ft[sl], np.zeros(len(az[sl]), np.int64), np.zeros(len(az[sl])))
        acc.add(ft[sl], 1 + sector[sl], np.zeros(len(az[sl])))
    sums, avg = acc.mean()
    ps_sum = hs.spectra_of_images(avg, b, hs.PAD)
    names = ["all azimuths"] + [f"{k * 180 / G:.0f}–{(k + 1) * 180 / G:.0f}° (+180°)" for k in range(G)]
    res = hs._result("map", sums, ps_sum, avg, acc.n.numpy().astype(np.int64), ap, b, hs.PAD, list(range(G + 1)),
                     [0.0] * (G + 1), source="map", group_names=names, radius_a=round(outer, 1), azimuths=n,
                     axis=axis, seconds=round(time.perf_counter() - t0, 2))
    log(f"[helindex] map: {n} side views on a {b}^3 box ({ap:.2f} A/px, Nyquist {2 * ap:.2f} A), axis {axis['mode']}"
        + (f" (principal axis {axis['tilt_deg']} deg from z)" if "tilt_deg" in axis else "")
        + f", outer radius {outer:.0f} A, {time.perf_counter() - t0:.1f} s")
    return res, v, dict(axis=axis, radius_a=round(outer, 1), box=b, apix=round(ap, 4), box_in=n0,
                        apix_in=round(float(apix), 4), azimuths=n)


# --------------------------------------------------------------------------------------------- the run
def _index_settings(s: HelicalIndexSettings) -> hi.IndexSettings:
    return hi.IndexSettings(rise_min_a=float(s.rise_min_a), rise_max_a=float(s.rise_max_a),
                            point_group=str(s.point_group or "C1"),
                            radius_a=float(s.radius_a))


def _rows(ix: dict, source: str, n: int = 10) -> list[dict]:
    out = []
    for f in (ix.get("families") or [])[:n]:
        g = f["generator"]
        out.append(dict(source=source, rank=f["rank"], rise_a=g["rise_a"], twist_deg=g["twist_deg"], sym=g["sym"],
                        pitch_a=g.get("pitch_a"), explained=g.get("explained"), missing=g.get("missing"),
                        same_lines_as=(f.get("order_shift_of") or {}).get("rank")))
    return out


def _same(a: dict, b: dict) -> bool:
    return a["sym"] == b["sym"] and abs(a["rise_a"] - b["rise_a"]) <= 0.01 * b["rise_a"] and \
        abs(abs(a["twist_deg"]) - abs(b["twist_deg"])) <= 0.5


def _device():
    return hs._device("auto")


def key(s: dict) -> str:
    c = s.get("chosen")
    if isinstance(c, dict) and c.get("rise_a"):
        return f"chosen {c['rise_a']:.3f} Å · {c['twist_deg']:.2f}° · {c.get('sym', 'C1')}"
    b = (s.get("candidates") or [None])[0]
    return f"best {b['rise_a']:.3f} Å · {abs(b['twist_deg']):.2f}° · {b['sym']} · not chosen" if b else ""


def index_segments(project: Project, job: Job, sj: Job, s, dev, log=print) -> tuple[dict, dict, dict]:
    """The segments' route of a HelicalIndex (and of a HelicalSymmetry): their spectra written in the job's folder
    (helspectra's FILE, its figure), indexed. Returns (the summary's "segments" entry, the index, the stored spectra as
    read back - log10, as every reader has them)."""
    res, info = segment_spectra(project, sj, s, dev, log)
    hs.save(job.out(hs.FILE), res)
    try:
        hs.spectra_figure(job.out("helical_spectra.png"), res)
    except Exception as e:                       # noqa: BLE001 - a picture of the file, not the result
        log(f"[helindex] spectra figure not drawn: {e}")
    d = hs.load(job.find(hs.FILE))
    width = hs._width(project, job)
    ix = hi.index_spectra(d, None if s.consensus else 0, _index_settings(s), width, float(s.coarse_res_a or 0))
    m = d["meta"]
    entry = dict(info, segments=int(m["counts"][0]), classes_n=len(m["counts"]) - 1, grid=m["grid"],
                 nyquist_a=round(m["nyquist_a"], 2), lines=len(ix.get("lines") or []),
                 radius_a=ix.get("radius_a"), group=ix.get("group"))
    return entry, ix, d


def index_map(project: Project, job: Job, inp: dict, mj_name: str, res_job: float, s, dev, log=print,
              aligned: str = "aligned.mrc") -> tuple[dict, dict]:
    """The map's route of a HelicalIndex (and of a HelicalSymmetry): the side views' spectra of inp["map"] (a
    voltools.job_maps dict) written in the job's folder (MAP_FILE, its figure, the map with its axis on z as
    `aligned`), indexed. res_job: the map job's resolution (0: not known). Returns (the summary's "map" entry, the
    index)."""
    from .maputil import write_mrc
    res, al, info = map_spectra(inp["map"], float(inp["apix"]), s, dev, log)
    hs.save(job.out(hs.MAP_FILE), res)
    write_mrc(job.out(aligned), al.cpu(), info["apix"])
    try:
        hs.spectra_figure(job.out("helical_spectra_map.png"), res)
    except Exception as e:                       # noqa: BLE001
        log(f"[helindex] map spectra figure not drawn: {e}")
    d = hs.load(job.find(hs.MAP_FILE))
    res_map = float(s.coarse_res_a or 0) or res_job or 0.0
    ix = hi.index_spectra(d, 0, _index_settings(s), None, res_map)
    entry = dict(info, job=mj_name, cls=inp.get("cls"), resolution_a=inp.get("resolution_a"),
                 nyquist_a=round(d["meta"]["nyquist_a"], 2), lines=len(ix.get("lines") or []),
                 name=inp.get("name"))
    return entry, ix


def _write_json(path: str, doc) -> None:
    """A result's JSON written whole (temporary file, then renamed): the job's page and a search seeded from the index
    read it, and a run that stops while writing left a file cut short under the result's name."""
    from .project import _atomic

    def write(tmp):
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(doc, fh)
    _atomic(path, write)


def index_results(job: Job, s, ixs: dict, summ: dict) -> list[dict]:
    """The indexes written (INDEX_FILES) and the summary's candidates / best_* / agree / warnings from them (summ
    changed in place). Returns every candidate row."""
    for src, ix in ixs.items():
        ix = hi._clean(dict(ix, job=job.name, tag=src, settings=vars(_index_settings(s))))
        _write_json(job.out(INDEX_FILES[src]), ix)
        ixs[src] = ix
    rows = [r for src in ("segments", "map") if src in ixs for r in _rows(ixs[src], src)]
    summ["candidates"] = rows[:12]
    for src in ixs:
        top = _rows(ixs[src], src, 1)
        if top:
            summ[f"best_{src}"] = top[0]
    if "best_segments" in summ and "best_map" in summ:
        a, b = summ["best_segments"], summ["best_map"]
        summ["agree"] = _same(a, b)
        if not summ["agree"]:
            both = [r for r in _rows(ixs["map"], "map") if any(_same(r, q) for q in _rows(ixs["segments"], "segments"))]
            summ["warnings"].append("the best candidates of the segments and of the map differ" + (
                f"; both list {both[0]['rise_a']:.3f} A / {abs(both[0]['twist_deg']):.2f} deg {both[0]['sym']}"
                if both else ": neither list holds the other's best"))
    if not rows:
        summ["warnings"].append("no candidate: no layer lines indexed (more segments, a finer grid, another rise "
                                "range)")
    return rows


@logged
def run_helical_index(project: Project, job, log=print) -> dict:
    from .helsearch import map_resolution
    from .voltools import job_maps
    job = project.job(job)
    s = settings_of(job, HelicalIndexSettings)
    t0 = time.perf_counter()
    dev = _device()
    summ = dict(sources=[], warnings=[], candidates=[])
    ixs = {}
    if job.params.get("segments") not in (None, "", 0):
        sj = project.job(job.params["segments"])
        summ["segments"], ixs["segments"], _ = index_segments(project, job, sj, s, dev, log)
        summ["sources"].append("segments")
        summ["warnings"] += [f"segments: {w}" for w in ixs["segments"].get("warnings") or []]
    if job.params.get("map") not in (None, "", 0):
        mj = project.job(job.params["map"])
        inp = job_maps(project, mj.id, int(s.cls or 0), halves=False)
        summ["map"], ixs["map"] = index_map(project, job, inp, mj.name, map_resolution(project, mj), s, dev, log)
        summ["sources"].append("map")
        summ["warnings"] += [f"map: {w}" for w in ixs["map"].get("warnings") or []]
    rows = index_results(job, s, ixs, summ)
    summ["warnings"].append("nothing is chosen yet: choose a symmetry on this page for a helical refinement (the job "
                            "proposes, the choice is yours; a power spectrum does not show the hand)") if rows else None
    summ.update(seconds=round(time.perf_counter() - t0, 1), rise_range_a=[s.rise_min_a, s.rise_max_a])
    project.set_status(job, "finished", summ)
    for r in rows[:4]:
        log(f"[helindex] {r['source']} #{r['rank']}: {r['rise_a']:.4f} A / {r['twist_deg']:.3f} deg {r['sym']} "
            f"(explains {100 * (r['explained'] or 0):.0f} % of the lines)")
    for w in summ["warnings"]:
        log(f"[helindex] warning: {w}")
    return summ


def spec():
    """The HelicalIndex entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("HelicalIndex", "candidate helical symmetries (rise, twist, Cn) from the layer lines of filament "
                   "segments' power spectra and / or a map's side views; the user chooses one for helical refinement",
                   HelicalIndexSettings,
                   (Input("segments", SEGMENT_TYPES, optional=True, kind="job",
                          doc="filament segments: a 2D classification (or a Select of its classes) or an extraction"),
                    Input("map", (), optional=True, kind="map", doc="a map of the filament (any map job)")),
                   helical_index_job, run_helical_index, key=key, holds=("helix",),
                   figures=("helical_spectra.png", "helical_spectra_map.png"))

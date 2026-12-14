# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HelicalSymmetry ("Helical symmetry"): candidate helical symmetries (rise, twist, point group about the axis) from
whatever the user has - filament segments, a map, or both - and the symmetry the user chooses from them, which a
helical refinement takes through its `helix` input.

One job, the work of three earlier job types (HelicalIndex, HelicalScan, HelicalSearch; registered still, so their
jobs load, rerun and feed `helix` as before):

  segments  a filament 2D classification (or a Select of its classes, or an extraction of the segments):
            1. the layer lines of the sum of the segments' power spectra, indexed for lattices
               (helindexjob.index_segments: HelicalIndex's segments route);
            2. `scan` (auto: when the segments are a 2D classification or a Select of one, the scan needs class
               averages): the rise / |twist| / Cn window scored by how well each candidate predicts held-out views of
               the class averages (helscanjob.scan_route: HelicalScan's run).
  map       a map job (or `map_path`):
            3. `map_layer_lines`: the layer lines of the map's side views about its principal axis, indexed
               (helindexjob.index_map: HelicalIndex's map route);
            4. `map_search`: the cylindrical-autocorrelation search with its second stage (helsearch.search_route:
               HelicalSearch's run), seeded by the layer-line candidates of 1 (helsearch.index_file_seeds on this
               job's segments index file - what a HelicalSearch read from a HelicalIndex input) and by those of the
               `index` input (an earlier HelicalSymmetry / HelicalIndex: its chosen symmetry first). The map's own
               layer lines (3) are shown, not used as seeds: a search of a map alone computes what a HelicalSearch of
               that map computes (helsearch.seed_tags). then_refine queues the helical refinement
               (helsearch.queue_then).

Every route calls the code the earlier type called, with the same settings, so the numbers are theirs; this module
maps the one settings window onto each (rise, twist, point group, radius) and puts the results side by side. Files
keep the earlier names (one exception: with a map search, the layer lines' map with its axis on z is
layer_lines_map.mrc - the search's aligned.mrc is the input put on its helical axis).

The job proposes; the user chooses on its page (helindexjob.choose: summary `chosen`). It holds "helix" once chosen,
or - with a map search - its best family until then (HelicalSearch's rule), and "map" when the search wrote map.mrc.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

from . import helindexjob as hj
from . import helscanjob as hsj
from . import helsearch as hse
from . import helspectra as hs
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged

SEGMENT_TYPES = hj.SEGMENT_TYPES                 # (Class2D, Select, Extract, Polish, CtfRefine)
SCAN_TYPES = hsj.SEGMENT_TYPES                   # the scan needs class averages: Class2D, Select
INDEX_TYPES = ("HelicalSymmetry", "HelicalIndex")
SCAN_MODES = ("auto", "on", "off")
CN_DEFAULT = dict(layer_lines=6, scan=6, map_search=12)    # cn_max 0: each method's own default (the earlier types')
SCAN_SPECTRA = "helical_spectra_scan.npz"         # the scan's spectra when the layer lines' grid (res_a) is another
LAYER_LINES_MAP = "layer_lines_map.mrc"           # the layer lines' map with its axis on z, beside a map search


@dataclass
class HelicalSymmetrySettings:
    rise_min_a: float = 1.0         # rise range (A per subunit), for every method
    rise_max_a: float = 30.0        # ...
    twist_min_deg: float = -180.0   # twist range (deg per subunit; > 0 right-handed, RELION's sign). Layer lines and
    twist_max_deg: float = 180.0    # the scan do not see the hand: the scan takes |twist| over this window
    point_group: str = "search"     # about the axis: "search" (Cn up to cn_max; the map search also Dn), or a known one
                                    # (C1, Cn, Dn; layer lines and the scan read Dn as Cn)
    cn_max: int = 0                 # search: the largest Cn tried; 0: each method's own default (layer lines and scan 6,
                                    # map search 12)
    radius_a: float = 0.0           # the filament's outer radius (A); 0: segments - half the picking's filament width,
                                    # else the class averages' edge; map - its radial density profile
    res_a: float = 0.0              # layer lines: Nyquist of the spectra's grid (A); 0: the classification's own (its
                                    # stored spectra) or the stack's; map: 0 = its own Nyquist
    consensus: bool = True          # layer lines of segments: rank by the consensus of all segments and the largest
                                    # classes (off: all segments alone)
    coarse_res_a: float = 0.0       # layer lines: the coarse operators listed are coarser than this (A); 0: the map's
                                    # resolution, the segments' spectra's Nyquist
    scan: str = "auto"              # the scan of the 2D class averages over the window: auto (when the segments are a
                                    # 2D classification or a Select of its classes), on (refused for other segments),
                                    # off
    scan_res_a: float = 0.0         # scan: the class averages Fourier-cropped to Nyquist here (A); 0: their own Nyquist
    max_classes: int = 16           # scan: the largest this many classes are scored (each holding >= 1 % of the segments)
    n_keep: int = 20                # scan: candidates listed (the best local maxima over all point groups)
    max_scored: int = 20000         # scan: per point group above this many grid points, only those whose lattices best
                                    # explain the observed layer lines are scored
    whiten: bool = True             # scan: compare the class averages half-whitened (off: as they are)
    map_path: str = ""              # an .mrc file instead of the map input (absolute, or relative to the project)
    cls: int = 0                    # the map input has classes: the class (1-based); 0: the class with most particles
    axis: str = "auto"              # the map's helical axis: auto (found and put on z), z (the map's z axis)
    lowpass_a: float = 0.0          # low-pass the map first (A); 0: as it is
    map_layer_lines: bool = True    # index the layer lines of the map's side views about its axis
    azimuths: int = 72              # map layer lines: side views at this many azimuths (over 360 deg)
    azimuth_groups: int = 4         # map layer lines: groups of neighbouring azimuths shown apart
    map_search: bool = True         # search the map: cylindrical autocorrelation, families, symmetrised maps
    inner_radius_a: float = 0.0     # map search: density closer to the axis than this is not used (A)
    z_fraction: float = 0.9         # map search: central part of the box along the axis used
    z_percentage: float = 0.3       # map search: central part the symmetrised map is built from
    n_candidates: int = 10          # map search: rows of the candidate table
    maps: int = 3                   # map search: symmetrised maps written (the best this many families)
    halves: bool = True             # map search: also symmetrise the input's half maps with the best candidate
    model_score: bool = True        # map search: second stage, model scores of every candidate against random screws
    model_null: int = 24            # map search: random screws of the null, per point group
    layer_line_candidates: int = 6  # map search: the map's own layer-line index's best this many join the scored ones
    index_candidates: int = 6       # map search: the layer-line candidates (of these segments and of the index input;
                                    # not the map's own, which are shown) that join the search (each in both hands);
                                    # 0: none
    coarse_rise_a: float = 0.0      # map search: a coarse operator k x (rise, twist) found at a lower resolution (A, deg;
    coarse_twist_deg: float = 0.0   # 0: none): its k fine candidates are scored on this map
    coarse_k: int = 0               # ... k; 0: every k with rise / k >= rise_min_a
    then_refine: str = "off"        # after a map search, queue the helical refinement of the map's particles: fine,
                                    # coarse_first, lattice, auto or off (helsearch.HelicalSearchSettings.then_refine)


# --------------------------------------------------------------------------------------------- the settings of each route
def _cn(s: HelicalSymmetrySettings, route: str) -> int:
    return int(s.cn_max) if int(s.cn_max or 0) > 0 else CN_DEFAULT[route]


def _cn_group(pg: str) -> str:
    """Layer lines and the scan: "search", or the Cn of a known group (a Dn's projections show the Cn lattice)."""
    pg = str(pg or "search").strip()
    if pg.lower() in ("search", "auto", ""):
        return "search"
    from .helical import parse_point_group
    return f"C{parse_point_group(pg)[0]}"


def scan_twist(lo: float, hi: float) -> tuple[float, float]:
    """The signed twist window as the scan's |twist| range (a twist and its negative are one candidate there)."""
    lo, hi = float(lo), float(hi)
    if lo <= 0.0 <= hi:
        return 0.0, max(-lo, hi)
    return (lo, hi) if lo > 0 else (-hi, -lo)


def index_settings(s: HelicalSymmetrySettings) -> hj.HelicalIndexSettings:
    return hj.HelicalIndexSettings(cls=int(s.cls or 0), res_a=float(s.res_a or 0), rise_min_a=float(s.rise_min_a),
                                   rise_max_a=float(s.rise_max_a), cn_max=_cn(s, "layer_lines"),
                                   point_group=_cn_group(s.point_group), radius_a=float(s.radius_a or 0),
                                   consensus=bool(s.consensus), coarse_res_a=float(s.coarse_res_a or 0),
                                   axis=str(s.axis), azimuths=int(s.azimuths), azimuth_groups=int(s.azimuth_groups),
                                   lowpass_a=float(s.lowpass_a or 0))


def scan_settings(s: HelicalSymmetrySettings) -> hsj.HelicalScanSettings:
    lo, hi = scan_twist(s.twist_min_deg, s.twist_max_deg)
    return hsj.HelicalScanSettings(rise_min_a=float(s.rise_min_a), rise_max_a=float(s.rise_max_a), twist_min_deg=lo,
                                   twist_max_deg=hi, point_group=_cn_group(s.point_group), cn_max=_cn(s, "scan"),
                                   res_a=float(s.scan_res_a or 0), radius_a=float(s.radius_a or 0),
                                   max_classes=int(s.max_classes), n_keep=int(s.n_keep),
                                   max_scored=int(s.max_scored), whiten=bool(s.whiten))


def search_settings(s: HelicalSymmetrySettings) -> hse.HelicalSearchSettings:
    return hse.HelicalSearchSettings(
        map_path=str(s.map_path or ""), cls=int(s.cls or 0), rise_min_a=float(s.rise_min_a),
        rise_max_a=float(s.rise_max_a), twist_min_deg=float(s.twist_min_deg), twist_max_deg=float(s.twist_max_deg),
        point_group=str(s.point_group or "search"), cn_max=_cn(s, "map_search"), axis=str(s.axis),
        inner_radius_a=float(s.inner_radius_a or 0), outer_radius_a=float(s.radius_a or 0),
        z_fraction=float(s.z_fraction), z_percentage=float(s.z_percentage), lowpass_a=float(s.lowpass_a or 0),
        n_candidates=int(s.n_candidates), maps=int(s.maps), halves=bool(s.halves), model_score=bool(s.model_score),
        model_null=int(s.model_null), layer_line_candidates=int(s.layer_line_candidates),
        index_candidates=int(s.index_candidates), coarse_rise_a=float(s.coarse_rise_a or 0),
        coarse_twist_deg=float(s.coarse_twist_deg or 0), coarse_k=int(s.coarse_k or 0),
        then_refine=str(s.then_refine))


def _scan_wanted(s: HelicalSymmetrySettings, sj: Job | None) -> bool:
    mode = str(s.scan).lower()
    return sj is not None and mode != "off" and (mode == "on" or sj.type in SCAN_TYPES)


def _copy(v):
    import numpy as np
    import torch
    return v.clone() if torch.is_tensor(v) else np.array(v, copy=True)


def _given(v) -> bool:
    return v not in (None, "", 0, "0", "none")


# --------------------------------------------------------------------------------------------- making the job
def helical_symmetry_job(project: Project, segments, map_in, index, s: HelicalSymmetrySettings, label: str = "") -> Job:
    """A HelicalSymmetry job on filament segments, a map (or map_path), or both; index: an earlier HelicalSymmetry /
    HelicalIndex job whose chosen symmetry and layer-line candidates join a map search."""
    from .jobinputs import need
    s_scan = str(s.scan).lower()
    if s_scan not in SCAN_MODES:
        raise ValueError(f"scan: one of {', '.join(SCAN_MODES)}")
    if not _given(segments) and not _given(map_in) and not s.map_path:
        raise ValueError("Helical symmetry: give the filament segments (a 2D classification or extraction of them), a "
                         "map, or both")
    if _given(map_in) and s.map_path:
        raise ValueError("Helical symmetry: a map input or a map file (map_path), not both")
    if not 0 < s.rise_min_a < s.rise_max_a:
        raise ValueError("rise range: 0 < rise_min_a < rise_max_a")
    if not -180.0 <= s.twist_min_deg < s.twist_max_deg <= 180.0:
        raise ValueError("twist range: -180 <= twist_min_deg < twist_max_deg <= 180")
    pg = str(s.point_group or "search").strip()
    if pg.lower() not in ("search", "auto", ""):
        from .helical import parse_point_group
        parse_point_group(pg)
    if int(s.cn_max or 0) < 0:
        raise ValueError("cn_max: 0 (each method's default) or the largest Cn")
    if str(s.axis).lower() not in ("auto", "z"):
        raise ValueError("axis: auto or z")
    if not 8 <= int(s.azimuths) <= 720:
        raise ValueError("azimuths: 8 to 720 side views")
    if not 1 <= int(s.azimuth_groups) <= 12:
        raise ValueError("azimuth_groups: 1 to 12")
    if not 1 <= int(s.max_classes) <= 64:
        raise ValueError("max_classes: 1 to 64")
    if str(s.then_refine).lower() not in hse.THEN_REFINE:
        raise ValueError(f"then_refine: one of {', '.join(hse.THEN_REFINE)}")
    if (float(s.coarse_twist_deg or 0) or int(s.coarse_k or 0)) and not float(s.coarse_rise_a or 0) > 0:
        raise ValueError("coarse operator: give coarse_rise_a (and coarse_twist_deg)")
    from . import helindex as hi                    # (a wrong group fails here, not after the spectra)
    hi.point_groups(hi.IndexSettings(point_group=_cn_group(pg), cn_max=_cn(s, "layer_lines")))
    params, ins = dict(params_of(s)), []
    if _given(segments):
        sj = project.job(segments)
        if sj.type not in SEGMENT_TYPES:
            raise ValueError(f"Helical symmetry: segments must be a {'/'.join(SEGMENT_TYPES)} job, not {sj.name}")
        if sj.status == "finished" and not hs.is_filament(project, sj) and not hj._filaments(project, sj):
            raise ValueError(f"Helical symmetry: {sj.name} holds no filament segments (no psi priors from a filament "
                             "picking)")
        if s_scan == "on" and sj.type not in SCAN_TYPES:
            raise ValueError(f"Helical symmetry: the scan scores 2D class averages - give a 2D classification (or a "
                             f"Select of its classes) as the segments, not {sj.name}, or set scan off")
        ins.append(sj)
        params["segments"] = sj.id
    if _given(map_in):
        mj = need(project, map_in, ("map",), "Helical symmetry")
        ins.append(mj)
        params["map"] = mj.id
    if _given(index):
        ij = project.job(index)
        if ij.type not in INDEX_TYPES:
            raise ValueError(f"Helical symmetry: the index input takes a Helical symmetry (or HelicalIndex) job, not "
                             f"{ij.name}")
        if ij.id == params.get("segments"):
            raise ValueError("Helical symmetry: index and segments name the same job")
        ins.append(ij)
        params["index"] = ij.id
    has_map = "map" in params or bool(s.map_path)
    if str(s.then_refine).lower() != "off" and not ("map" in params and s.map_search):
        raise ValueError("then_refine: a follow-up refinement needs a map input searched (map_search on); from "
                         "segments alone, refine from a lattice start on the job's page")
    if str(s.then_refine).lower() == "lattice" and "segments" not in params and "index" not in params:
        raise ValueError("then_refine lattice starts from filament segments: give the segments (or an index input), "
                         "or set then_refine auto or fine")
    if has_map and not (s.map_search or s.map_layer_lines) and "segments" not in params:
        raise ValueError("Helical symmetry: the map is neither searched nor indexed (map_search and map_layer_lines "
                         "off): turn one on")
    tag = (f"_on{params['segments']:03d}" if "segments" in params else "") + \
        (f"_map{params['map']:03d}" if "map" in params else "")
    return project.new_job("HelicalSymmetry", params, ins, label or ("helsym" + tag))


# --------------------------------------------------------------------------------------------- the run
def _merge_rows(summ: dict) -> list[dict]:
    """Every route's candidate rows, each with `route` (layer_lines / scan / map_search) - the page's table and the
    job list's key numbers; the merging of the same symmetry across routes is the page's (web/helsym.js)."""
    out = []
    for r in (summ.get("layer_lines") or {}).get("candidates") or []:
        out.append(dict(r, route="layer_lines"))
    for r in (summ.get("scan") or {}).get("candidates") or []:
        out.append(dict(r, route="scan", source="scan"))
    for r in (summ.get("map_search") or {}).get("candidates") or []:
        if r.get("role") == "generator":
            out.append(dict(r, route="map_search", source="map search"))
    return out


def held_text(h: dict) -> str:
    return f"{h['rise_a']:.3f} Å · {h['twist_deg']:.2f}° · {h.get('sym', 'C1')}"


def key(s: dict) -> str:
    c = s.get("chosen")
    if isinstance(c, dict) and c.get("rise_a"):
        return "chosen " + held_text(c)
    if s.get("rise_a"):
        return f"{s['rise_a']:.3f} Å · {s['twist_deg']:.3f}° · {s.get('helical_sym', 'C1')}" + warn_mark(s)
    for part, tw in (("scan", "twist_in_range"), ("layer_lines", "twist_deg")):
        b = ((s.get(part) or {}).get("candidates") or [None])[0]
        if b:
            return (f"best {b['rise_a']:.3f} Å · ±{abs(b.get(tw, b['twist_deg'])):.2f}° · {b['sym']} · not chosen")
    return ""


@logged
def run_helical_symmetry(project: Project, job, log=print) -> dict:
    from .helsearch import map_resolution
    job = project.job(job)
    s = settings_of(job, HelicalSymmetrySettings)
    t0 = time.perf_counter()
    dev = hs._device("auto")
    p = job.params
    sj = project.job(p["segments"]) if _given(p.get("segments")) else None
    mj = project.job(p["map"]) if _given(p.get("map")) else None
    has_map = mj is not None or bool(s.map_path)
    summ = dict(routes=[], warnings=[], candidates=[])
    ix_s = index_settings(s)
    # 1. the segments' layer lines (HelicalIndex's segments route)
    ll = dict(sources=[], warnings=[], candidates=[])
    ixs, seg_spectra = {}, None
    if sj is not None:
        try:
            ll["segments"], ixs["segments"], d = hj.index_segments(project, job, sj, ix_s, dev, log)
        except (ValueError, KeyError, OSError, RuntimeError) as e:
            if not (has_map and s.map_search):   # segments alone: their index is the job
                raise
            # a map search follows: the segments' candidates are a hint to it (as a HelicalSearch's index input was)
            summ["warnings"].append(f"layer lines: the segments were not indexed ({e}); the map search went on "
                                    "without their candidates")
            log(f"[helsym] warning: the segments were not indexed: {e}")
        else:
            ll["sources"].append("segments")
            ll["warnings"] += [f"segments: {w}" for w in ixs["segments"].get("warnings") or []]
            if not float(s.res_a or 0):          # the classification's own grid: the scan reads the same spectra
                seg_spectra = (d, {k: ll["segments"].get(k) for k in ("job", "spectra_of", "classes", "reused",
                                                                       "particles") if k in ll["segments"]})
    # 3. the map's layer lines (HelicalIndex's map route)
    inp = None
    if has_map:
        inp = hse.read_map_input(project, job, search_settings(s))
    if has_map and s.map_layer_lines:
        mi = dict(inp, map=_copy(inp["map"]))    # (the search reads the same map after it)
        res_job = map_resolution(project, mj) if mj is not None else 0.0
        name = mj.name if mj is not None else inp["name"]
        ll["map"], ixs["map"] = hj.index_map(project, job, mi, name, res_job, ix_s, dev, log,
                                             aligned=LAYER_LINES_MAP if s.map_search else "aligned.mrc")
        ll["sources"].append("map")
        ll["warnings"] += [f"map: {w}" for w in ixs["map"].get("warnings") or []]
    if ixs:
        hj.index_results(job, ix_s, ixs, ll)
        ll["rise_range_a"] = [s.rise_min_a, s.rise_max_a]
        summ["layer_lines"] = ll
        summ["routes"].append("layer_lines")
        summ["warnings"] += [f"layer lines: {w}" for w in ll["warnings"]]
    # 2. the scan of the class averages (HelicalScan's run)
    if _scan_wanted(s, sj):
        try:
            sc, cands = hsj.scan_route(project, job, sj, scan_settings(s), dev, log, spectra=seg_spectra,
                                       spectra_file=SCAN_SPECTRA)
            summ["scan"] = sc
            summ["routes"].append("scan")
            summ["warnings"] += [f"scan: {w}" for w in sc["warnings"]]
            hsj.log_scan(cands, [], log)
        except (ValueError, RuntimeError) as e:
            if str(s.scan).lower() == "on":
                raise
            summ["warnings"].append(f"scan: not run ({e})")
            log(f"[helsym] the scan was not run: {e}")
    # 4. the map search (HelicalSearch's run), seeded by the layer lines
    r = None
    if has_map and s.map_search:
        ss = search_settings(s)
        seeds, info, warns = [], None, []
        if int(s.index_candidates or 0) > 0:      # each source a hint on its own: one failing keeps the other's seeds
            if _given(p.get("index")):          # an earlier job's choice and index (HelicalSearch's index input)
                try:
                    seeds, info = hse.index_seeds(project, p["index"], ss, log)
                except (ValueError, KeyError, OSError, RuntimeError) as e:
                    warns.append(f"the index input's candidates were not used: {e}")
            if "segments" in ixs:                # this job's own segments' layer lines (not its map's: seed_tags)
                try:
                    jj = project.job(job.id)
                    own, own_info = hse.index_file_seeds(jj, ss, log, tags=hse.seed_tags(jj))
                    seeds = seeds + own
                    info = info or own_info
                except (ValueError, KeyError, OSError, RuntimeError) as e:
                    warns.append(f"the segments' layer-line candidates were not used: {e}")
            for w in warns:
                log(f"[helsym] warning: {w}")
        ms, r = hse.search_route(project, job, ss, inp, seeds, info, "; ".join(warns) or None, log)
        summ["map_search"] = ms
        summ["routes"].append("map_search")
        summ["warnings"] += [f"map search: {w}" for w in ms["warnings"]]
        summ.update(rise_a=ms["rise_a"], twist_deg=ms["twist_deg"], helical_sym=ms["helical_sym"])
    summ["candidates"] = _merge_rows(summ)[:40]
    if summ["candidates"] and not summ.get("rise_a"):
        summ["warnings"].append(hj.NOTHING_CHOSEN + ": choose a symmetry on this page for a helical refinement (the job "
                                "proposes, the choice is yours; layer lines and class averages do not show the hand)")
    if not summ["candidates"]:
        summ["warnings"].append("no candidate: nothing indexed, scanned or found (more segments, a finer grid, another "
                                "window)")
    summ.update(seconds=round(time.perf_counter() - t0, 1), rise_range_a=[s.rise_min_a, s.rise_max_a],
                twist_range_deg=[s.twist_min_deg, s.twist_max_deg])
    project.set_status(job, "finished", summ)
    if r is not None and str(s.then_refine).lower() != "off" and mj is not None:
        then = None                              # (after finished: the follow-up takes what this job holds)
        try:
            then = hse.queue_then(project, project.job(job.id), s, r["best"], r, log)
        except Exception as e:                   # noqa: BLE001 - the result stands; the page offers it
            summ["warnings"].append(f"map search: the follow-up refinement was not queued: {e}")
            log(f"[helsym] warning: the follow-up refinement was not queued: {e}")
        if then:
            summ["then"] = then
            summ["map_search"]["then"] = then
        jj = project.job(job.id)
        project.write_summary(jj, dict(project.summary_of(jj), warnings=summ["warnings"],
                                       map_search=summ["map_search"], **({"then": then} if then else {})))
    if r is not None:
        hse.log_search(job, r, log)
    for w in summ["warnings"]:
        log(f"[helsym] warning: {w}")
    return summ


def spec():
    """The HelicalSymmetry entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("HelicalSymmetry", "candidate helical symmetries (rise, twist, point group) from filament segments "
                   "(layer lines of their power spectra, a scan of their 2D class averages) and / or a map (its layer "
                   "lines, a symmetry search); the user chooses one for helical refinement", HelicalSymmetrySettings,
                   (Input("segments", SEGMENT_TYPES, optional=True, kind="job",
                          doc="filament segments: a 2D classification (or a Select of its classes) or an extraction"),
                    Input("map", (), optional=True, kind="map", doc="a map of the filament (any map job), or map_path"),
                    Input("index", INDEX_TYPES, optional=True, kind="job",
                          doc="an earlier Helical symmetry job: its chosen symmetry and layer-line candidates join the "
                              "map search")),
                   helical_symmetry_job, run_helical_symmetry, key=key, holds=("map", "helix"),
                   figures=("landscape.png", "helscan_landscape.png", "helical_spectra.png", "helical_spectra_map.png",
                            "layer_lines.png", "lags.png", "map_views.png"))

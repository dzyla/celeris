# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ImportPicks ("Import particle locations"): particle coordinates from another program mapped onto this project's own
micrographs (a MotionCtf job, or the one an ImportMicrographs job made) and written as a picks table that Extract,
ReviewPicks, ExportPicks, DeepPick's positives and the micrograph panel read as any picking job's. Particle images are
never read. A LIGHT_JOB on the CPU: the inverse of ExportPicks (exportpicks.py).

Files read (setting files: a file, several, a folder or a pattern; format auto from each file):
    cryoSPARC   .cs / .csg of particles: location/micrograph_path, center_x_frac / center_y_frac x micrograph_shape
                (ny, nx), micrograph_psize_A (absent before v4.5: the shapes give the scale), pick_stats/ncc_score;
                alignments3D (else 2D) shift x psize_A for re-centring
    RELION      particles .star (rlnMicrographName + rlnCoordinateX / Y, rlnOriginX / YAngst or rlnOriginX / Y,
                rlnAutopickFigureOfMerit), a coordinate .star per micrograph (named by its file), autopick.star /
                coordinate_files.star (rlnMicrographName -> rlnMicrographCoordinates)
    crYOLO      .cbox (STAR: CoordinateX / Y / Width / Height / Confidence, the box's lower-left corner) and .star
                (RELION's columns); .box as EMAN
    EMAN        .box: x y w h per line, the box's lower-left corner (centre = corner + size / 2)
    Topaz       .txt / .csv with image_name, x_coord, y_coord, score
    text        x y [score] (one file per micrograph, named by the file) or a micrograph-name column with a header

Coordinates (as ExportPicks writes them): pixels of the micrograph as stored, x = column, y = row in file row order,
0-based, the box centre. cryoSPARC's fractions x shape are the same pixels. Mapping, per micrograph: re-centre in the
source's pixels (recenter: centre = coordinate - shift, RELION's origin and cryoSPARC's shift alike: cli.CS_SHIFT_SIGN),
transpose, scale (scale; else the shapes' ratio nx_ours / nx_source when the source gives its shape, else the pixel
sizes' ratio, else 1 - refused when the picks then reach beyond the micrographs; the extent never sets a scale),
flips (flip_y: y -> ny - 1 - y; flip_x), offsets (A). The
round trip ExportPicks -> ImportPicks gives the same coordinates (tests/test_import_picks.py).

Names (match_names): both sides' names without folders and extensions; then without cryoSPARC's numeric uid prefix
and the suffixes motion correction, extraction and pickers add (_patch_aligned_doseweighted, _particles, _fractions,
_DW, _autopick ...); then the EPU name (FoilHole_<hole>_Data_<a>_<b>_<date>_<time>); then the longest name one side
holds whole inside the other. A name that matches two of our micrographs refuses the job (name_regex picks the part
of the name to match); counts, the match table (data/jNNN_matches.csv) and the first names left unmatched on both
sides are in the summary.

Orientation check (check_orientation, not a guess): on the micrographs with the most picks, a low-pass contrast map
(the mean over a disk of radius 0.33 diameters less that over an annulus from 0.6 to 0.9 diameters) at the picks against every position of the micrograph, as a
z-score, for the mapping as set and for the other mirror images (flip x / y / both; the transposes on square
micrographs). The mapping set is used; when another one scores clearly higher, check refuse fails the job naming the
setting that fits (check warn: a warning). The mean contrast around the picks also gives a systematic offset
(reported, offset_x_a / offset_y_a correct it).
"""
from __future__ import annotations

import glob
import json
import math
import os
import re
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .jobspec import params_of, settings_of
from .project import Job, Project, logged
from . import pathmap

FORMATS = ("auto", "cryosparc", "relion", "cryolo", "eman", "topaz", "text")
OUTSIDE = ("drop", "keep")
CHECKS = ("refuse", "warn", "off")
COORD_EXT = (".cs", ".csg", ".star", ".cbox", ".box", ".txt", ".csv", ".tsv", ".coords", ".dat")
Z_OK = 4.0                 # check: a mapping whose picks stand out from the micrograph by this z is confirmed
Z_MARGIN = 3.0             # ... and another one beats it only by this much (and by a quarter of its own z)


@dataclass
class ImportPicksSettings:
    files: str = ""                     # the coordinate files: one file (cryoSPARC particles .cs / .csg, RELION particles
                                        # .star, autopick.star or a coordinate .star, crYOLO .cbox / .star, EMAN .box,
                                        # Topaz .txt, x y text), several separated by commas, a folder (every coordinate
                                        # file in it) or a pattern such as /data/picks/*.box; particle images are not read
    format: str = "auto"                # auto (from each file's extension and columns), cryosparc, relion, cryolo, eman,
                                        # topaz or text
    project_dir: str = ""               # the RELION project folder the paths in an autopick.star start from (empty: found
                                        # above the file)
    diameter_a: float = 0.0             # particle diameter (A): Extract's box, the duplicate distance and the check; 0: the
                                        # project sample's, else 2 / 3 of the source's particle box (cryoSPARC / RELION
                                        # particles with images), else the box width of an EMAN / crYOLO box file
    source_apix: float = 0.0            # pixel size (A) of the micrographs the coordinates refer to; 0: from the file
                                        # (cryoSPARC micrograph_psize_A, RELION rlnMicrographPixelSize) when it has one
    scale: float = 0.0                  # factor from the source's micrograph pixels to ours (0.5: a 2x super-resolution
                                        # source); 0: the micrograph shapes' ratio when the file gives them, else the pixel
                                        # sizes', else 1 (refused when the picks then reach beyond our micrographs)
    flip_y: bool = False                # mirror the coordinates top to bottom (y -> ny - 1 - y): the source's micrographs
                                        # have the other row order (TIFF movies: RELION's vs ours with flip_y no)
    flip_x: bool = False                # mirror the coordinates left to right (x -> nx - 1 - x)
    transpose: bool = False             # swap x and y (before scaling and mirroring)
    offset_x_a: float = 0.0             # added to every x after the mapping (A)
    offset_y_a: float = 0.0             # added to every y after the mapping (A)
    recenter: bool = False              # move each pick by its alignment shift to the aligned centre (RELION rlnOriginX /
                                        # YAngst, cryoSPARC alignments3D or alignments2D shift)
    outside: str = "drop"               # picks whose centre lies outside the micrograph: drop or keep
    min_distance_a: float = 0.0         # picks of one micrograph closer than this (A) are one particle, the higher score
                                        # kept; 0: half the particle diameter. Extract and the 3D jobs use the same
                                        # distance for these particles (jobs.duplicate_distance)
    name_regex: str = ""                # a regular expression finding the micrograph's name in both programs' file names
                                        # (its first group, else the whole match); empty: automatic matching
    check: str = "refuse"               # orientation check on the micrographs: refuse (fail, naming the setting, when
                                        # another orientation fits clearly better), warn (write the picks, with a warning)
                                        # or off
    check_micrographs: int = 0          # micrographs the check reads at most (those with the most picks first, until
                                        # 2,000 picks); 0: 500. Of them at most 30 read from their files (no preview of
                                        # the dashboard's): the others without one are skipped
    dark: bool = True                   # particles darker than the background (cryo-EM); no: brighter (negative stain).
                                        # The check's sign and Extract's "dark pick"
    preview: bool = False               # stop after the name matching and the check (the match table and figures on the
                                        # page) and wait for Write the picks


# ---------------------------------------------------------------------------------------------- names
_UID = re.compile(r"^\d{12,}_")      # cryoSPARC's "<uid>_" before imported / motion-corrected names (not a date)
_EXT = re.compile(r"\.(mrcs?|tiff?|eer|star|box|cbox|txt|csv|tsv|cs|csg|coords?|dat|bz2|gz|xz)$", re.I)
_SUFFIXES = ("_patch_aligned_doseweighted", "_rigid_aligned_doseweighted", "_aligned_doseweighted", "_patch_aligned",
             "_rigid_aligned", "_dose_weighted", "_doseweighted", "_aligned", "_noDW", "_DW", "_particles", "_fractions",
             "_EER", "_ctf", "_autopick", "_manualpick", "_picks", "_pick", "_coords", "_coordinates", "_topaz",
             "_cryolo")
_SUF = re.compile("(" + "|".join(re.escape(s) for s in sorted(_SUFFIXES, key=len, reverse=True)) + ")$", re.I)
_EPU = re.compile(r"FoilHole_\d+_Data_\d+_\d+_\d{8}_\d{6}")
LEVELS = ("exact", "normalised", "epu", "stem", "regex")


def base_name(p) -> str:
    """A file name without its folders (/ or \\) and its extensions."""
    b = re.split(r"[\\/]", str(p).strip())[-1]
    while True:
        c = _EXT.sub("", b)
        if c == b:
            return b
        b = c


def norm_name(p) -> str:
    """base_name without cryoSPARC's uid prefix and the suffixes programs add (repeatedly), lower case."""
    b = _UID.sub("", base_name(p))
    while True:
        c = _SUF.sub("", b)
        if c == b or not c:
            return b.lower()
        b = c


def epu_name(p) -> str | None:
    m = _EPU.search(base_name(p))
    return m.group(0) if m else None


def _regex_key(rx, p) -> str | None:
    """name_regex's key of a name: searched in the whole name as given (folders too, so they can tell names apart),
    its first group, else the whole match, lower case."""
    m = rx.search(str(p).replace("\\", "/"))
    if not m:
        return None
    return (m.group(1) if m.groups() and m.group(1) is not None else m.group(0)).lower()


def _our_names(mics: pd.DataFrame) -> list[list[str]]:
    """Each micrograph's names as stored, folders kept (name_regex may need them; the other levels take the file name):
    its movie stem, its file's path and the name the other program gave it (ImportMicrographs' source_name)."""
    out = []
    for stem, path, meta in zip(mics["stem"], mics["path"], mics["meta"]):
        try:
            src = (json.loads(meta) if isinstance(meta, str) and meta else {}).get("source_name")
        except ValueError:
            src = None
        out.append([n for n in dict.fromkeys((str(stem), str(path), str(src) if src else None)) if n])
    return out


def match_names(names: list[str], mics: pd.DataFrame, regex: str = "") -> dict:
    """{matched: {source name: row of mics}, level: {source name: how}, ambiguous: {source name: [rows]},
    unmatched: [source names]}: exact file name, then normalised (norm_name), then the EPU name, then the longest
    stem one name holds whole (>= 8 characters with a digit) - at each level a name whose key two of our micrographs
    share is ambiguous, not matched. regex: only that (its key on both sides)."""
    ours = _our_names(mics)
    matched, level, ambiguous = {}, {}, {}
    left = list(dict.fromkeys(str(n) for n in names))
    if regex:
        rx = re.compile(regex)
        keyfns = [("regex", lambda p: _regex_key(rx, p))]
    else:
        keyfns = [("exact", base_name), ("normalised", norm_name), ("epu", epu_name)]
    for lvl, fn in keyfns:
        index: dict = {}
        for i, ns in enumerate(ours):
            for n in ns:
                k = fn(n)
                if k:
                    index.setdefault(k, set()).add(i)
        nxt = []
        for n in left:
            k = fn(n)
            rows = index.get(k) if k else None
            if rows and len(rows) == 1:
                matched[n], level[n] = next(iter(rows)), lvl
                ambiguous.pop(n, None)
            else:
                if rows and len(rows) > 1:
                    ambiguous[n] = sorted(rows)
                nxt.append(n)
        left = nxt
    if not regex and left:
        left = _stem_match(left, ours, matched, level, ambiguous)
    return dict(matched=matched, level=level, ambiguous={n: ambiguous[n] for n in left if n in ambiguous},
                unmatched=[n for n in left if n not in ambiguous],
                collisions={} if regex else collisions(matched))


def collisions(matched: dict) -> dict:
    """{our row: [source names]} of the micrographs that several source names of different identity matched: names
    that differ after normalisation (norm_name), or names in different folders (set1/mic_0001.mrc, set2/mic_0001.mrc or
    set2/mic_0001_DW.mrc). Versions of one name in one folder (x.mrc, x_DW.mrc) are one micrograph and allowed."""
    by: dict = {}
    for n, r in matched.items():
        by.setdefault(r, []).append(n)
    out = {}
    for r, ns in by.items():
        if len(ns) < 2:
            continue
        if len({norm_name(n) for n in ns}) > 1:
            out[r] = sorted(ns)
            continue
        folders = {(p.rsplit("/", 1)[0] if "/" in p else "") for p in (str(n).replace("\\", "/") for n in ns)}
        if len(folders) > 1:                         # (one name in two folders, as given or as another version of it:
            out[r] = sorted(ns)                      # set1/mic_0001.mrc + set2/mic_0001_DW.mrc)
    return out


_SEP = r"[_\-.\s]"
_PART = re.compile(r"[^_\-.\s]+")


def _is_sep(ch: str) -> bool:
    return ch in "_-." or ch.isspace()


def _inside(a: str, b: str) -> bool:
    """a is b, or a occurs in b with a separator (or b's start / end) on each side: a run of whole parts of b, its own
    leading / trailing separators included (mic_0001 in grid2_mic_0001_x and mic_0001_ in x_mic_0001__y; not mic_0001
    in mic_00012)."""
    if a == b:
        return True
    if not a:
        return False
    i = b.find(a)
    while i >= 0:
        j = i + len(a)
        if (i == 0 or _is_sep(b[i - 1])) and (j == len(b) or _is_sep(b[j])):
            return True
        i = b.find(a, i + 1)
    return False


def _parts(k: str) -> list:
    return _PART.findall(k)


def _stem_match(left: list, ours: list, matched: dict, level: dict, ambiguous: dict) -> list:
    """The longest-stem level: a source name's normalised key inside one of ours, or one of ours inside it (_inside:
    whole separator-delimited parts); the shorter of the two must have 8 characters and a digit. The longest such
    overlap wins; two of our micrographs at that length are ambiguous.

    Exact with linear memory, no candidate pruning: each of our keys is listed under every one of its parts (a key
    holding the source's key holds all of its parts: the posting list of the source's rarest part has every such key)
    and once under its own rarest part (a key inside the source's key has all its parts there: the union over the
    source's parts has every such key); each candidate is then verified with _inside, and only those failing it drop."""
    keys = [{norm_name(n) for n in ns} for ns in ours]
    rows_of: dict = {}                               # our key -> its rows
    for i, ks in enumerate(keys):
        for k in ks:
            rows_of.setdefault(k, set()).add(i)
    by_part: dict = {}                               # part -> our keys holding it
    for k in rows_of:
        for p in set(_parts(k)):
            by_part.setdefault(p, []).append(k)
    by_rarest: dict = {}                             # our key's rarest part -> those keys
    for k in rows_of:
        ps = set(_parts(k))
        if ps:
            by_rarest.setdefault(min(ps, key=lambda p: (len(by_part[p]), p)), []).append(k)
    ok = lambda t: len(t) >= 8 and any(ch.isdigit() for ch in t)      # noqa: E731
    out = []
    for n in left:
        ks = norm_name(n)
        sp = set(_parts(ks))
        best, hits = 0, []                           # (overlap, our key) of every verified containment
        if ok(ks) and sp and all(p in by_part for p in sp):     # the source's key inside ours: overlap = its length
            for k in by_part[min(sp, key=lambda p: len(by_part[p]))]:
                if _inside(ks, k):
                    hits.append((len(ks), k))
        for p in sp:                                 # ours inside the source's key: overlap = our key's length
            for k in by_rarest.get(p, ()):
                if ok(k) and _inside(k, ks):
                    hits.append((len(k), k))
        if hits:
            best = max(h[0] for h in hits)
        rows = set()
        for ov, k in hits:
            if ov == best:
                rows.update(rows_of[k])
        if len(rows) == 1:
            matched[n], level[n] = next(iter(rows)), "stem"
        else:
            if len(rows) > 1:
                ambiguous[n] = sorted(rows)
            out.append(n)
    return out


# ---------------------------------------------------------------------------------------------- reading the files
def coordinate_files(spec: str) -> list[str]:
    """The files of the files setting: comma / newline separated entries, each a file, a folder (its coordinate files,
    not below) or a glob pattern."""
    from .moviejobs import _wsl
    out = []
    for part in [p.strip() for p in re.split(r"[,\n]", str(spec or "")) if p.strip()]:
        p = _wsl(part)
        if os.path.isdir(p):
            got = sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(COORD_EXT)
                         and os.path.isfile(os.path.join(p, f)))
        elif os.path.isfile(p):
            got = [p]
        else:
            got = sorted(f for f in glob.glob(p, recursive=True) if os.path.isfile(f))
        if not got:
            raise ValueError(f"files: nothing at {part}")
        out += [os.path.abspath(f) for f in got]
    if not out:
        raise ValueError("files is required: the coordinate file(s) - a cryoSPARC .cs / .csg, a RELION .star, crYOLO / EMAN "
                         ".box, a Topaz .txt, or a folder of them")
    return list(dict.fromkeys(out))


def _table(n: int, **cols) -> pd.DataFrame:
    base = dict(name=[""] * n, x=np.zeros(n), y=np.zeros(n), score=np.full(n, np.nan), src_apix=np.full(n, np.nan),
                src_nx=np.zeros(n, np.int64), src_ny=np.zeros(n, np.int64), shift_x=np.zeros(n), shift_y=np.zeros(n))
    base.update({k: v for k, v in cols.items() if v is not None})
    return pd.DataFrame(base)


def _sniff(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".cs", ".csg"):
        return "cryosparc"
    if ext == ".box":
        return "eman"
    if ext == ".cbox":
        return "cryolo"
    if ext == ".star":
        return "relion"
    return "text"


def read_cryosparc(path: str, info: dict) -> pd.DataFrame:
    """A cryoSPARC particle .cs / .csg: locations, scores, alignment shifts (no image is read)."""
    from .sources import cs_path, read_cs_groups
    try:
        cs, _ = read_cs_groups(path)
    except (SystemExit, FileNotFoundError, KeyError) as e:
        raise ValueError(f"{os.path.basename(path)}: {e}") from None
    f = cs.dtype.names
    if "location/center_x_frac" not in f:
        raise ValueError(f"{os.path.basename(path)} has no location/center_x_frac: particle locations are needed (an "
                         f"extraction, picking or classification job's particles)")
    n = len(cs)
    if "location/micrograph_path" in f:
        names = [cs_path(v) for v in cs["location/micrograph_path"]]
    elif "blob/path" in f:
        names = [cs_path(v) for v in cs["blob/path"]]
        info["notes"].append(f"{os.path.basename(path)}: no location/micrograph_path - micrographs named by the particle "
                             f"stacks' names")
    else:
        raise ValueError(f"{os.path.basename(path)} names no micrograph (location/micrograph_path)")
    shp = cs["location/micrograph_shape"].astype(np.int64) if "location/micrograph_shape" in f else np.zeros((n, 2), np.int64)
    if not (shp > 0).all():
        raise ValueError(f"{os.path.basename(path)}: no location/micrograph_shape, the fractions cannot be turned into "
                         f"pixels")
    ps = cs["location/micrograph_psize_A"].astype(np.float64) if "location/micrograph_psize_A" in f else np.full(n, np.nan)
    score = next((cs[k].astype(np.float64) for k in ("pick_stats/ncc_score", "pick_stats/score") if k in f), None)
    sx = sy = None
    for g in ("alignments3D", "alignments2D"):
        if f"{g}/shift" in f:
            sp = cs[f"{g}/psize_A"].astype(np.float64) if f"{g}/psize_A" in f else (
                cs["blob/psize_A"].astype(np.float64) if "blob/psize_A" in f else None)
            if sp is not None:
                sh = cs[f"{g}/shift"].astype(np.float64)
                sx, sy = sh[:, 0] * sp, sh[:, 1] * sp           # A; centre = location - shift (as RELION's origin)
                info["shift_from"] = g
                break
    if "blob/shape" in f and "blob/psize_A" in f:
        info["box_a"].append(float(np.median(cs["blob/shape"][:, 0] * cs["blob/psize_A"].astype(np.float64))))
    t = _table(n, name=names, x=cs["location/center_x_frac"].astype(np.float64) * shp[:, 1],
               y=cs["location/center_y_frac"].astype(np.float64) * shp[:, 0], score=score, src_apix=ps,
               src_nx=shp[:, 1], src_ny=shp[:, 0])
    t["shift_a_x"], t["shift_a_y"] = (sx if sx is not None else 0.0), (sy if sy is not None else 0.0)
    return t


def _num(df: pd.DataFrame, c: str) -> np.ndarray:
    return pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)


def read_relion(path: str, info: dict, project_dir: str = "") -> pd.DataFrame:
    """A RELION particles .star, coordinate .star (one micrograph, named by the file) or autopick.star (the coordinate
    files it lists)."""
    from .star import read_star
    blocks = read_star(path)
    lst = next((b for b in blocks.values() if "rlnMicrographCoordinates" in b), None)
    if lst is not None:                              # autopick.star / coordinate_files.star
        from .importmics import _root_of
        rel = str(lst["rlnMicrographCoordinates"].iloc[0])
        root = _root_of(os.path.dirname(os.path.abspath(path)), rel, project_dir)
        parts = []
        for mic, cp in zip(lst["rlnMicrographName"].astype(str), lst["rlnMicrographCoordinates"].astype(str)):
            full = pathmap.join(root, cp)
            if not os.path.isfile(full):
                info["notes"].append(f"{os.path.basename(path)}: {cp} is not there")
                continue
            t = read_relion(full, info)
            t["name"] = mic
            parts.append(t)
        if not parts:
            raise ValueError(f"{os.path.basename(path)}: none of its coordinate files is there (project_dir?)")
        return pd.concat(parts, ignore_index=True)
    tab = next((b for b in blocks.values() if {"rlnCoordinateX", "rlnCoordinateY"} <= set(b.columns)), None)
    if tab is None:
        if any({"CoordinateX", "CoordinateY"} <= set(b.columns) for b in blocks.values()):
            return read_cryolo(path, info)
        raise ValueError(f"{os.path.basename(path)} has no rlnCoordinateX / Y (particles, coordinates or autopick .star)")
    n = len(tab)
    names = tab["rlnMicrographName"].astype(str).str.strip().tolist() if "rlnMicrographName" in tab else [path] * n
    opt = blocks.get("optics")
    ps, img_ps = np.full(n, np.nan), np.full(n, np.nan)
    if opt is not None and "rlnOpticsGroup" in opt:
        g = tab["rlnOpticsGroup"].to_numpy() if "rlnOpticsGroup" in tab else np.full(n, opt["rlnOpticsGroup"].iloc[0])
        for c, arr in (("rlnMicrographPixelSize", ps), ("rlnImagePixelSize", img_ps)):
            if c in opt:
                m = dict(zip(opt["rlnOpticsGroup"].to_numpy(), pd.to_numeric(opt[c], errors="coerce")))
                arr[:] = [m.get(x, np.nan) for x in g]
    if "rlnMicrographPixelSize" in tab:
        ps = _num(tab, "rlnMicrographPixelSize")
    score = _num(tab, "rlnAutopickFigureOfMerit") if "rlnAutopickFigureOfMerit" in tab else None
    sx = sy = None
    if "rlnOriginXAngst" in tab:
        sx, sy = _num(tab, "rlnOriginXAngst"), _num(tab, "rlnOriginYAngst")
    elif "rlnOriginX" in tab:                        # RELION 3.0: pixels of the particle image
        a = img_ps if np.isfinite(img_ps).all() else (_num(tab, "rlnDetectorPixelSize") * 1e4 / _num(tab, "rlnMagnification")
                                                      if "rlnMagnification" in tab else np.full(n, np.nan))
        sx, sy = _num(tab, "rlnOriginX") * a, _num(tab, "rlnOriginY") * a
    if sx is not None:
        info["shift_from"] = "rlnOrigin"
    if "rlnImageSize" in (opt.columns if opt is not None else ()) and np.isfinite(img_ps).any():
        info["box_a"].append(float(pd.to_numeric(opt["rlnImageSize"]).median() * np.nanmedian(img_ps)))
    t = _table(n, name=names, x=_num(tab, "rlnCoordinateX"), y=_num(tab, "rlnCoordinateY"), score=score, src_apix=ps)
    t["shift_a_x"], t["shift_a_y"] = (sx if sx is not None else 0.0), (sy if sy is not None else 0.0)
    return t


def read_cryolo(path: str, info: dict) -> pd.DataFrame:
    """A crYOLO .cbox (STAR since crYOLO 1.8: CoordinateX / Y / Width / Height / Confidence; older: x y w h conf
    columns) - the box's lower-left corner, so the centre is corner + size / 2."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        head = fh.read(4096)
    if "loop_" in head or head.lstrip().startswith("data_"):
        from .star import read_star
        tab = next((b for b in read_star(path).values() if {"CoordinateX", "CoordinateY"} <= set(b.columns)), None)
        if tab is None:
            raise ValueError(f"{os.path.basename(path)}: no CoordinateX / Y")
        x, y = _num(tab, "CoordinateX"), _num(tab, "CoordinateY")
        w = _num(tab, "Width") if "Width" in tab else np.zeros(len(tab))
        h = _num(tab, "Height") if "Height" in tab else w
        sc = _num(tab, "Confidence") if "Confidence" in tab else None
        info["box_a_px"].append(float(np.nanmedian(w)) if len(w) else 0.0)
        return _table(len(tab), name=[path] * len(tab), x=x + w / 2, y=y + h / 2, score=sc)
    return read_eman(path, info, score_col=4)


def read_eman(path: str, info: dict, score_col: int | None = None) -> pd.DataFrame:
    """An EMAN / crYOLO .box: x y w h [score] per line, the lower-left corner of the box."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            v = line.replace(",", " ").split()
            try:
                rows.append([float(x) for x in v])
            except ValueError:
                continue
    rows = [r for r in rows if len(r) >= 2]
    n = len(rows)
    a = np.array([r[:5] + [np.nan] * (5 - len(r[:5])) for r in rows], np.float64).reshape(n, 5)
    w = np.nan_to_num(a[:, 2]) if n else np.zeros(0)
    h = np.where(np.isfinite(a[:, 3]), a[:, 3], w) if n else np.zeros(0)
    if n and np.isfinite(a[:, 2]).any():
        info["box_a_px"].append(float(np.nanmedian(a[:, 2])))
    sc = a[:, score_col] if score_col is not None and n and np.isfinite(a[:, score_col]).any() else None
    return _table(n, name=[path] * n, x=a[:, 0] + w / 2, y=a[:, 1] + h / 2, score=sc)


_COLS = dict(name=("image_name", "micrograph", "micrograph_name", "micrographname", "mic", "mic_name", "image", "name",
                   "file", "filename", "rlnmicrographname", "micrograph_path"),
             x=("x", "x_coord", "xcoord", "x_px", "coordinatex", "rlncoordinatex", "center_x", "x_center", "xcenter"),
             y=("y", "y_coord", "ycoord", "y_px", "coordinatey", "rlncoordinatey", "center_y", "y_center", "ycenter"),
             score=("score", "confidence", "fom", "figure_of_merit", "rlnautopickfigureofmerit", "ncc", "ncc_score",
                    "probability", "z"))


def read_text(path: str, info: dict) -> pd.DataFrame:
    """Topaz .txt / .csv (image_name, x_coord, y_coord, score) or any table with a header naming the micrograph, x, y
    (and score) columns; without a header: x y [score] (one micrograph, named by the file) or name x y [score]."""
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return _table(0)
    sep = "\t" if "\t" in lines[0] else "," if "," in lines[0] else None
    split = (lambda s: [x.strip() for x in s.split(sep)]) if sep else (lambda s: s.split())
    head = [h.strip().lower() for h in split(lines[0])]

    def isnum(v):
        try:
            float(v)
            return True
        except ValueError:
            return False
    rows = [split(ln) for ln in lines]
    if not all(isnum(v) for v in head[1:]) and any(h in _COLS["x"] for h in head):
        col = {k: next((head.index(c) for c in names if c in head), None) for k, names in _COLS.items()}
        if col["x"] is None or col["y"] is None:
            raise ValueError(f"{os.path.basename(path)}: no x / y columns in its header ({', '.join(head)})")
        body = [r for r in rows[1:] if len(r) == len(head)]
        num = lambda i: np.array([float(r[i]) if isnum(r[i]) else np.nan for r in body], np.float64)
        names = [r[col["name"]] for r in body] if col["name"] is not None else [path] * len(body)
        return _table(len(body), name=names, x=num(col["x"]), y=num(col["y"]),
                      score=num(col["score"]) if col["score"] is not None else None)
    body = [r for r in rows if len(r) >= 2]
    named = not isnum(body[0][0]) if body else False
    o = 1 if named else 0
    body = [r for r in body if len(r) >= o + 2 and isnum(r[o]) and isnum(r[o + 1])]
    x = np.array([float(r[o]) for r in body], np.float64)
    y = np.array([float(r[o + 1]) for r in body], np.float64)
    sc = np.array([float(r[o + 2]) if len(r) > o + 2 and isnum(r[o + 2]) else np.nan for r in body])
    return _table(len(body), name=[r[0] for r in body] if named else [path] * len(body), x=x, y=y,
                  score=sc if np.isfinite(sc).any() else None)


def read_files(files: list[str], fmt: str = "auto", project_dir: str = "", log=print) -> tuple[pd.DataFrame, dict]:
    """Every coordinate in the files: name (the micrograph as the file names it), x, y (its pixels), score, src_apix,
    src_nx / src_ny (0: not known), shift_a_x / shift_a_y (A, the alignment shift), file; and what was read (formats,
    box sizes, notes)."""
    from .moviejobs import _wsl
    info = dict(formats={}, box_a=[], box_a_px=[], notes=[], shift_from=None)
    parts = []
    for p in files:
        f = _sniff(p) if fmt == "auto" else fmt
        rd = dict(cryosparc=read_cryosparc, cryolo=read_cryolo, eman=read_eman, topaz=read_text, text=read_text)
        if f == "relion":
            t = read_relion(p, info, _wsl(project_dir) if project_dir else "")
        elif f in rd:
            t = rd[f](p, info)
        else:
            raise ValueError(f"format {f!r}: one of {', '.join(FORMATS)}")
        if "shift_a_x" not in t:
            t["shift_a_x"], t["shift_a_y"] = 0.0, 0.0
        t["file"] = p
        info["formats"][f] = info["formats"].get(f, 0) + 1
        parts.append(t)
    tab = pd.concat(parts, ignore_index=True) if parts else _table(0)
    ok = np.isfinite(tab["x"].to_numpy(float)) & np.isfinite(tab["y"].to_numpy(float))
    if not ok.all():
        info["notes"].append(f"{int((~ok).sum()):,} rows without a finite x / y left out")
        tab = tab[ok].reset_index(drop=True)
    if not len(tab):
        raise ValueError("no particle coordinates in " + (os.path.basename(files[0]) if len(files) == 1 else
                                                          f"{len(files)} files"))
    log(f"[import picks] {len(tab):,} coordinates on {tab['name'].nunique():,} micrograph names from {len(files)} file"
        f"{'s' if len(files) > 1 else ''} ({', '.join(f'{k} {v}' for k, v in info['formats'].items())})")
    return tab, info


# ---------------------------------------------------------------------------------------------- mapping


def scale_of(t: pd.DataFrame, mic: pd.Series, s: ImportPicksSettings) -> tuple[float, str]:
    """(factor from the source's pixels to ours, how it was found) for one micrograph's picks."""
    if s.scale > 0:
        return float(s.scale), "given"
    nx_s, ny_s = int(t["src_nx"].iloc[0]), int(t["src_ny"].iloc[0])
    if s.transpose:
        nx_s, ny_s = ny_s, nx_s
    nx, ny = int(mic["nx"]), int(mic["ny"])
    if nx_s > 0 and ny_s > 0:
        sx, sy = nx / nx_s, ny / ny_s
        if abs(sx - sy) <= 0.01 * max(sx, sy):
            return 0.5 * (sx + sy), "shape"
        raise ValueError(f"the source's micrographs are {nx_s} x {ny_s} px, ours {nx} x {ny} (x {sx:.3f}, y {sy:.3f}): "
                         "not the same field of view at another pixel size"
                         + (" - transposed? set transpose yes" if abs(nx / ny_s - ny / nx_s) <= 0.01 * nx / ny_s else
                            ": give scale"))
    a = float(s.source_apix) if s.source_apix > 0 else float(np.nanmedian(t["src_apix"])) if np.isfinite(t["src_apix"]).any() else 0.0
    if a > 0:
        return a / float(mic["apix"]), "pixel size"
    return 1.0, "assumed"


def extent_check(x: np.ndarray, y: np.ndarray, rows: np.ndarray, mics: pd.DataFrame) -> float:
    """Of picks mapped without a known scale (assumed 1): how far they reach into their micrographs, the larger of the
    x and y 99.5th percentiles over the micrographs' widths / heights (after the transpose). Coordinates beyond them
    refuse the job (scale or source_apix needed); the extent never sets a scale (clustered picks would fool it)."""
    nx, ny = mics["nx"].to_numpy(float)[rows], mics["ny"].to_numpy(float)[rows]
    return float(max(np.percentile(x / nx, 99.5), np.percentile(y / ny, 99.5)))


def transform(x, y, nx: int, ny: int, flip_x: bool, flip_y: bool):
    """Mirror our-pixel coordinates (pixel centres at integers)."""
    return (nx - 1 - x if flip_x else x), (ny - 1 - y if flip_y else y)


def map_coords(tab: pd.DataFrame, mics: pd.DataFrame, rows: np.ndarray, s: ImportPicksSettings, flips=None) -> dict:
    """Every pick in our pixels, unmirrored (qx, qy: re-centred, transposed, scaled) and as set (x, y: mirrored and
    offset), with the scale per micrograph and how it was found."""
    qx, qy = np.zeros(len(tab)), np.zeros(len(tab))
    scale = np.zeros(len(tab))
    how = {}
    assumed = np.zeros(len(tab), bool)
    for r, idx in pd.Series(np.arange(len(tab))).groupby(rows):
        t = tab.iloc[idx.to_numpy()]
        f, h = scale_of(t, mics.iloc[int(r)], s)
        how[h] = how.get(h, 0) + 1
        scale[idx.to_numpy()] = f
        assumed[idx.to_numpy()] = h == "assumed"
    x, y = tab["x"].to_numpy(float).copy(), tab["y"].to_numpy(float).copy()
    if s.recenter:                                   # in the source's pixels: A / its pixel size (ours / scale)
        bad = ~(np.isfinite(tab["shift_a_x"].to_numpy(float)) & np.isfinite(tab["shift_a_y"].to_numpy(float)))
        if bad.any():                                # (NaN centres: dropped as outside, or written with outside keep)
            raise ValueError(f"recenter: {int(bad.sum()):,} of {len(tab):,} picks have a shift that cannot be put in "
                             "Å (RELION 3.0 rlnOriginX / Y are in particle-image pixels and the file gives neither "
                             "rlnImagePixelSize nor rlnDetectorPixelSize / rlnMagnification): set recenter off to keep "
                             "the coordinates as they are")
        a_src = mics["apix"].to_numpy(float)[rows] / scale
        x = x - tab["shift_a_x"].to_numpy(float) / a_src
        y = y - tab["shift_a_y"].to_numpy(float) / a_src
    if s.transpose:
        x, y = y, x
    qx, qy = x * scale, y * scale
    reach = extent_check(qx[assumed], qy[assumed], rows[assumed], mics) if assumed.any() else None
    if reach is not None and reach > 1.05:
        raise ValueError(f"the file gives neither the micrographs' shape nor their pixel size, and its coordinates reach "
                         f"{reach:.2f} x our micrographs' size (the same pixel size assumed): give scale (e.g. 0.5 for "
                         f"super-resolution micrographs there) or source_apix")
    nx, ny = mics["nx"].to_numpy(float)[rows], mics["ny"].to_numpy(float)[rows]
    fx, fy = (s.flip_x, s.flip_y) if flips is None else flips
    ox, oy = transform(qx, qy, nx, ny, fx, fy)
    apix = mics["apix"].to_numpy(float)[rows]
    ox, oy = ox + s.offset_x_a / apix, oy + s.offset_y_a / apix
    return dict(qx=qx, qy=qy, x=ox, y=oy, scale=scale, how=how, reach=reach)


# ---------------------------------------------------------------------------------------------- the check
def _bin(img: np.ndarray, b: int) -> np.ndarray:
    ny, nx = (img.shape[0] // b) * b, (img.shape[1] // b) * b
    return img[:ny, :nx].reshape(ny // b, b, nx // b, b).mean(axis=(1, 3))


def contrast_map(img: np.ndarray, apix: float, diameter_a: float) -> tuple[np.ndarray, np.ndarray, int]:
    """(D, valid, b): the micrograph block-binned by b (~12 px per diameter), its slow background taken out, and the
    mean over a disk of radius 0.33 diameters less the mean over an annulus from 0.6 to 0.9 diameters, in robust sd
    units; valid: pixels whose annulus lies inside the micrograph."""
    from scipy.ndimage import gaussian_filter
    from scipy.signal import fftconvolve
    b = max(1, int(round(diameter_a / 12.0 / apix)))
    m = _bin(np.asarray(img, np.float32), b).astype(np.float64)
    a = apix * b
    r = diameter_a / a / 2.0
    m = m - gaussian_filter(m, 3.0 * r)
    m /= (1.4826 * np.median(np.abs(m - np.median(m))) + 1e-12)
    R = int(math.ceil(1.8 * r))
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(xx, yy)
    disk = (rr <= 0.66 * r).astype(np.float64)
    ann = ((rr >= 1.2 * r) & (rr <= 1.8 * r)).astype(np.float64)
    D = fftconvolve(m, disk / disk.sum(), mode="same") - fftconvolve(m, ann / ann.sum(), mode="same")
    valid = np.zeros(D.shape, bool)
    if D.shape[0] > 2 * R and D.shape[1] > 2 * R:
        valid[R:-R, R:-R] = True
    else:
        valid[:] = True
    v = D[valid]
    D = (D - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-12)
    return D, valid, b


def _at(D: np.ndarray, valid: np.ndarray, b: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """D at our-pixel positions (NaN where not valid)."""
    j = np.round((np.asarray(x) - (b - 1) / 2.0) / b).astype(np.int64)
    i = np.round((np.asarray(y) - (b - 1) / 2.0) / b).astype(np.int64)
    ok = (i >= 0) & (i < D.shape[0]) & (j >= 0) & (j < D.shape[1])
    out = np.full(len(j), np.nan)
    ok[ok] &= valid[i[ok], j[ok]]
    out[ok] = D[i[ok], j[ok]]
    return out


def candidates(square: bool) -> list[tuple[str, bool, bool, bool]]:
    """(name, transpose, flip_x, flip_y) of the mirror images the check scores."""
    out = [("no mirror", False, False, False), ("flip y", False, False, True), ("flip x", False, True, False),
           ("flip x and y", False, True, True)]
    if square:
        out += [("transpose", True, False, False), ("transpose, flip y", True, False, True),
                ("transpose, flip x", True, True, False), ("transpose, flip x and y", True, True, True)]
    return out


CHECK_PICKS = 2000         # the check reads micrographs (most picks first) until it has this many picks ...
CHECK_MAX = (500, 30)      # ... or this many micrographs, of which at most the second number read from their files
                           # (no valid preview of the dashboard's for them; the rest skipped): 1,006
                           # picks on 300 previews of one of our data sets (1.6 picks per micrograph) gave z 7.8 in 77 s,
                           # 1,371 on 500 z 8.8 (mirror images <= -1.4) in ~200 s from an HDD


def _preview_image(project: Project, mic):
    """(image, k): the micrograph's preview the dashboard made (data/NNN/Preview/<stem>.png, block-binned by k = its
    micview._bin factor, 8 bits) when it is there and has the expected shape, else None."""
    from .micview import _preview_dir
    ny, nx = int(mic["ny"]), int(mic["nx"])
    k = max(1, int(math.ceil(max(ny, nx) / 1024)))
    p = os.path.join(_preview_dir(project, int(mic["job_id"])), f"{mic['stem']}.png")
    if k > 1 and os.path.exists(p):
        try:
            from PIL import Image
            with Image.open(p) as im:
                a = np.asarray(im.convert("L"), np.float32)
            if a.shape == (ny // k, nx // k):
                return a, k
        except (OSError, ValueError):
            pass
    return None


def _peak(P: np.ndarray) -> tuple[float, float]:
    """(dx, dy) in patch pixels of the mean contrast's peak from the centre: the centroid of what lies above half its
    maximum within 0.75 of the half-width, in the connected part around the maximum."""
    from scipy.ndimage import label
    c = P.shape[0] // 2
    yy, xx = np.mgrid[-c:c + 1, -c:c + 1]
    inner = np.hypot(xx, yy) <= 0.75 * c
    Q = np.where(inner, P, -np.inf)
    i, j = np.unravel_index(np.argmax(Q), Q.shape)
    top = Q[i, j]
    if not np.isfinite(top) or top <= 0:
        return 0.0, 0.0
    lab, _ = label(Q > 0.5 * top)
    w = np.where(lab == lab[i, j], Q - 0.5 * top, 0.0)
    return float((xx * w).sum() / w.sum()), float((yy * w).sum() / w.sum())


def check_orientation(project: Project, mics: pd.DataFrame, rows: np.ndarray, qx: np.ndarray, qy: np.ndarray,
                      s: ImportPicksSettings, diameter_a: float, log=print) -> dict:
    """Score every mirror image of the mapping on the micrographs with the most picks (until CHECK_PICKS picks, at most
    check_micrographs or CHECK_MAX micrographs): the contrast map at the picks against every position of the micrograph,
    as a z over all the picks (sign: dark particles score positive). Returns the scores, the one set, the best, a
    verdict and the mean contrast patch around the picks as set (its peak: their offset)."""
    from .maputil import read_micrograph
    counts = pd.Series(rows).value_counts()
    most = int(s.check_micrographs) if s.check_micrographs > 0 else CHECK_MAX[0]
    max_files = min(most, CHECK_MAX[1])
    sq = bool((mics["nx"] == mics["ny"]).all())
    cands = candidates(sq)
    sign = -1.0 if s.dark else 1.0
    vals = {c[0]: [] for c in cands}
    # (candidates act on the coordinates after the transpose as set: their flips replace flip_x / flip_y, their transpose
    # is one more)
    used = next(c[0] for c in cands if (c[1], c[2], c[3]) == (False, bool(s.flip_x), bool(s.flip_y)))
    H = None
    patches, shown, read, files_read, skipped, n = {c[0]: [] for c in cands}, [], 0, 0, 0, 0
    for r, cnt in counts.items():                   # most picks first: previews, files only up to max_files
        if read >= most or n >= CHECK_PICKS:
            break
        mic = mics.iloc[int(r)]
        got = _preview_image(project, mic)
        if got is None:
            if files_read >= max_files:
                skipped += 1
                continue
            files_read += 1
            try:
                got = read_micrograph(project.abs(mic["path"]), np.float32), 1
            except (OSError, ValueError) as e:
                log(f"[import picks] check: {mic['stem']} not read ({e})")
                continue
        img, k = got
        read += 1
        n += int(cnt)
        apix = float(mic["apix"])
        D, valid, b = contrast_map(img, apix * k, diameter_a)
        kb = k * b                                   # our pixels per pixel of D
        sel = rows == r
        nx, ny = int(mic["nx"]), int(mic["ny"])
        if H is None:
            H = max(2, int(math.ceil(diameter_a / (apix * kb))))
        for name, tr, fx, fy in cands:
            x, y = (qy[sel], qx[sel]) if tr else (qx[sel], qy[sel])
            x, y = transform(x, y, nx, ny, fx, fy)
            x, y = x + s.offset_x_a / apix, y + s.offset_y_a / apix
            vals[name].append(sign * _at(D, valid, kb, x, y))
            jj = np.round((x - (kb - 1) / 2.0) / kb).astype(int)       # the mean contrast around the picks: its
            ii = np.round((y - (kb - 1) / 2.0) / kb).astype(int)       # peak is where the particles' centres are
            for i, j in zip(ii, jj):
                if H <= i < D.shape[0] - H and H <= j < D.shape[1] - H:
                    patches[name].append(sign * D[i - H:i + H + 1, j - H:j + H + 1])
        x, y = transform(qx[sel], qy[sel], nx, ny, bool(s.flip_x), bool(s.flip_y))
        x, y = x + s.offset_x_a / apix, y + s.offset_y_a / apix
        if len(shown) < 2:
            f = max(1, int(math.ceil(max(img.shape) / 900)))
            shown.append(dict(row=r, img=_bin(img, f), bin=k * f, x=x, y=y, stem=str(mic["stem"]), apix=apix))
    scores = []
    for name, *_ in cands:
        v = np.concatenate(vals[name]) if vals[name] else np.zeros(0)
        v = v[np.isfinite(v)]
        d = float(v.mean()) if len(v) else 0.0
        scores.append(dict(name=name, n=int(len(v)), effect=round(d, 3), z=round(d * math.sqrt(max(1, len(v))), 2)))
    out = dict(micrographs=read, scores=scores, used=used, files_read=files_read, previews=read - files_read,
               skipped=skipped)
    best = max(scores, key=lambda c: c["z"])
    mine = next(c for c in scores if c["name"] == used)
    out["best"] = best["name"]
    if best["name"] != used and best["z"] >= Z_OK and best["z"] >= mine["z"] + max(Z_MARGIN, 0.25 * best["z"]):
        out["verdict"] = "other"
        tr, fx, fy = next((tr, fx, fy) for n_, tr, fx, fy in cands if n_ == best["name"])
        want = dict(transpose=bool(s.transpose) != tr, flip_x=fx, flip_y=fy)
        out["suggest"] = {k_: v for k_, v in want.items() if v != bool(getattr(s, k_))}
    elif mine["z"] >= Z_OK:
        out["verdict"] = "confirmed"
    elif mine["z"] <= -Z_OK and abs(mine["z"]) >= max(abs(c["z"]) for c in scores) - 1e-9:
        out["verdict"] = "contrast"                  # the picks stand out, with the other sign: dark set wrongly?
    else:
        out["verdict"] = "weak"
    if patches[used]:
        out["patch"] = np.mean(patches[used], 0)
        out["patch_n"] = len(patches[used])
        c = out["patch"].shape[0] // 2
        out["patch_a"] = round(diameter_a / c, 2)    # A per patch pixel (H = the diameter in its pixels)
        out["offset_a"] = [round(v * out["patch_a"], 1) for v in _peak(out["patch"])]
        if best["name"] != used and patches[best["name"]]:
            out["patch_best"] = np.mean(patches[best["name"]], 0)
    out["shown"] = shown
    return out


def check_message(chk: dict, s: ImportPicksSettings, diameter_a: float) -> tuple[str, str]:
    """(level: ok / warn / refuse, text) of a check."""
    sc = {c["name"]: c for c in chk["scores"]}
    mine, best = sc[chk["used"]], sc[chk["best"]]
    if chk["verdict"] == "other":
        fix = ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in chk["suggest"].items())
        return ("refuse" if s.check == "refuse" else "warn",
                f"the picks fit the micrographs mirrored ({best['name']}: z {best['z']:.1f}) much better than as set "
                f"({chk['used']}: z {mine['z']:.1f}) on {chk['micrographs']} micrographs: set {fix}"
                + (" (or check off to keep them as set)" if s.check == "refuse" else ""))
    off = chk.get("offset_a") or [0.0, 0.0]
    shift = math.hypot(*off)
    note = (f"; the particles' centres lie {off[0]:+.0f}, {off[1]:+.0f} A (x, y) from the picks on average: "
            f"offset_x_a {s.offset_x_a + off[0]:.0f} and offset_y_a {s.offset_y_a + off[1]:.0f} would centre them"
            if shift > 0.2 * diameter_a and chk["verdict"] in ("confirmed", "weak") else "")
    if chk["verdict"] == "confirmed":
        return ("warn" if note else "ok", f"orientation confirmed: the picks stand out from the micrographs (z "
                                          f"{mine['z']:.1f}; mirror images {max(c['z'] for c in chk['scores'] if c['name'] != chk['used']):.1f} at most)" + note)
    if chk["verdict"] == "contrast":                 # (z is the contrast of the polarity as set: dark or bright)
        if s.dark:
            return ("warn", f"the picks are brighter than their surroundings (z {mine['z']:.1f} for dark particles): "
                            f"if the particles are bright (negative stain), set dark no")
        return ("warn", f"the picks are darker than their surroundings (z {mine['z']:.1f} for bright particles): if the "
                        f"particles are dark (cryo-EM), set dark yes")
    return ("warn", f"the check could not confirm the orientation: the picks do not stand out from the micrographs "
                    f"(z {mine['z']:.1f} as set, {best['z']:.1f} at best, {chk['micrographs']} micrographs) - look at "
                    f"the picks on the micrographs" + note)


# ---------------------------------------------------------------------------------------------- the job
def importpicks_job(project: Project, micrographs, s: ImportPicksSettings, label: str = "") -> Job:
    """An ImportPicks job on a MotionCtf job (or the one an ImportMicrographs job made); settings checked first."""
    for k, allowed in (("format", FORMATS), ("outside", OUTSIDE), ("check", CHECKS)):
        if getattr(s, k) not in allowed:
            raise ValueError(f"{k} {getattr(s, k)!r}: one of {', '.join(allowed)}")
    if s.name_regex:
        try:
            re.compile(s.name_regex)
        except re.error as e:
            raise ValueError(f"name_regex {s.name_regex!r}: {e}") from None
    for k in ("check_micrographs", "diameter_a", "source_apix", "scale", "min_distance_a"):
        if getattr(s, k) < 0:
            raise ValueError(f"{k}: {getattr(s, k):g} - it cannot be negative")
    files = coordinate_files(s.files)
    mc = project.job(micrographs)
    if mc.type == "ImportMicrographs":
        if not mc.params.get("micrographs_job"):
            raise ValueError(f"{mc.name} has not made its micrographs yet: import the picks when it has finished")
        mc = project.job(mc.params["micrographs_job"])
    if mc.type != "MotionCtf":
        raise ValueError(f"{mc.name} is a {mc.type} job: the micrographs are a Motion & CTF or Import micrographs job")
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", base_name(files[0]))[:40]
    return project.new_job("ImportPicks", dict(params_of(s), micrographs=mc.id, files_found=len(files)), [mc],
                           label or (f"{base}_on{mc.id:03d}" if len(files) == 1 else f"{len(files)}files_on{mc.id:03d}"))


def _diameter(project: Project, s: ImportPicksSettings, info: dict, scale: float, our_apix: float,
              tab_xy=None) -> tuple[float, str]:
    if s.diameter_a > 0:
        return float(s.diameter_a), "given"
    from . import sample
    try:
        sm = sample.read(project)
        d = float(sm.get("diameter_a") or sm.get("longest_a") or 0)
    except Exception:                                # noqa: BLE001 - no sample: the source's box
        d = 0.0
    if d > 0:
        return d, "the project's sample"
    if info["box_a"]:
        return round(float(np.median(info["box_a"])) / 1.5, 1), "2 / 3 of the source's particle box"
    if info["box_a_px"] and scale > 0:
        return round(float(np.median(info["box_a_px"])) * scale * our_apix, 1), "the source's box size"
    return 150.0, "not known (150 A assumed: give diameter_a)"


@logged
def run_importpicks(project: Project, job, log=print) -> dict:
    """Read the coordinate files, match their micrographs to ours, map the coordinates, check the orientation on the
    micrographs, and write the picks table (preview: stop before it and wait)."""
    from . import progress
    job = project.job(job)
    s = settings_of(job, ImportPicksSettings)
    t0 = time.time()
    progress.stages([("read", "Reading the files"), ("match", "Matching names"), ("check", "Checking the orientation"),
                     ("write", "Writing the picks")])
    progress.stage("read")
    mc = project.job(job.params["micrographs"])
    mics = project.micrographs(mc).reset_index(drop=True)
    if not len(mics):
        raise ValueError(f"{mc.name} has no micrographs")
    files = coordinate_files(s.files)
    tab, info = read_files(files, s.format, s.project_dir, log)
    warn = list(info["notes"])
    progress.stage("match")
    names = tab["name"].astype(str).tolist()
    m = match_names(list(dict.fromkeys(names)), mics, s.name_regex)
    if m["ambiguous"]:
        ex = list(m["ambiguous"].items())[:5]
        raise ValueError(f"{len(m['ambiguous'])} micrograph names match more than one of {mc.name}'s micrographs, e.g. "
                         + "; ".join(f"{base_name(n)} -> {', '.join(str(mics['stem'].iloc[i]) for i in rows[:3])}"
                                     for n, rows in ex)
                         + ": give name_regex (the part of the name that tells them apart)")
    if m["collisions"]:
        ex = list(m["collisions"].items())[:4]
        raise ValueError(f"{len(m['collisions'])} of {mc.name}'s micrographs are matched by names of different micrographs "
                         f"in the files, e.g. " + "; ".join(f"{mics['stem'].iloc[r]} <- {', '.join(ns[:3])}" for r, ns in ex)
                         + ": give name_regex (searched in the whole name, folders too) to tell them apart")
    row_of = m["matched"]
    has = np.array([n in row_of for n in names])
    n_src = len(dict.fromkeys(names))
    log(f"[import picks] names: {len(row_of):,} of {n_src:,} micrograph names matched ("
        + ", ".join(f"{lv} {sum(1 for v in m['level'].values() if v == lv):,}" for lv in LEVELS
                    if any(v == lv for v in m["level"].values())) + f"); {int(has.sum()):,} of {len(tab):,} picks")
    if not has.any():
        ours = mics["stem"].astype(str).tolist()
        raise ValueError(f"no micrograph name in the file matches one of {mc.name}'s {len(mics):,} micrographs (the "
                         f"file: {', '.join(base_name(n) for n in list(dict.fromkeys(names))[:3])}; ours: "
                         f"{', '.join(ours[:3])}): give name_regex, or choose the micrographs of the same session")
    unmatched_src = [base_name(n) for n in m["unmatched"]]
    if len(row_of) < n_src:
        warn.append(f"{n_src - len(row_of):,} of the {n_src:,} micrographs the file names are not among {mc.name}'s "
                    f"(their {int((~has).sum()):,} picks left out), e.g. {', '.join(unmatched_src[:3])}")
    tab = tab[has].reset_index(drop=True)
    rows = np.array([row_of[n] for n in tab["name"].astype(str)], np.int64)
    # ------------------------------------------------------------ mapping
    mp = map_coords(tab, mics, rows, s)
    scale_used = float(np.median(mp["scale"]))
    if mp["reach"] is not None:
        warn.append(f"the file gives neither the micrographs' shape nor their pixel size: the same pixel size as ours "
                    f"assumed (scale 1; the picks reach {mp['reach']:.2f} x the micrographs' size) - give scale or "
                    f"source_apix if the other program's micrographs had another pixel size"
                    + (": the picks cover only part of the micrographs, as binned coordinates would"
                       if mp["reach"] < 0.55 else ""))
    a_ratio = None
    if s.scale <= 0 and np.isfinite(tab["src_apix"]).any() and mp["how"].get("shape"):
        a_ratio = float(np.nanmedian(tab["src_apix"])) / float(mics["apix"].median())
        if abs(a_ratio - scale_used) > 0.02 * scale_used:
            warn.append(f"the micrographs' shapes give scale {scale_used:.4f}, their pixel sizes {a_ratio:.4f} "
                        f"({np.nanmedian(tab['src_apix']):.4f} vs {mics['apix'].median():.4f} A): the shapes are used "
                        f"(same field of view)")
    our_apix = float(mics["apix"].median())
    diameter, d_how = _diameter(project, s, info, scale_used, our_apix)
    if s.recenter and not info.get("shift_from"):
        warn.append("recenter: the file has no alignment shifts - the picks are as given")
    progress.stage("check")
    chk = None
    key = _check_key(s, mc, diameter, mics, rows, mp)
    prev = (project.summary_of(job) or {}).get("check") if job.params.get("confirmed") else None
    if s.check != "off" and prev and prev.get("key") == key and prev.get("scores"):
        chk = dict(prev)                             # Write the picks after a preview, nothing changed: its check
        log("[import picks] check: as in the preview (same settings and files)")
    elif s.check != "off":
        chk = check_orientation(project, mics, rows, mp["qx"], mp["qy"], s, diameter, log)
        level, text = check_message(chk, s, diameter)
        chk["level"], chk["message"], chk["key"] = level, text, key
        log("[import picks] check: " + "; ".join(f"{c['name']} z {c['z']:.1f}" for c in chk["scores"]))
        log(f"[import picks] {text}")
        if chk.get("offset_a"):
            log(f"[import picks] mean contrast peak at {chk['offset_a'][0]:+.1f}, {chk['offset_a'][1]:+.1f} A from the "
                f"picks ({chk.get('patch_n', 0):,} picks, diameter {diameter:.0f} A)")
    xy_a = np.stack([mp["x"], mp["y"]], 1) * mics["apix"].to_numpy(float)[rows][:, None]
    nx, ny = mics["nx"].to_numpy(float)[rows], mics["ny"].to_numpy(float)[rows]
    inside = (mp["x"] >= 0) & (mp["x"] <= nx - 1) & (mp["y"] >= 0) & (mp["y"] <= ny - 1)
    n_out = int((~inside).sum())
    score = tab["score"].to_numpy(float)
    has_score = bool(np.isfinite(score).any())
    score = np.where(np.isfinite(score), score, 1.0 if not has_score else np.nanmin(score))
    keep = inside.copy() if s.outside == "drop" else np.ones(len(tab), bool)
    if n_out:
        (warn if n_out > 0.05 * len(tab) else info["notes"]).append(
            f"{n_out:,} picks lie outside their micrograph ({'dropped' if s.outside == 'drop' else 'kept'})")
    from .jobs import pick_duplicate_distance, unique_points      # the rule Extract and the 3D jobs apply to these
    dist = pick_duplicate_distance("ImportPicks", dict(min_distance_a=s.min_distance_a, diameter_a=diameter))   # picks
    k2 = unique_points(xy_a[keep], rows[keep], score[keep], dist)
    n_dup = int((~k2).sum())
    keep[np.flatnonzero(keep)[~k2]] = False
    per = np.bincount(rows[keep], minlength=len(mics))
    matched_rows = sorted(set(row_of.values()))
    none = int(len(mics) - np.count_nonzero(per))
    summ = dict(files=len(files), formats=info["formats"], coordinates=int(len(has)), source_micrographs=n_src,
                matched_micrographs=len(matched_rows), unmatched_source=len(m["unmatched"]),
                matched_by={lv: sum(1 for v in m["level"].values() if v == lv) for lv in LEVELS
                            if any(v == lv for v in m["level"].values())},
                unmatched_examples=unmatched_src[:10],
                micrographs_without_picks=none, micrographs=int(len(mics)),
                ours_without_examples=[str(mics["stem"].iloc[i]) for i in range(len(mics)) if per[i] == 0][:10],
                picks_matched=int(len(tab)), outside=n_out, duplicates_removed=n_dup, duplicate_distance_a=round(dist, 1),
                picks=int(keep.sum()), picks_per_micrograph=round(float(np.median(per[per > 0])), 1) if (per > 0).any() else 0,
                scale=round(scale_used, 5), scale_from=max(mp["how"], key=mp["how"].get) if mp["how"] else "",
                apix_ratio=None if a_ratio is None else round(a_ratio, 5),
                mapping=dict(transpose=bool(s.transpose), flip_x=bool(s.flip_x), flip_y=bool(s.flip_y),
                             offset_a=[s.offset_x_a, s.offset_y_a], recenter=bool(s.recenter and info.get("shift_from"))),
                diameter_a=round(diameter, 1), diameter_from=d_how, score=("from the file" if has_score else "none in the file"),
                shifts=info.get("shift_from"), micrographs_job=mc.name)
    if none > 0.5 * len(mics):
        warn.append(f"{none:,} of {mc.name}'s {len(mics):,} micrographs get no picks (the file names "
                    f"{n_src:,} micrographs)")
    if chk is not None:
        summ["check"] = {k: v for k, v in chk.items() if k not in ("patch", "patch_best", "shown")}
        if chk["level"] == "warn":
            warn.append(chk["message"])
    # the match table: every source micrograph name, ours, how, picks
    cnt = pd.Series(names).value_counts()
    mt = pd.DataFrame(dict(source=list(cnt.index), picks=cnt.to_numpy()))
    mt["micrograph"] = [str(mics["stem"].iloc[row_of[n]]) if n in row_of else "" for n in mt["source"]]
    mt["matched_by"] = [m["level"].get(n, "") for n in mt["source"]]
    mt = mt.sort_values(["micrograph", "source"]).reset_index(drop=True)
    mpath = job.out("matches.csv")
    mt.to_csv(mpath, index=False)
    summ["match_table"] = project.rel(mpath)
    summ["match_rows"] = mt.head(40).assign(source=[base_name(v) for v in mt["source"].head(40)]).to_dict("records")
    try:
        if chk is None or "shown" in chk:            # (a check reused from the preview: its figures are there)
            _figures(job, chk, mics, rows, mp, keep, diameter, s, per)
    except Exception as e:                            # noqa: BLE001 - a figure never fails the job
        log(f"[import picks] no figure: {e}")
    if warn:
        summ["warnings"] = warn
    project.update_params(job, diameter_a=round(diameter, 1), dark=bool(s.dark))
    if chk is not None and chk["level"] == "refuse":
        summ["error"] = chk["message"]
        project.write_summary(job, summ)
        raise ValueError(chk["message"])
    if s.preview and not job.params.get("confirmed"):
        summ["waiting"] = "look at the match table and the check, then Write the picks (or change the settings first)"
        project.set_status(job, "waiting", summ)
        log(f"[import picks] preview: {summ['picks']:,} picks on {len(matched_rows):,} micrographs - waiting for Write "
            f"the picks")
        return summ
    progress.stage("write")
    mv = mics["movie_id"].to_numpy(np.int64)
    cols = dict(x_a=xy_a[:, 0].astype(np.float32), y_a=xy_a[:, 1].astype(np.float32), keep=keep,
                score=score.astype(np.float32), inside=inside.astype(np.float32),
                manual=np.zeros(len(keep), np.float32),      # (the Pick table's filter columns, neutral: Extract
                local_std=np.ones(len(keep), np.float32),     # stores local_std, ReviewPicks reads them as a
                local_mean=np.zeros(len(keep), np.float32))   # ReviewPicks addition's)
    project.table(job, "picks").write(cols, mv[rows])
    n_all = np.bincount(rows, minlength=len(mics))
    now = time.time()
    cat = [(job.id, int(mv[i]), "picks", int(n_all[i]), int(per[i]), float("nan"), now) for i in range(len(mics))]
    with project._db() as db:
        db.execute("DELETE FROM picks WHERE job_id=?", (job.id,))
        db.executemany("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)", cat)
    summ["seconds"] = round(time.time() - t0, 1)
    summ.pop("waiting", None)
    project.set_status(job, "finished", summ)
    log(f"[import picks] {summ['picks']:,} picks on {int(np.count_nonzero(per)):,} micrographs of {mc.name} "
        f"(scale {scale_used:g} from the {summ['scale_from']}, {n_dup:,} duplicates, {n_out:,} outside)")
    return summ


def _check_key(s: ImportPicksSettings, mc: Job, diameter: float, mics: pd.DataFrame, rows: np.ndarray, mp: dict) -> str:
    """What the check depends on, as read now: the settings (the diameter as used: a preview stores it resolved), the
    micrographs job, and the mapped picks themselves - each one's micrograph and position - so a coordinate file an
    autopick.star or a .csg points to, changed after the preview, changes the key too (not only the files given)."""
    import hashlib
    h = hashlib.sha1(json.dumps([{k: v for k, v in params_of(s).items() if k != "diameter_a"}, round(diameter, 1),
                                 mc.id, len(mics)], default=str, sort_keys=True).encode())
    for a in (mics["movie_id"].to_numpy(np.int64)[rows], np.round(mp["qx"], 3), np.round(mp["qy"], 3)):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def confirm(project: Project, job) -> Job:
    """Write the picks of a job waiting in preview: queued again, confirmed (its run writes them)."""
    job = project.job(job)
    if job.type != "ImportPicks":
        raise ValueError(f"{job.name} is not an Import particle locations job")
    summ = {k: v for k, v in project.summary_of(job).items() if k != "waiting"}
    with project.transaction():                      # waiting -> queued and confirmed in one transaction, only from
        project.set_status(job, "queued", summ, _when=("waiting",))      # waiting (a second request, or a queue that
        project.set_params(job, confirmed=True, _when=("queued",))       # started it since: refused, nothing written)
    return project.job(job.id)


# ---------------------------------------------------------------------------------------------- figures
def _figures(job: Job, chk, mics, rows, mp, keep, diameter, s, per):
    from .plotstyle import GRAY, STATUS, T, grid_y, image_axes, norm_img, plt, themed, title, top

    @themed
    def overlay(path):
        shown = chk["shown"]
        fig, axes = plt.subplots(1, len(shown), figsize=(6.2 * len(shown), 4.9))
        axes = np.atleast_1d(axes)
        title(fig, "Imported picks on the micrographs", f"the mapping as set ({chk['used']}); circles: the particle "
                                                        f"diameter ({diameter:.0f} Å)")
        fig.subplots_adjust(top=top(fig, 0.7), bottom=0.03, left=0.02, right=0.98, wspace=0.05)
        from scipy.ndimage import gaussian_filter
        for ax, d in zip(axes, shown):
            im = gaussian_filter(d["img"], max(0.5, 0.08 * diameter / (d["apix"] * d["bin"])))
            ax.imshow(norm_img(im), cmap=GRAY, interpolation="bilinear")
            r = 0.5 * diameter / (d["apix"] * d["bin"])
            for x, y in zip(d["x"], d["y"]):
                ax.add_patch(plt.Circle(((x - (d["bin"] - 1) / 2) / d["bin"], (y - (d["bin"] - 1) / 2) / d["bin"]), r,
                                        fill=False, color=T.series[0], lw=1.0))
            ax.set_title(f"{d['stem']} · {len(d['x'])} picks", fontsize=8)
            image_axes(ax)
        fig.savefig(path)

    @themed
    def check_fig(path):
        import textwrap
        alt = chk.get("patch_best") is not None
        n_ax = 4 if alt else 3
        fig, axes = plt.subplots(1, n_ax, figsize=(3.3 * n_ax + 1.5, 3.9),
                                 gridspec_kw=dict(width_ratios=[1.5] + [1] * (n_ax - 2) + [1.2]))
        title(fig, "Orientation check", textwrap.fill(chk.get("message", ""), 150))
        fig.subplots_adjust(top=top(fig, 1.05), bottom=0.24, left=0.06, right=0.98, wspace=0.4)
        ax = axes[0]
        sc = chk["scores"]
        col = [STATUS["good"] if c["name"] == chk["used"] and chk["verdict"] == "confirmed" else
               STATUS["critical"] if c["name"] == chk["best"] and chk["verdict"] == "other" else
               T.series[0] if c["name"] == chk["used"] else T.ink3 for c in sc]
        ax.bar(range(len(sc)), [c["z"] for c in sc], color=col)
        ax.axhline(Z_OK, color=T.ink3, lw=0.8, ls="--")
        ax.set_xticks(range(len(sc)))
        ax.set_xticklabels([c["name"] + (" (set)" if c["name"] == chk["used"] else "") for c in sc], rotation=30,
                           ha="right", fontsize=7)
        ax.set(ylabel="z, picks against the micrograph")
        ax.set_title(f"{chk['micrographs']:,} micrographs, {max(c['n'] for c in sc):,} picks", fontsize=8)
        grid_y(ax)

        both = [P for P in (chk.get("patch"), chk.get("patch_best")) if P is not None]
        lim = (min(float(P.min()) for P in both), max(float(P.max()) for P in both)) if both else (0, 1)

        def patch(ax, P, what):                      # (one colour scale for both: a flat patch looks flat)
            c = P.shape[0] // 2
            e = c * chk["patch_a"]
            ax.imshow(P, cmap=T.density, extent=[-e, e, e, -e], vmin=lim[0], vmax=lim[1])
            ax.add_patch(plt.Circle((0, 0), diameter / 2, fill=False, color=T.ink2, lw=0.8, ls="--"))
            ax.set_title(what, fontsize=8)
            ax.set(xlabel="x (Å)", ylabel="y (Å)")
        if chk.get("patch") is not None:
            patch(axes[1], chk["patch"], f"mean contrast, {chk['used']} (set)")
            o = chk.get("offset_a") or [0, 0]
            if chk["verdict"] in ("confirmed", "weak"):    # (the peak of a flat patch means nothing)
                axes[1].plot([o[0]], [o[1]], marker="+", color=T.accent, ms=10)
        if alt:
            patch(axes[2], chk["patch_best"], f"mean contrast, {chk['best']}")
        ax = axes[-1]
        n = per[per > 0]
        ax.hist(n, bins=min(40, max(5, len(np.unique(n)))), color=T.series[0])
        ax.set(xlabel="picks per micrograph", ylabel="micrographs")
        ax.set_title(f"{int((per == 0).sum()):,} of {len(per):,} micrographs without picks", fontsize=8)
        grid_y(ax)
        fig.savefig(path)

    if chk is not None and chk.get("shown"):
        overlay(job.out("overlay.png"))
    if chk is not None:
        check_fig(job.out("check.png"))


def key(s: dict) -> str:
    if s.get("picks") is None:
        return ""
    return (f"{s['picks']:,} picks · {s.get('matched_micrographs', 0):,} / {s.get('source_micrographs', 0):,} mics matched"
            + (" · preview" if s.get("waiting") else ""))


def spec():
    """The ImportPicks entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("ImportPicks", "particle locations from cryoSPARC, RELION, crYOLO, EMAN, Topaz or plain text, matched "
                   "to this project's micrographs by name, scaled and checked on the micrographs, as a picking job's "
                   "picks (no particle images needed)", ImportPicksSettings,
                   (Input("micrographs", ("MotionCtf", "ImportMicrographs"),
                          doc="the micrographs the picks belong on: a Motion & CTF or Import micrographs job"),),
                   importpicks_job, run_importpicks, key=key, figures=("check.png", "overlay.png"), holds=("picks",))

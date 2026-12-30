# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A job's results as data: every file it wrote read by its kind, every figure's data (its x.plot.json, figjson.py) as
arrays with axis labels and units, its sharded tables, and the checks its page shows (half-set record, warnings, the
Nyquist note). JobResult (api.py) and the MCP tools job_data / job_figure (mcp_server.py) read through this module, so a
script or an agent never has to read a picture to get a number.

    outputs(job)             every result: name, kind, path, bytes, the call that reads it
    read_path(path)          one file by its extension: json -> dict, csv -> DataFrame, npz -> dict of arrays,
                             star -> {block: DataFrame}, mrc -> (array, apix), cif / pdb -> model, text -> str
    figure_data(plot_json)   a figure's panels with their series as numpy arrays (x, y, labels, units)
    figure_frame(fd)         the same as one long DataFrame (panel, series, kind, x, y, value)
    tables(job), table()     the job's sharded tables (particles, picks, rejected, tilts ...)
    checks(job, summary)     what the job page's Checks card says, as dicts
    page(obj, ...)           any of the above as JSON-safe, size-bounded pages (MCP)

Figure data are what figjson wrote: lines are thinned to 4,000 points and scatters to 20,000, images to 640 px with
their values only below 160 px (heatmaps); panels drawn as pictures (map projections, colour bars, meshes) carry no data.
"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pandas as pd

# file kinds by extension (outputs(): "kind"; read_path dispatches on the same)
KINDS = {".json": "json", ".jsonl": "json", ".csv": "table", ".tsv": "table", ".npz": "arrays", ".npy": "array",
         ".star": "star", ".mrc": "map", ".mrcs": "stack", ".map": "map", ".cif": "model", ".pdb": "model",
         ".png": "figure", ".gif": "picture", ".mp4": "picture", ".xml": "text", ".txt": "text", ".log": "text", ".cxc": "text",
         ".bild": "text", ".defattr": "text", ".md": "text", ".cs": "cryosparc", ".csg": "text"}
TEXT = ("text",)
# the job folder's subfolders listed by outputs() (tables and caches are not files to read one by one)
FOLDERS = ("", "maps", "figures", "data", "models", "relion", "export", "live", "figures/movies",
           "portal",                                 # (portal: a CryoET Data Portal download's citation and records)
           "frames")                                 # (frames: ModelMorph's / StatePathway's per-frame maps and models)
SKIP = {"job.json"}
TABLE_DIRS_SKIP = {"staging"}


class NoData(ValueError):
    """The output exists but holds no data (a picture without its plot.json, a network file, a binary)."""


class Refused(NoData):
    """Not read: a name that is not one of the job's results (an absolute path, '..', a backslash or drive form), a
    file whose real path lies outside the project, or a file above the size limit of a whole-file read."""


# whole-file reads above this are refused (read(name, max_bytes=...) raises it; maps / particles have their own calls)
MAX_READ_BYTES = 1 << 30
_DRIVE = re.compile(r"^[A-Za-z]:")


def check_name(name) -> str:
    """name if it is a plain result name: relative, '/'-separated, no '.' / '..' / empty parts, no backslash, drive
    letter, '~' or NUL; else Refused. (outputs() gives such names: "fsc.json", "relion/tilt_series.star".)"""
    if not isinstance(name, str) or not name or "\x00" in name or "\\" in name or name.startswith(("/", "~")) \
            or _DRIVE.match(name) or any(part in ("", ".", "..") for part in name.split("/")):
        raise Refused(f"{name!r} is not a result name: use a name outputs() lists (no paths, no '..')")
    return name


def _roots(job) -> list[str]:
    """The real folders a job's results may lie in: its own folder and data folder, the project's root and its jobs/
    and data/ folders (each may be a link to another disk; links between jobs stay inside the project)."""
    root = getattr(job, "root", None)
    if root is None and os.path.basename(os.path.dirname(os.path.abspath(job.path))) == "jobs":
        root = os.path.dirname(os.path.dirname(os.path.abspath(job.path)))
    dirs = [job.path, getattr(job, "data_path", None)]
    if root:
        dirs += [root, os.path.join(root, "jobs"), os.path.join(root, "data")]
    out = []
    for d in dirs:
        if d and os.path.isdir(d):
            r = os.path.realpath(d)
            if r not in out:
                out.append(r)
    return out


def inside(job, path: str, roots: list | None = None) -> bool:
    """Whether path's real location (links followed) is inside the job's folders or its project (_roots), not in a
    hidden folder of the project (.celeris)."""
    rp = os.path.realpath(path)
    for r in roots if roots is not None else _roots(job):
        if rp == r or rp.startswith(r.rstrip(os.sep) + os.sep):
            rel = os.path.relpath(rp, r)
            if not rel.split(os.sep)[0].startswith(".") or rel == ".":
                return True
    return False


# ------------------------------------------------------------------------------------------- listing
def plain(job, f: str) -> str:
    return f[len(job.prefix):] if f.startswith(job.prefix) else f


def _reader(kind: str, name: str, has_plot: bool) -> str:
    if kind == "figure":
        return f"figure_data({name[:-4]!r})" if has_plot else "picture only (no plot.json)"
    if kind in ("map", "stack"):
        return f"read({name!r}) -> (array, apix)" + ("; map(...)" if kind == "map" else "")
    if kind in ("cryosparc", "picture"):
        return "a path (not read)"
    return f"read({name!r})"


def outputs(job) -> list[dict]:
    """Every result file of a job (plain names: no jNNN_ prefix; files outside maps/, figures/, data/ and models/ are
    named with their folder, e.g. relion/tilt_series.star) and every sharded table ("table:<name>"). Light-theme
    figures are left out; a figure's plot.json is not listed apart: the figure row says whether it has data."""
    out, seen, roots = [], set(), _roots(job)
    for sub in FOLDERS:
        d = os.path.join(job.path, sub)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            p = os.path.join(d, f)
            if not os.path.isfile(p) or f in SKIP or ".light." in f or f.endswith((".plot.json", ".tmp")) \
                    or ".tmp" in f:
                continue
            name = plain(job, f)
            if sub not in ("", "maps", "figures", "data", "models"):
                name = f"{sub}/{name}"
            if name in seen:
                continue
            seen.add(name)
            ext = os.path.splitext(f)[1].lower()
            kind = "summary" if f == "summary.json" else KINDS.get(ext, "other")
            if f.endswith((".pt", ".pth")):
                kind = "network"
            has_plot = kind == "figure" and os.path.exists(p[:-4] + ".plot.json")
            if not inside(job, p, roots):                # a link out of the project (ImportMap's linked map): listed,
                out.append(dict(name=name, kind=kind, path=p, bytes=os.path.getsize(p), data=False,   # not read
                                read="a link outside the project (not read; map() / file() give it)"))
                continue
            out.append(dict(name=name, kind=kind, path=p, bytes=os.path.getsize(p), data=has_plot if kind == "figure"
                            else kind not in ("picture", "network", "other", "cryosparc"),
                            read=_reader(kind, name, has_plot)))
    for t in tables(job):
        out.append(dict(name=f"table:{t}", kind="rows", path=os.path.join(job.path, t), bytes=_dir_bytes(
            os.path.join(job.path, t)), data=True, read=f"table({t!r})"))
    return out


def _dir_bytes(d: str) -> int:
    try:
        return sum(e.stat().st_size for e in os.scandir(d) if e.is_file())
    except OSError:
        return 0


def tables(job) -> list[str]:
    """The job's sharded tables (folders with an index.json: particles, picks, rejected, sieve, tilts, ptilts ...)."""
    out = []
    try:
        names = sorted(os.listdir(job.path))
    except OSError:
        return out
    roots = _roots(job)
    for f in names:
        if f in TABLE_DIRS_SKIP:
            continue
        if os.path.isfile(os.path.join(job.path, f, "index.json")) and inside(job, os.path.join(job.path, f), roots):
            out.append(f)
    return out


def result_path(job, name: str) -> str | None:
    """The file of one of the job's results by the name outputs() gives it (also "maps/map.mrc" for "map.mrc");
    None when the job has none. Refused for names that are not result names and for files outside the project."""
    check_name(name)
    rows = {r["name"]: r for r in outputs(job) if not r["name"].startswith("table:")}
    r = rows.get(name)
    if r is None and "/" in name and name.split("/", 1)[0] in ("maps", "figures", "data", "models"):
        r = rows.get(name.split("/", 1)[1])
    if r is None:
        return None
    if not inside(job, r["path"]):
        raise Refused(f"{name} is a link outside the project: not read")
    return r["path"]


def table(job, name: str, columns=None) -> pd.DataFrame:
    """One sharded table of the job as a DataFrame (column movie renamed movie_id). Columns of 2D arrays per row
    (e.g. a (n, 2) xy) become one column per component (xy_0, xy_1)."""
    from .tables import ShardedTable
    if name not in tables(job):
        raise KeyError(f"{job.name} has no table {name!r} (tables: {', '.join(tables(job)) or 'none'})")
    t = ShardedTable(os.path.join(job.path, name)).read(columns)
    n = max((len(v) for v in t.values()), default=0)
    cols = {}
    for k, v in t.items():
        v = np.asarray(v)
        if v.ndim == 1 and len(v) == n:
            cols["movie_id" if k == "movie" else k] = v
        elif v.ndim == 2 and len(v) == n:
            for i in range(v.shape[1]):
                cols[f"{k}_{i}"] = v[:, i]
    return pd.DataFrame(cols)


# ------------------------------------------------------------------------------------------- reading files
def _data_bytes(path: str, ext: str) -> int:
    """What reading the file whole holds in memory, roughly: an npz's members uncompressed, else the file's size."""
    if ext == ".npz":
        import zipfile
        try:
            with zipfile.ZipFile(path) as z:
                return sum(i.file_size for i in z.infolist())
        except (OSError, zipfile.BadZipFile):
            pass
    return os.path.getsize(path)


def read_path(path: str, max_bytes: int | None = MAX_READ_BYTES):
    """The data of one result file, by its extension (KINDS). Raises NoData for pictures without data, networks and
    other binaries, Refused above max_bytes (None: no limit)."""
    low = path.lower()
    ext = os.path.splitext(low)[1]
    if max_bytes is not None and not low.endswith((".plot.json", ".png")):
        n = _data_bytes(path, ext)
        if n > max_bytes:
            other = {"map": "map() / half_maps()", "stack": "classes() / particles()", "table": "paging (MCP job_data)",
                     "arrays": "paging (MCP job_data)"}.get(KINDS.get(ext, ""), "a larger max_bytes")
            raise Refused(f"{os.path.basename(path)} holds {n / 2**20:.0f} MB, above the {max_bytes / 2**20:.0f} MB "
                          f"limit of a whole-file read: use {other}, or read(name, max_bytes=...)")
    try:
        return _read(path, low)
    except ValueError as e:                              # (an npz of pickled objects: allow_pickle stays off)
        if isinstance(e, NoData):
            raise
        raise NoData(f"{os.path.basename(path)}: {e}") from None


def _read(path: str, low: str):
    if low.endswith(".plot.json"):
        return figure_data(path)
    ext = os.path.splitext(low)[1]
    kind = KINDS.get(ext)
    if ext == ".json":
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    if ext == ".jsonl":
        with open(path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if kind == "table":
        return pd.read_csv(path, sep="\t" if ext == ".tsv" else ",")
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if ext == ".npy":
        return np.load(path, allow_pickle=False)
    if ext == ".star":
        from .star import read_star
        return read_star(path)
    if kind in ("map", "stack"):
        from .maputil import read_mrc
        return read_mrc(path)
    if kind == "model":
        from .modelval import read_model
        return read_model(path)
    if kind == "figure":
        pj = os.path.splitext(path)[0] + ".plot.json"
        if os.path.exists(pj):
            return figure_data(pj)
        raise NoData(f"{os.path.basename(path)} is a picture without its data (no plot.json beside it)")
    if kind in TEXT or ext == ".csg":
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    raise NoData(f"{os.path.basename(path)}: no reader for {ext or 'this file'} (a picture, network or binary file)")


# ------------------------------------------------------------------------------------------- figures
_UNIT = re.compile(r"[\(\[]([^()\[\]]{1,24})[\)\]]\s*$")


_UNIT_WORDS = {"degrees": "deg", "degree": "deg", "deg": "deg", "°": "deg", "Å": "Å", "A": "Å", "Å²": "Å²", "nm": "nm",
               "µm": "µm", "um": "µm", "%": "%", "s": "s", "px": "px", "kT": "kT", "mrad": "mrad", "e/Å²": "e/Å²",
               "1/Å": "1/Å", "1/Å²": "1/Å²", "kDa": "kDa", "Da": "Da", "rad": "rad", "nats": "nats", "MB": "MB",
               "GB": "GB", "min": "min", "h": "h"}


def unit_of(label: str) -> str:
    """The unit an axis label names: at its end in brackets ("resolution (Å)" -> "Å", "defocus [µm]" -> "µm", "1/d²
    (1/Å²)" -> "1/Å²"), or the whole label when it is one ("Å", "degrees" -> "deg"); "" when none. A bracketed note
    that is no unit ("(relative)", "(clipped at 30)") is not taken for one."""
    lab = (label or "").strip()
    if lab in _UNIT_WORDS:
        return _UNIT_WORDS[lab]
    m = _UNIT.search(lab)
    if m:
        u = m.group(1).strip()
        if u in _UNIT_WORDS or (len(u) <= 8 and " " not in u and any(c in u for c in "Å°%/²µ")):
            return _UNIT_WORDS.get(u, u)
    if lab.startswith("% "):                         # "% of mask voxels"
        return "%"
    first = lab.split(" ")[0].lower() if lab else ""
    return _UNIT_WORDS.get(first, "") if first in ("degrees", "degree") else ""


def _tick_number(s: str) -> float | None:
    try:
        return float(s.replace("−", "-").replace(" ", "").replace(",", ""))
    except (ValueError, AttributeError):
        return None


def _reciprocal_axis(ticks: dict | None) -> bool:
    """A resolution axis: positions in 1/Å, labels the resolution in Å (1 / position)."""
    if not ticks:
        return False
    pairs = [(v, _tick_number(t)) for v, t in zip(ticks.get("v", ()), ticks.get("text", ()))]
    pairs = [(v, t) for v, t in pairs if t and v and v > 0 and t > 0]
    return len(pairs) >= 2 and all(abs(v * t - 1) < 0.03 for v, t in pairs)


def _arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else x for x in (v or [])], dtype=float)


def _axis(p: dict, k: str) -> dict:
    label = p.get(k + "label") or ""
    unit = unit_of(label)
    recip = _reciprocal_axis(p.get(k + "ticks"))
    out = dict(label=label, unit="1/Å" if recip else unit, scale=p.get(k + "scale", "linear"),
               lim=p.get(k + "lim"))
    if recip:
        out["note"] = "values are spatial frequency (1/Å); the tick labels are resolution (Å) = 1 / value"
    t = p.get(k + "ticks")
    if t and not recip and any(_tick_number(x) is None for x in t.get("text", ()) if x):
        out["ticks"] = dict(zip(t.get("text", ()), t.get("v", ())))       # named ticks (categories, class numbers)
    return out


def _series(p: dict, version: int = 2) -> list[dict]:
    from .figlight import limit_of
    out = []
    for ln in p.get("lines", ()):
        on = limit_of(ln, version)
        if on:                                       # a limit drawn across the panel: one value on one axis
            v = float(ln[on][0])
            lim = [float(q) for q in p.get("ylim" if on == "x" else "xlim") or (0, 1)]
            at, along = np.array([v, v]), np.array(lim)
            out.append(dict(kind="limit", label=ln.get("label", ""), axis=on, at=v, x=at if on == "x" else along,
                            y=along if on == "x" else at, color=ln.get("color"), style=ln.get("dash")))
            continue
        out.append(dict(kind="line", label=ln.get("label", ""), x=_arr(ln.get("x")), y=_arr(ln.get("y")),
                        color=ln.get("color"), style=ln.get("dash")))
    for sc in p.get("scatter", ()):
        d = dict(kind="scatter", label=sc.get("label", ""), x=_arr(sc.get("x")), y=_arr(sc.get("y")),
                 color=(sc.get("colors") or [None])[0])
        if sc.get("values") is not None:
            d["value"] = _arr(sc.get("values"))
        out.append(d)
    bars = [b for b in p.get("bars", ()) if not b.get("outline")]
    if bars:
        by = {}
        for b in bars:                               # one series per colour (a histogram, a two-colour bar chart)
            by.setdefault(b.get("color"), []).append(b)
        for col, bs in by.items():
            horiz = any(b.get("horiz") for b in bs)
            if horiz:                                # barh: the value is the width
                x = np.array([b["x"] + b["w"] for b in bs], float)
                y = np.array([b["y"] + b["h"] / 2 for b in bs], float)
                d = dict(kind="barh", x=x, y=y, height=np.array([b["h"] for b in bs], float))
            else:
                x = np.array([b["x"] + b["w"] / 2 for b in bs], float)
                y = np.array([b["y"] + b["h"] for b in bs], float)
                d = dict(kind="bar", x=x, y=y, width=np.array([b["w"] for b in bs], float),
                         bottom=np.array([b["y"] for b in bs], float))
            d.update(label="", color=col)
            if any(b.get("yfrac") or b.get("xfrac") for b in bs):
                d["kind"] = "span"                   # axvspan / axhspan: a shaded band, one side in panel fractions
            out.append(d)
    for f in p.get("fills", ()):
        out.append(dict(kind="fill", label=f.get("label", ""), x=_arr(f.get("x")), y=_arr(f.get("y")),
                        color=f.get("color")))
    for s in p.get("segments", ()):
        out.append(dict(kind="segments", label=s.get("label", ""), x=_arr(s.get("x")), y=_arr(s.get("y")), color=s.get("color"),
                        note="line pieces separated by NaN"))
    return out


def figure_data(plot_json: str) -> dict:
    """A figure's data from its plot.json: dict(name, png, title, texts, panels) where each panel is dict(index, title,
    x / y: dict(label, unit, scale, lim[, note, ticks]), series: [dict(kind line / limit (a line across the panel: axis, at) / scatter / bar / barh / span / fill /
    segments, label, x, y (numpy arrays; NaN = a gap)[, value: a scatter's colour values])], images: [dict(shape,
    extent, z: the values (small images only) or None)], notes: texts written on the panel, legend: dict(title, labels)
    or None) or
    dict(index, picture=True) for a panel kept only as a picture (map projections, colour bars)."""
    with open(plot_json, encoding="utf-8") as f:
        spec = json.load(f)
    base = plot_json[:-len(".plot.json")]
    texts = [t.get("text", "") for t in spec.get("texts", ())]
    panels = []
    for i, p in enumerate(spec.get("panels", ())):
        if "raster" in p or "error" in p:
            panels.append(dict(index=i, picture=True, note=p.get("error") or "drawn as a picture: no data"))
            continue
        imgs = []
        for im in p.get("images", ()):
            z = im.get("z")
            imgs.append(dict(shape=im.get("shape"), extent=im.get("extent"), origin=im.get("origin"),
                             z=None if z is None else _arr2(z), clim=im.get("clim")))
        leg = p.get("legend") or {}
        panels.append(dict(index=i, title=p.get("title") or "", x=_axis(p, "x"), y=_axis(p, "y"),
                           series=_series(p, spec.get("version") or 1), images=imgs,
                           notes=[t.get("text", "") for t in p.get("texts", ())],
                           legend=dict(title=leg.get("title") or "", labels=[it.get("label", "") for it in
                                                                             leg.get("items", ())]) if leg else None,
                           **({"twin_of": p["twin"]} if p.get("twin") is not None else {})))
    return dict(name=os.path.basename(base), png=base + ".png" if os.path.exists(base + ".png") else None,
                title=texts[0] if texts else "", texts=texts, panels=panels)


def _arr2(z) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in row] for row in z], dtype=float)


def figure_frame(fd: dict) -> pd.DataFrame:
    """A figure's series as one long DataFrame: panel, panel_title, series (its index in the panel), label, kind, x,
    y, value (a scatter's colour values, else NaN), x_label, x_unit, y_label, y_unit. Images and picture panels are
    left out (figure_data has them)."""
    cols = {c: [] for c in ("panel", "panel_title", "series", "label", "kind", "x", "y", "value", "x_label", "x_unit",
                            "y_label", "y_unit")}
    for p in fd["panels"]:                           # (columns of arrays, one concatenation: a figure may hold
        if p.get("picture"):                         # thousands of two-point series)
            continue
        for k, s in enumerate(p["series"]):
            n = len(s["x"])
            if not n:
                continue
            y = s["y"][:n] if len(s["y"]) >= n else np.resize(s["y"], n)
            v = s.get("value")
            for c, val in (("panel", p["index"]), ("panel_title", p["title"]), ("series", k),
                           ("label", s.get("label", "")), ("kind", s["kind"]), ("x_label", p["x"]["label"]),
                           ("x_unit", p["x"]["unit"]), ("y_label", p["y"]["label"]), ("y_unit", p["y"]["unit"])):
                cols[c].append(np.full(n, val, dtype=object if isinstance(val, str) else None))
            cols["x"].append(np.asarray(s["x"], float))
            cols["y"].append(np.asarray(y, float))
            cols["value"].append(np.asarray(v, float) if v is not None and len(v) == n else np.full(n, np.nan))
    if not cols["x"]:
        return pd.DataFrame(columns=list(cols))
    return pd.DataFrame({c: np.concatenate(v) for c, v in cols.items()})


def find_figure(job, name: str) -> str | None:
    """The plot.json of a figure by its plain name with or without .png / .plot.json ("fsc", "class01_fsc.png"),
    in figures/ (or flat in an older job's folder); None when there is none."""
    stem = check_name(name)
    for suf in (".plot.json", ".png"):
        if stem.endswith(suf):
            stem = stem[:-len(suf)]
    if "/" in stem:                                      # (figure names are plain: "figures/fsc" = "fsc")
        head, stem = stem.rsplit("/", 1)
        if head not in ("figures", "figures/movies") or not stem:
            return None
    roots = _roots(job)
    for d in (os.path.join(job.path, "figures"), job.path, os.path.join(job.path, "figures", "movies")):
        for n in (job.prefix + stem + ".plot.json", stem + ".plot.json"):
            p = os.path.join(d, n)
            if os.path.exists(p):
                if not inside(job, p, roots):
                    raise Refused(f"{name}: its data file is a link outside the project: not read")
                return p
    return None


def figure_names(job) -> list[str]:
    """Plain names (no .png) of the job's figures that have data."""
    out, roots = [], _roots(job)
    for d in (os.path.join(job.path, "figures"), job.path):
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".plot.json") and ".light." not in f and inside(job, os.path.join(d, f), roots):
                n = plain(job, f[:-len(".plot.json")])
                if n not in out:
                    out.append(n)
    return out


# ------------------------------------------------------------------------------------------- checks
from .validation import HEADLINE as VALWORD, status_text as _status_text   # (the record's words: dash.js VALWORD)
def half_record_type(job_type: str) -> bool:
    """Whether a result of this type says "Half-set record unavailable" when it has no record: the types that hold
    half maps (jobinputs_core.type_holds - the registry's holds, which dash.js halfRecordType reads from the served job
    types), so a new type with half maps is covered and one without (a helical symmetry search) is not."""
    from .jobinputs_core import type_holds
    return "halves" in type_holds(job_type)


_RANK = {"bad": 0, "caution": 1, "info": 2, "good": 3}


def nyquist_note(summ: dict) -> str | None:
    """The page's Nyquist note (dash.js nyquistNote; abinitio.nyquist_note's rule): the resolution within 1.1 x
    Nyquist is a bound set by the pixel size, not a measurement."""
    try:
        r, a = float(summ.get("resolution_a") or 0), float(summ.get("apix") or 0)
    except (TypeError, ValueError):
        r = a = 0.0
    if not (summ.get("resolution_at_nyquist") or (r > 0 and a > 0 and r <= 2.2 * a + 1e-6)):
        return None
    if r > 0 and a > 0:
        return (f"Signal reaches Nyquist: {r:.2f} Å is within 1.1 x Nyquist ({2 * a:.2f} Å at {a:.3f} Å/px), so the "
                f"resolution is a bound, not a measurement. Re-extract the particles at a smaller pixel size from this "
                f"job's alignments and refine again to measure further.")
    return "Signal reaches Nyquist: the FSC is cut off by the pixel size; the resolution is a bound, not a measurement."


def sharpening_warnings(summ: dict) -> list[str]:
    """The warnings of a job's own sharpening (summary "sharpened": a refinement's sharpen_in_job - one dict, or one
    per class keyed by class number), which is not fatal and so stays inside that key: a failure ("error") and each
    warning of the sharpening, said once on the Checks card as the job's (dash.js sharpenWarns, the same words)."""
    sh = summ.get("sharpened")
    if not isinstance(sh, dict) or not sh:
        return []
    parts = [("", sh)] if ("error" in sh or "warnings" in sh or "resolution_a" in sh) else \
        [(f" of class {k}", v) for k, v in sh.items() if isinstance(v, dict)]
    out = []
    for who, d in parts:
        if d.get("error"):
            out.append(f"sharpening{who} did not finish (see the run log for what was written): {d['error']}")
        out += [f"sharpened map{who}: {w}" for w in d.get("warnings") or () if isinstance(w, str)]
    return out


def checks(job, summ: dict) -> list[dict]:
    """What the job page's Checks card shows, most serious first (dash.js checkItems): the half-set record
    (kind good / info / bad), every warning (caution), every note (info: notes.NOTE, a check that could not decide), the
    Nyquist note (caution) and a purged job's note. Each: dict(kind, source: validation / warning / note / nyquist /
    purged / review, text[, record: the validation dict]). A result that needs review (review.py) first: one item per
    reason (kind bad), with accepted when the user chose to use it anyway."""
    out = []
    rv = summ.get("review") if isinstance(summ.get("review"), dict) else None
    if rv and rv.get("needs_review"):
        from .review import accepted
        acc = accepted(job, summ)
        out += [dict(kind="bad", source="review", text=r.get("text") or "", code=r.get("code"), accepted=acc)
                for r in rv.get("reasons") or ()]
    v = summ.get("validation") if isinstance(summ.get("validation"), dict) else None
    if v and v.get("status") in VALWORD:
        kind = "bad" if v["status"] == "compromised" else "good" if v["status"] == "verified" else "info"
        out.append(dict(kind=kind, source="validation", text=_status_text(v), record=v))
    else:
        sc = summ.get("validation_scope") if isinstance(summ.get("validation_scope"), dict) else None
        if sc and sc.get("assessed") is False:
            out.append(dict(kind="info", source="validation", record=sc,
                            text=f"Half-set separation not assessed. {sc.get('summary') or ''}".strip()))
        elif half_record_type(job.type):
            out.append(dict(kind="info", source="validation", record=None,
                            text="Half-set record unavailable for this job: no half-set record was saved with this "
                                 "result; its independence has not been assessed."))
    nyq = nyquist_note(summ)
    from .notes import NOTE, is_note
    for w in list(summ.get("warnings") or ()) + sharpening_warnings(summ):
        w = str(w)
        if nyq and re.search(r"1\.1 x Nyquist|limited by the pixel size", w):
            continue
        if is_note(w):                               # a check that could not decide: a note, as on the page
            out.append(dict(kind="info", source="note", text=w[len(NOTE):]))
            continue
        out.append(dict(kind="caution", source="warning", text=w))
    if nyq:
        out.append(dict(kind="caution", source="nyquist", text=nyq))
    if (job.params or {}).get("purged"):
        what = "particle stacks" if job.type == "Extract" else "micrographs"
        out.append(dict(kind="caution", source="purged", text=f"This job's {what} were deleted to free disk space "
                        f"(purged): they cannot be shown or used until rebuilt. Its statistics and tables are kept."))
    return sorted(out, key=lambda c: _RANK[c["kind"]])


# ------------------------------------------------------------------------------------------- JSON-safe pages (MCP)
def plain_value(o, max_items: int | None = None):
    """numpy / pandas -> JSON-safe Python (NaN / inf -> None); arrays longer than max_items cut (callers page them)."""
    if isinstance(o, pd.DataFrame):
        return _records(o)
    if isinstance(o, pd.Series):
        o = o.to_numpy()
    if isinstance(o, np.ndarray):
        if o.dtype.kind in "fc":
            o = np.round(o.astype(float), 6) if o.dtype.kind == "f" else o
        lst = o.tolist() if max_items is None or o.size <= max_items else o.ravel()[:max_items].tolist()
        return plain_value(lst)
    if isinstance(o, dict):
        return {str(k): plain_value(v, max_items) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain_value(v, max_items) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return round(f, 6) if math.isfinite(f) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    if hasattr(o, "to_dict") and callable(o.to_dict):
        try:
            return plain_value(o.to_dict(), max_items)
        except Exception:                            # noqa: BLE001 - fall back to its text
            pass
    return str(o)


def _records(df: pd.DataFrame) -> list[dict]:
    return [plain_value(r) for r in df.to_dict(orient="records")]


def _size(o) -> int:
    """Characters of o as JSON with json.dumps' default separators (", ", ": "): an upper bound of the compact form."""
    return len(json.dumps(o, default=str))


DESCRIBE_MAX = 1_000_000                             # describe(): statistics from at most this many values


def describe(o) -> dict:
    """A one-line description of a value: its type and size (what page() says of a key it does not expand)."""
    if isinstance(o, pd.DataFrame):
        return dict(type="table", rows=len(o), columns=list(map(str, o.columns))[:40])
    if isinstance(o, np.ndarray):
        d = dict(type="array", shape=list(o.shape), dtype=str(o.dtype))
        if o.size and o.dtype.kind in "fiub":
            f = o.reshape(-1)
            if f.size > DESCRIBE_MAX:                    # (a strided sample of a large array: no full float copy)
                f = f[:: -(-f.size // DESCRIBE_MAX)]
                d["stats_from"] = int(f.size)
            if f.dtype.kind == "f":
                f = f[np.isfinite(f)]
            if f.size:
                d.update(min=round(float(f.min()), 6), max=round(float(f.max()), 6),
                         mean=round(float(f.mean(dtype=np.float64)), 6), std=round(float(f.std(dtype=np.float64)), 6))
        return d
    if isinstance(o, dict):
        return dict(type="dict", keys=len(o))
    if isinstance(o, (list, tuple)):
        return dict(type="list", items=len(o))
    if isinstance(o, str):
        return dict(type="text", chars=len(o))
    return dict(type=type(o).__name__, value=plain_value(o))


def at_key(o, key: str):
    """o[key] with key a "/"-separated path through dicts (keys), lists (indices), tables (a column or "a,b,c"
    columns) and npz dicts; "" = o itself."""
    for part in [k for k in str(key or "").split("/") if k != ""]:
        if isinstance(o, pd.DataFrame):
            cols = [c.strip() for c in part.split(",")]
            missing = [c for c in cols if c not in o.columns]
            if missing:
                raise KeyError(f"no column {missing[0]!r} (columns: {', '.join(map(str, o.columns))})")
            o = o[cols]
        elif isinstance(o, dict):
            if part not in o:
                raise KeyError(f"no key {part!r} (keys: {', '.join(map(str, list(o)[:60]))})")
            o = o[part]
        elif isinstance(o, (list, tuple, np.ndarray)):
            o = o[int(part)]
        else:
            raise KeyError(f"cannot index {type(o).__name__} with {part!r}")
    return o


def page(o, key: str = "", offset: int = 0, limit: int = 100, max_chars: int = 40000) -> dict:
    """o (or o at key) as a JSON-safe dict of at most ~max_chars: a table's rows offset..offset+limit (records),
    an array's rows (the array as (rows, last axis)), a list's items, a text's characters; a dict whole when it fits,
    else its keys described (ask for one with key). "next_offset" is set while more remains."""
    o = at_key(o, key)
    offset, limit = max(0, int(offset)), max(1, int(limit))
    out = dict(key=key or "")
    if isinstance(o, pd.Series):
        o = o.to_frame()
    if isinstance(o, pd.DataFrame):
        out.update(kind="table", rows=len(o), columns=list(map(str, o.columns)),
                   dtypes={str(c): str(t) for c, t in o.dtypes.items()}, offset=offset)
        recs = _fit(lambda a, b: _records(o.iloc[a:b]), offset, min(len(o), offset + limit), max_chars - _size(out) - 64)
        out["records"] = recs
        if offset + len(recs) < len(o):
            out["next_offset"] = offset + len(recs)
        return out
    if isinstance(o, np.ndarray):
        out.update(kind="array", **{k: v for k, v in describe(o).items() if k != "type"})
        if o.ndim == 0:
            out["value"] = plain_value(o.item())
            return out
        rows = o.reshape(-1, o.shape[-1]) if o.ndim > 1 else o.reshape(-1, 1)
        out.update(row_shape=[int(rows.shape[0]), int(rows.shape[1])], offset=offset,
                   note="rows of the array reshaped to (-1, last axis)" if o.ndim > 2 else "")
        vals = _fit(lambda a, b: plain_value(rows[a:b] if o.ndim > 1 else rows[a:b, 0]), offset,
                    min(len(rows), offset + limit), max_chars - _size(out) - 64)
        out["values"] = vals
        if offset + len(vals) < len(rows):
            out["next_offset"] = offset + len(vals)
        return out
    if isinstance(o, (list, tuple)):
        out.update(kind="list", items=len(o), offset=offset)
        vals = _fit(lambda a, b: plain_value(list(o[a:b])), offset, min(len(o), offset + limit),
                    max_chars - _size(out) - 64)
        out["values"] = vals
        if offset + len(vals) < len(o):
            out["next_offset"] = offset + len(vals)
        return out
    if isinstance(o, str):
        n = max(1, max_chars - 200)
        out.update(kind="text", chars=len(o), offset=offset, text=o[offset:offset + n])
        if offset + n < len(o):
            out["next_offset"] = offset + n
        return out
    if isinstance(o, dict):
        v = plain_value(o) if _bound(o, max_chars) <= max_chars else None
        if v is not None and _size(v) <= max_chars:
            out.update(kind="dict", value=v)
            return out
        small, large = {}, {}
        for k, x in o.items():
            pv = plain_value(x) if _bound(x, 300) <= 300 else None
            if pv is not None and _size(pv) <= 300:
                small[str(k)] = pv
            else:
                large[str(k)] = describe(x)
        out.update(kind="dict", value=small, large=large,
                   note="too large to send whole: the keys under 'large' are described; pass key='<name>' to read one")
        while _size(out) > max_chars and small:      # still too large: describe the small ones too
            k = next(iter(small))
            large[k] = describe(o[k] if k in o else small[k])
            del small[k]
        return out
    out.update(kind="value", value=plain_value(o))
    return out


def _bound(o, limit: int) -> int:
    """A lower bound of o's JSON length, counted only until it passes limit (no large conversion to find out that a
    value is too large: an npz of millions of numbers, a long list)."""
    if isinstance(o, (np.ndarray, pd.DataFrame, pd.Series)):
        return 2 * int(o.size) + 2
    if isinstance(o, str):
        return len(o) + 2
    if isinstance(o, dict):
        n = 2
        for k, v in o.items():
            n += len(str(k)) + 4 + _bound(v, limit - n)
            if n > limit:
                break
        return n
    if isinstance(o, (list, tuple)):
        n = 2
        for v in o:
            n += 2 + _bound(v, limit - n)
            if n > limit:
                break
        return n
    return 4


def _fit(get, a: int, b: int, budget: int) -> list:
    """get(a, b') for the largest b' <= b whose JSON fits budget (at least one item)."""
    if b <= a:
        return []
    vals = get(a, b)
    if _size(vals) <= budget or b - a == 1:
        return vals
    lo, hi = a + 1, b
    while lo < hi:                                   # binary search on the end
        mid = (lo + hi + 1) // 2
        if _size(get(a, mid)) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return get(a, lo)


def thin_figure(fd: dict, max_points: int = 2000) -> dict:
    """figure_data with every series cut to at most max_points (every k-th point; thinned_from says how many there
    were) and images' values left out (their shape stays): what an MCP reply carries."""
    out = dict(fd, panels=[])
    for p in fd["panels"]:
        if p.get("picture"):
            out["panels"].append(p)
            continue
        q = dict(p, series=[], images=[dict({k: v for k, v in im.items() if k != "z"}, has_values=im.get("z") is not None)
                                       for im in p.get("images", ())])
        for s in p["series"]:
            n = len(s["x"])
            s = dict(s)
            if n > max_points:
                k = int(math.ceil(n / max_points))
                for a in ("x", "y", "value", "width", "bottom", "height"):
                    if a in s and isinstance(s[a], np.ndarray) and len(s[a]) == n:
                        s[a] = s[a][::k]
                s["thinned_from"] = n
            q["series"].append(s)
        out["panels"].append(q)
    return out


def bin_image(img: np.ndarray, bin_to: int = 1024) -> tuple[np.ndarray, int]:
    """img binned by the smallest integer factor that brings its longer side to <= bin_to (block means); (img, f)."""
    img = np.asarray(img, np.float32)
    f = 1 if not bin_to else max(1, int(math.ceil(max(img.shape) / float(bin_to))))
    if f == 1:
        return img, 1
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    return img[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3)), f


def micrograph_png(img: np.ndarray, apix: float, picks=None, diameter_a: float | None = None, lowpass_a: float = 20.0,
                   rejected: bool = False, px: int = 1024) -> bytes:
    """A picture of a micrograph (low-passed to lowpass_a, contrast 1-99 %) with its picks as circles (kept: green;
    rejected=True also the rejected candidates, red). picks: x_a / y_a in Å from the corner (keep optional)."""
    import io
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter
    a = np.asarray(img, np.float32)
    if lowpass_a and lowpass_a > 2 * apix:
        a = gaussian_filter(a, sigma=0.19 * lowpass_a / apix)          # (a Gaussian's 1/e^2 cut near lowpass_a)
    lo, hi = np.percentile(a, [1, 99])
    g = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    im = Image.fromarray((g * 255).astype(np.uint8)).convert("RGB")
    s = 1.0
    if px and max(im.size) > px:
        s = px / max(im.size)
        im = im.resize((max(1, int(im.size[0] * s)), max(1, int(im.size[1] * s))), Image.LANCZOS)
    if picks is not None and len(picks):
        d = ImageDraw.Draw(im)
        r = 0.5 * (diameter_a or 30 * apix) / apix * s
        keep = np.asarray(picks["keep"], bool) if "keep" in picks else np.ones(len(picks), bool)
        for x, y, k in zip(np.asarray(picks["x_a"], float) / apix * s, np.asarray(picks["y_a"], float) / apix * s, keep):
            if k or rejected:
                d.ellipse([x - r, y - r, x + r, y + r], outline=(60, 220, 90) if k else (230, 60, 60), width=2)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def atoms(model) -> pd.DataFrame:
    """An atomic model (modelval.Model) as one row per atom: chain, resseq, resname, name, element, x, y, z (Å), b,
    occ, het."""
    xyz = np.asarray(model.xyz, float).reshape(-1, 3)
    return pd.DataFrame(dict(chain=model.chain, resseq=model.resseq, resname=model.resname, name=model.name,
                             element=model.element, x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], b=model.b, occ=model.occ,
                             het=model.het))


def as_data(o):
    """What page() can send: a map read as (array, apix) -> dict(apix, data); an atomic model -> its atoms table."""
    if isinstance(o, tuple) and len(o) == 2 and isinstance(o[0], np.ndarray) and np.isscalar(o[1]):
        return dict(apix=float(o[1]), data=o[0])
    if hasattr(o, "xyz") and hasattr(o, "resseq") and hasattr(o, "chain"):
        return atoms(o)
    return o

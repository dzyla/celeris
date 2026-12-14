# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-residue attributes of a Studio scene's models, for colouring and sizing by value (web/studioattr.js; docs/studio.md
"Colour and size by attribute").

    rows = parse(text, filename)          # an attribute file -> {name, recipient, rows [[object | None, chain, number,
                                          #  value]], notes}; ValueError with the lines at fault
    attach(prj, sp, out, mpaths, models)  # resolve's answer gets `attributes` {defs, values, of} and `comparisons`

Attributes, each a value per residue of the joined trace (None where a residue has none):
- the model's: bfactor (mean B of the residue's heavy atoms), occupancy; plddt - the B column of a prediction (an
  AlphaFold DB file, a ModelCIF file with pLDDT, or a model with AlphaFold / ColabFold / Boltz confidence files beside
  it), on 0 .. 100 (a file on 0 .. 1 scaled), in the AlphaFold palette; pae_domain - domains of the predicted aligned
  error (fragments.pae_domains: Oeffner et al. 2022's graph clustering) when the model's PAE file is beside it;
- Celeris's: q, cc (a validation job's report), localres (the local-resolution map of a map in the scene, sampled at
  each residue's C-alpha / P: A);
- an alignment's (studio_align): deviation (A, after the drawn superposition), lddt (lDDT-CA), domain (flexible fits);
- a file's (spec `attributes`: [{name, object, rows}], parsed here; CSV chain, residue, value or a ChimeraX defattr-like
  file).
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import threading
from collections import OrderedDict

import numpy as np
from . import pathmap

MAX_ROWS = 200_000
MAX_FILE_BYTES = 20_000_000
MAX_ATTRIBUTES = 16
NAME = re.compile(r"^[A-Za-z_][\w.-]{0,39}$")
# attributes a scene computes itself (a file's attribute may not take these names)
BUILTIN = ("bfactor", "occupancy", "plddt", "pae_domain", "q", "cc", "localres", "deviation", "lddt", "domain")
DEFS = {
    "bfactor": dict(title="B-factor", unit="Å²", kind="continuous", palette="bfactor", source="model"),
    "occupancy": dict(title="Occupancy", unit="", kind="continuous", palette="viridis", range=[0.0, 1.0], source="model"),
    "plddt": dict(title="pLDDT", unit="", kind="continuous", palette="alphafold", range=[0.0, 100.0], source="model"),
    "pae_domain": dict(title="PAE domain", unit="", kind="categorical", palette="domains", source="model"),
    "q": dict(title="Q-score", unit="", kind="continuous", palette="q", range=[0.1, 0.8], source="celeris"),
    "cc": dict(title="CC", unit="", kind="continuous", palette="q", range=[0.2, 0.9], source="celeris"),
    "localres": dict(title="Local resolution", unit="Å", kind="continuous", palette="localres", source="celeris"),
    "deviation": dict(title="Cα deviation", unit="Å", kind="continuous", palette="deviation", source="alignment"),
    "lddt": dict(title="lDDT-Cα", unit="", kind="continuous", palette="q", range=[0.0, 1.0], source="alignment"),
    "domain": dict(title="Rigid domain", unit="", kind="categorical", palette="domains", source="alignment"),
}
PLDDT_BINS = [(90.0, "#0053D6", "Very high (≥ 90)"), (70.0, "#65CBF3", "Confident (70 – 90)"),
              (50.0, "#FFDB13", "Low (50 – 70)"), (-math.inf, "#FF7D45", "Very low (< 50)")]     # the AlphaFold DB's
PREDICTORS = re.compile(rb"alphafold|colabfold|esmfold|openfold|boltz|chai-1|rosettafold", re.I)
_lock = threading.Lock()
_memo: OrderedDict = OrderedDict()


def _memo_get(key, make, n=16):
    with _lock:
        if key in _memo:
            _memo.move_to_end(key)
            return _memo[key]
    v = make()
    with _lock:
        _memo[key] = v
        while len(_memo) > n:
            _memo.popitem(last=False)
    return v


def plddt_colour(v: float) -> str:
    """The AlphaFold DB's colour of a pLDDT (0 .. 100): >= 90 dark blue, 70 - 90 light blue, 50 - 70 yellow, < 50 orange."""
    for lo, c, _ in PLDDT_BINS:
        if v >= lo:
            return c
    return PLDDT_BINS[-1][1]


# ---------------------------------------------------------------------------------------------- attribute files
_SPEC = re.compile(r"^(?:#(\d+))?(?:/([A-Za-z0-9]{1,4}))?:(-?\d+[A-Za-z]?)(?:-(-?\d+[A-Za-z]?))?(?:@([\w'*\"]{1,6}))?$")


def _num(s: str, where: str, errs: list):
    try:
        v = float(str(s).strip())
    except ValueError:
        errs.append(f"{where}: '{s}' is not a number")
        return None
    if not math.isfinite(v):
        errs.append(f"{where}: '{s}' is not a finite number")
        return None
    return v


def _fail(errs: list, what: str):
    more = f" (and {len(errs) - 6} more)" if len(errs) > 6 else ""
    raise ValueError(f"{what}: " + "; ".join(errs[:6]) + more)


def parse(text: str, filename: str = "", name: str = "") -> dict:
    """An attribute file -> {name, recipient: residues, rows: [[object | None (0-based), chain, number, value]], notes}.
    CSV / TSV: chain, residue, value (a header row optional; an optional model column: 1, #1); a defattr-like file:
    'attribute: NAME', 'recipient: residues | atoms', data lines '<TAB>[#N]/A:12[-20][@CA]<TAB>value' (atoms: the mean
    per residue). Refused (ValueError) with the lines at fault; blank lines and lines starting with '#' (CSV) or ';'
    are skipped."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the attribute file is empty")
    if len(text.encode("utf-8", "replace")) > MAX_FILE_BYTES:
        raise ValueError(f"the attribute file is larger than {MAX_FILE_BYTES // 1_000_000} MB")
    low = filename.lower()
    lines = text.splitlines()
    head = [ln.strip().lower() for ln in lines[:20]]
    defattr = low.endswith(".defattr") or any(h.startswith(("attribute:", "recipient:", "match mode:")) for h in head)
    out = _parse_defattr(lines) if defattr else _parse_table(text, low)
    if name:
        out["name"] = name
    out["name"] = str(out.get("name") or os.path.splitext(os.path.basename(filename))[0] or "attribute").strip()
    out["name"] = re.sub(r"[^\w.-]", "_", out["name"])[:40] or "attribute"
    if not re.match(r"^[A-Za-z_]", out["name"]):
        out["name"] = "a_" + out["name"][:38]
    if out["name"].lower() in BUILTIN:
        out["notes"].append(f"'{out['name']}' is a built-in attribute's name: the file's is called {out['name']}_file")
        out["name"] = out["name"] + "_file"
    if not out["rows"]:
        raise ValueError("the attribute file has no data lines (chain, residue, value)")
    if len(out["rows"]) > MAX_ROWS:
        raise ValueError(f"the attribute file has {len(out['rows']):,} rows, more than {MAX_ROWS:,}")
    return out


def _parse_defattr(lines: list) -> dict:
    name, recipient, errs, acc, notes = "", "residues", [], OrderedDict(), []
    for n, raw in enumerate(lines, 1):
        if not raw.strip() or raw.lstrip().startswith(";"):
            continue
        if not raw[0].isspace():
            if raw.startswith("#"):
                continue
            k, sep, v = raw.partition(":")
            k = k.strip().lower()
            if not sep:
                errs.append(f"line {n}: '{raw.strip()[:40]}' is neither a 'key: value' line nor a data line (data lines "
                            "start with a tab)")
            elif k == "attribute":
                name = v.strip()
            elif k == "recipient":
                recipient = v.strip().lower()
                if recipient not in ("residues", "atoms"):
                    errs.append(f"line {n}: recipient {v.strip()!r}: residues or atoms (per-residue values are drawn)")
            elif k == "match mode":
                pass                                     # (every spec is matched as written)
            else:
                errs.append(f"line {n}: unknown header {k!r} (attribute, recipient, match mode)")
            continue
        parts = raw.strip().split("\t") if "\t" in raw.strip() else raw.split()
        if len(parts) != 2:
            errs.append(f"line {n}: '<tab>spec<tab>value' expected, got '{raw.strip()[:40]}'")
            continue
        m = _SPEC.match(parts[0].strip())
        if not m:
            errs.append(f"line {n}: '{parts[0].strip()[:30]}' is not a residue (/A:12, #1/A:12, /A:10-20, /A:12@CA)")
            continue
        v = _num(parts[1], f"line {n}", errs)
        if v is None:
            continue
        obj = int(m.group(1)) - 1 if m.group(1) else None
        if obj is not None and obj < 0:
            errs.append(f"line {n}: model numbers start at #1")
            continue
        for num in _range(m.group(3), m.group(4), n, errs):
            acc.setdefault((obj, m.group(2) or "", num), []).append(v)
    if errs:
        _fail(errs, "the attribute file")
    rows = [[k[0], k[1], k[2], float(np.mean(v))] for k, v in acc.items()]
    if recipient == "atoms":
        notes.append("recipient atoms: each residue takes the mean of its atoms' values")
    elif any(len(v) > 1 for v in acc.values()):
        notes.append("a residue listed more than once takes the mean of its values")
    return dict(name=name, recipient="residues", rows=rows, notes=notes)


def _range(a: str, b: str | None, n: int, errs: list) -> list:
    if not b:
        return [a]
    try:
        lo, hi = int(re.sub(r"[A-Za-z]$", "", a)), int(re.sub(r"[A-Za-z]$", "", b))
    except ValueError:
        errs.append(f"line {n}: the range {a}-{b} is not two residue numbers")
        return []
    if hi < lo or hi - lo > 100_000:
        errs.append(f"line {n}: the range {a}-{b} runs backwards or over 100000 residues")
        return []
    return [str(k) for k in range(lo, hi + 1)]


def _parse_table(text: str, low: str) -> dict:
    sample = "\n".join(text.splitlines()[:20])
    delim = "\t" if "\t" in sample else ";" if sample.count(";") > sample.count(",") else "," if "," in sample else None
    rows_in = (list(csv.reader(io.StringIO(text), delimiter=delim)) if delim else [ln.split() for ln in text.splitlines()])
    errs, rows, name, cols, notes = [], [], "", None, []
    seen = {}
    for n, r in enumerate(rows_in, 1):
        r = [c.strip() for c in r]
        if not any(r) or r[0].startswith(("#", ";")) and not re.match(r"^#\d+$", r[0]):
            continue
        if cols is None:
            hdr = [c.lower() for c in r]
            if "chain" in hdr and any(h in hdr for h in ("residue", "resnum", "resseq", "number", "res")):
                ci = hdr.index("chain")
                ri = next(hdr.index(h) for h in ("residue", "resnum", "resseq", "number", "res") if h in hdr)
                mi = next((hdr.index(h) for h in ("model", "object") if h in hdr), None)
                vi = next((i for i, h in enumerate(hdr) if i not in (ci, ri, mi)), None)
                if vi is None:
                    errs.append(f"line {n}: the header names no value column")
                    break
                cols, name = (mi, ci, ri, vi), r[vi]
                continue
            cols = (0, 1, 2, 3) if len(r) == 4 else (None, 0, 1, 2)
        mi, ci, ri, vi = cols
        need = max(i for i in cols if i is not None) + 1
        if len(r) < need:
            errs.append(f"line {n}: {need} columns expected ({'model, ' if mi is not None else ''}chain, residue, value), "
                        f"got {len(r)}")
            continue
        obj = None
        if mi is not None and r[mi]:
            mm = re.fullmatch(r"#?(\d+)", r[mi])
            if not mm or int(mm.group(1)) < 1:
                errs.append(f"line {n}: model '{r[mi]}' is not a model number (1, #1)")
                continue
            obj = int(mm.group(1)) - 1
        ch, num = r[ci], r[ri]
        if not re.fullmatch(r"[A-Za-z0-9]{0,4}", ch):
            errs.append(f"line {n}: chain '{ch}' is not a chain id")
            continue
        if not re.fullmatch(r"-?\d+[A-Za-z]?", num):
            errs.append(f"line {n}: residue '{num}' is not a residue number (12, 12A)")
            continue
        v = _num(r[vi], f"line {n}", errs)
        if v is None:
            continue
        k = (obj, ch, num)
        if k in seen:
            errs.append(f"line {n}: {ch}:{num} is listed again (line {seen[k]})")
            continue
        seen[k] = n
        rows.append([obj, ch, num, v])
    if errs:
        _fail(errs, "the attribute file")
    return dict(name=name if name and name.lower() not in ("value", "values") else "", recipient="residues", rows=rows,
                notes=notes)


PALETTES = ("alphafold", "bfactor", "q", "deviation", "localres", "viridis", "cividis", "magma", "bluered", "redblue",
            "rainbow", "grey", "domains")                    # web/studioattr.js PALETTES
SIZE_TARGETS = ("atoms", "cartoon")


def check_object(v: dict, o: dict, where: str, errs: list) -> None:
    """A model object's version-7 keys into o: transform (studio_align.check_transform), attribute (the name colour by
    attribute uses), palette, size_by {attribute, range [lo, hi] (its values), scale [smallest, largest] (times the
    style's own size, 0.1 .. 6), target atoms | cartoon}. Each only when given."""
    from .studio_align import check_transform
    if v.get("transform") is not None:
        t = check_transform(v["transform"], f"{where}.transform", errs)
        if t is not None:
            o["transform"] = t
    a = v.get("attribute")
    if a not in (None, ""):
        if not isinstance(a, str) or not NAME.match(a):
            errs.append(f"{where}.attribute: {a!r} is not an attribute's name")
        else:
            o["attribute"] = a
    if o.get("color_by") == "attribute" and not o.get("attribute"):
        errs.append(f"{where}: color_by attribute needs an attribute (bfactor, plddt, deviation, a file's ...)")
    p = v.get("palette")
    if p not in (None, ""):
        if p not in PALETTES:
            errs.append(f"{where}.palette: one of {', '.join(PALETTES)}, got {p!r}")
        else:
            o["palette"] = p
    s = v.get("size_by")
    if s not in (None, {}):
        if not isinstance(s, dict) or set(s) - {"attribute", "range", "scale", "target"} or not s.get("attribute"):
            errs.append(f"{where}.size_by: {{attribute, range, scale, target}} expected, got {s!r:.80}")
            return
        if not isinstance(s["attribute"], str) or not NAME.match(s["attribute"]):
            errs.append(f"{where}.size_by.attribute: {s['attribute']!r} is not an attribute's name")
            return
        out = dict(attribute=s["attribute"], target=s.get("target") or "atoms")
        if out["target"] not in SIZE_TARGETS:
            errs.append(f"{where}.size_by.target: atoms or cartoon, got {s.get('target')!r}")
            return
        for k, lo, hi in (("range", -1e9, 1e9), ("scale", 0.1, 6.0)):
            x = s.get(k)
            if x is None:
                continue
            if (not isinstance(x, (list, tuple)) or len(x) != 2 or any(isinstance(y, bool) or not isinstance(y, (int, float))
                                                                        or not math.isfinite(y) or not lo <= y <= hi
                                                                        for y in x)):
                errs.append(f"{where}.size_by.{k}: two numbers{'' if k == 'range' else ' in 0.1 .. 6'}, got {x!r:.60}")
                return
            if k == "range" and x[0] == x[1]:
                errs.append(f"{where}.size_by.range: the two ends are equal ({x[0]})")
                return
            out[k] = [float(y) for y in x]
        o["size_by"] = out


def check_attributes(v, n_objects: int, errs: list) -> list:
    """spec attributes: [{name, object (index or None: each row's own model, else every model), rows, notes}] (as
    parse() made them)."""
    if v in (None, []):
        return []
    if not isinstance(v, list):
        errs.append(f"attributes: a list expected, got {v!r:.60}")
        return []
    out, names = [], set()
    total = 0
    for k, e in enumerate(v[:MAX_ATTRIBUTES]):
        w = f"attributes[{k}]"
        if not isinstance(e, dict) or set(e) - {"name", "object", "rows", "notes", "file"} or "rows" not in e:
            errs.append(f"{w}: {{name, object, rows}} expected")
            continue
        nm = str(e.get("name") or "")
        if not NAME.match(nm) or nm.lower() in BUILTIN:
            errs.append(f"{w}.name: {nm!r} (letters, digits, '_', '.', '-'; not a built-in attribute's name)")
            continue
        if nm in names:
            errs.append(f"{w}.name: {nm!r} is given twice")
            continue
        obj = e.get("object")
        if obj is not None and (isinstance(obj, bool) or not isinstance(obj, int) or obj < 0):
            errs.append(f"{w}.object: an object number (0-based) or null")
            continue
        if obj is not None and obj >= n_objects:
            continue                                     # (its object closed since)
        rows = e.get("rows")
        if not isinstance(rows, list) or not rows:
            errs.append(f"{w}.rows: [[object, chain, residue, value], ...] expected")
            continue
        total += len(rows)
        if total > MAX_ROWS:
            errs.append(f"attributes: more than {MAX_ROWS:,} rows in all")
            break
        good = []
        for r in rows:
            if (not isinstance(r, (list, tuple)) or len(r) != 4 or not (r[0] is None or (isinstance(r[0], int) and r[0] >= 0))
                    or not isinstance(r[1], str) or not re.fullmatch(r"[A-Za-z0-9]{0,4}", r[1])
                    or not isinstance(r[2], str) or not re.fullmatch(r"-?\d+[A-Za-z]?", r[2])
                    or isinstance(r[3], bool) or not isinstance(r[3], (int, float)) or not math.isfinite(r[3])):
                errs.append(f"{w}.rows: [object | null, chain, residue, value] expected, got {r!r:.60}")
                good = None
                break
            good.append([r[0], r[1], r[2], float(r[3])])
        if good is None:
            continue
        names.add(nm)
        o = dict(name=nm, object=obj, rows=good)
        if e.get("file"):
            o["file"] = str(e["file"])[:120]
        out.append(o)
    if len(v) > MAX_ATTRIBUTES:
        errs.append(f"attributes: at most {MAX_ATTRIBUTES}, got {len(v)}")
    return out


# ---------------------------------------------------------------------------------------------- predictions
def _stamp(p):
    st = os.stat(p)
    return os.path.abspath(p), st.st_mtime_ns, st.st_size


def predicted(path: str) -> bool:
    """A predicted model (its B column pLDDT): an AlphaFold DB file name, a ModelCIF file with local pLDDT
    (_ma_qa_metric), a predictor named in its header, or confidence files beside it."""
    def make():
        base = os.path.basename(path).lower()
        if re.match(r"af-[a-z0-9]{6,10}-f\d+", base):
            return True
        try:
            with open(path, "rb") as fh:
                head = fh.read(65536)
                if PREDICTORS.search(head) or b"_ma_qa_metric" in head:
                    return True
                if path.lower().endswith((".cif", ".mmcif")):          # (ModelCIF's categories may come last)
                    fh.seek(0)
                    for chunk in iter(lambda: fh.read(1 << 22), b""):
                        if b"_ma_qa_metric_local" in chunk:
                            return True
        except OSError:
            return False
        return bool(confidence_files(path))
    return _memo_get(("pred",) + _stamp(path), make, 64)


def confidence_files(path: str) -> list:
    """Confidence files beside a model: pdb_align.find_confidence_files when installed (AF2 / ColabFold, AF3, Boltz),
    and the PAE the Studio fetched for an AlphaFold DB entry (<stem>_pae.json)."""
    out = []
    try:
        from pdb_align import find_confidence_files
        out = list(find_confidence_files(path))
    except ImportError:
        stem = os.path.splitext(path)[0]
        out = [p for p in (stem + "_pae.json", stem + "_scores.json") if os.path.isfile(p)]
    return out


def pae_matrix(path: str):
    """The model's PAE (N x N, A) from its confidence files, else None."""
    files = confidence_files(path)
    if not files:
        return None

    def make():
        try:
            from pdb_align import load_confidence
            c = load_confidence(files)
            return None if c.pae is None else np.asarray(c.pae, np.float32)
        except ImportError:
            from .fragments import read_pae
            for f in files:
                try:
                    return read_pae(f)
                except (OSError, ValueError, KeyError):
                    continue
            return None
        except (OSError, ValueError, KeyError):
            return None
    return _memo_get(("pae",) + tuple(_stamp(f) for f in files), make, 8)


def fetch_pae(model_path: str, af: str, log=print) -> str | None:
    """An AlphaFold DB entry's PAE beside its model (<stem>_pae.json), once; None (and a log line) when there is none."""
    dst = os.path.splitext(model_path)[0] + "_pae.json"
    if os.path.isfile(dst):
        return dst
    from . import seqfind
    try:
        rec = seqfind.afdb_record(af)
        url = rec.get("paeDocUrl")
        if not url:
            return None
        data = seqfind._gunzip(seqfind.get_bytes(url))
        json.loads(data)
    except (OSError, ValueError, KeyError) as e:
        log(f"[studio] {af}: no PAE ({e})")
        return None
    with open(dst + ".part", "wb") as fh:
        fh.write(data)
    pathmap.replace(dst + ".part", dst)
    return dst


def pae_domains(path: str, n_res: int):
    """Domains (1-based) of the model's polymer residues in file order from its PAE, else None."""
    P = pae_matrix(path)
    if P is None or P.ndim != 2 or P.shape[0] != P.shape[1] or P.shape[0] != n_res:
        return None
    from . import fragments
    return _memo_get(("paedom", id(P), n_res), lambda: (fragments.pae_domains(P, np.arange(n_res)) + 1).tolist(), 8)


# ---------------------------------------------------------------------------------------------- the scene's values
def _local_res(prj, sp, out, models) -> dict:
    """{object: per-residue local resolution (A) at its C-alpha / P} from the first map of the scene with a
    local-resolution map (sampled trilinearly in the scene's frame)."""
    lr = next((e for e in out["objects"] if e["type"] == "map" and e.get("localres")), None)
    if lr is None:
        return {}
    from scipy import ndimage
    import mrcfile
    from . import studio
    from .modelval import _origin
    full = studio._in(prj, lr["localres"])
    if not full:
        return {}

    def grid():
        with mrcfile.open(full, permissive=True) as fh:
            v = np.asarray(fh.data, np.float32)
            apix = float(fh.voxel_size.x) or 1.0
        return v, apix, np.asarray(_origin(full, apix), float)
    vol, apix, origin = _memo_get(("lr",) + _stamp(full), grid, 2)
    res = {}
    for k, m in models.items():
        from . import modelgeom
        keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
        nm = np.asarray(m.name).astype(str)[keep]
        rr = modelgeom.residues(_sub(m, keep))
        xyz = np.asarray(m.xyz, float)[keep]
        vals = []
        for s, e in zip(rr["start"], rr["end"]):
            a = next((i for i in range(s, e) if nm[i].strip() in ("CA", "P")), None)
            if a is None:
                vals.append(None)
                continue
            p = (xyz[a] - origin) / apix
            if not all(-0.5 <= p[2 - i] <= vol.shape[i] - 0.5 for i in range(3)):
                vals.append(None)                       # (outside the map's grid: not measured there)
                continue
            z = ndimage.map_coordinates(vol, [[p[2]], [p[1]], [p[0]]], order=1, mode="nearest")[0]
            vals.append(round(float(z), 2) if np.isfinite(z) and z > 0 else None)
        res[k] = vals
    return res


def _sub(m, keep):
    from . import modelval as mv
    return mv.subset(m, keep)


def _per_res_model(m) -> dict:
    """occupancy (mean of the heavy atoms) and polymer index (protein / nucleic residues in file order) per residue
    of a model (the trace's residue order: modelgeom.residues of its heavy atoms)."""
    from . import modelgeom
    keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    sub = _sub(m, keep)
    rr = modelgeom.residues(sub)
    n = len(rr["key"])
    ar = rr["atom_res"]
    occ = np.bincount(ar, weights=np.asarray(sub.occ, float), minlength=n) / np.maximum(np.bincount(ar, minlength=n), 1)
    poly = np.isin(rr["kind"].astype(str), ("protein", "nucleic"))
    return dict(occ=np.round(occ, 3).tolist(), poly=poly, n_poly=int(poly.sum()))


def attach(prj, sp: dict, out: dict, mpaths: dict, models: dict, log=None) -> None:
    """resolve's answer (out: objects, trace, ranges) gets `attributes` {defs: {name: {title, unit, kind, palette,
    range, objects}}, values: {name: [per joined residue]}, of: [[names] per object]} and `comparisons` (studio_align:
    each comparison's metrics and the mobile's transform as drawn). models: object index -> its model as drawn (moved)."""
    from . import studio_align
    T = out.get("trace")
    warnings = out.setdefault("warnings", [])
    comps = studio_align.scene_comparisons(sp, mpaths, models, warnings, log=log)
    out["comparisons"] = comps
    out["attributes"] = dict(defs={}, values={}, of=[[] for _ in sp["objects"]])
    if T is None:
        return
    R = T["residues"]
    nres = len(R["key"])
    vals: dict = {}
    of = out["attributes"]["of"]

    def put(name, k, arr):
        rng = out["ranges"][k]
        if rng is None or arr is None:
            return
        v = vals.setdefault(name, [None] * nres)
        for i, x in enumerate(arr[:rng["n_res"]]):
            v[rng["res0"] + i] = x
        if name not in of[k]:
            of[k].append(name)

    def idx(k):                                          # (chain, number) -> joined residue index of object k
        rng = out["ranges"][k]
        return {(R["chain0"][r], str(R["num"][r]).strip()): r for r in range(rng["res0"], rng["res0"] + rng["n_res"])}

    for k, p in mpaths.items():
        rng = out["ranges"][k]
        if rng is None:
            continue
        b = R["b"][rng["res0"]:rng["res0"] + rng["n_res"]]
        put("bfactor", k, b)
        pm = _per_res_model(models[k])
        put("occupancy", k, pm["occ"])
        if predicted(p):
            bb = [x for x in b if x is not None]
            scale = 100.0 if bb and max(bb) <= 1.0 else 1.0
            put("plddt", k, [None if x is None else round(x * scale, 2) for x in b])
            try:
                dom = pae_domains(p, pm["n_poly"])
            except Exception as e:                      # noqa: BLE001 - an extra: never the scene's failure
                warnings.append(f"PAE domains: {e}")
                dom = None
            if dom is not None:
                it = iter(dom)
                put("pae_domain", k, [next(it) if pl else None for pl in pm["poly"]])
        for f in ("q", "cc"):
            if f in R:
                arr = R[f][rng["res0"]:rng["res0"] + rng["n_res"]]
                if any(x is not None for x in arr):
                    put(f, k, arr)
    try:
        for k, arr in _local_res(prj, sp, out, models).items():
            if any(x is not None for x in arr):
                put("localres", k, arr)
    except Exception as e:                              # noqa: BLE001 - an extra: never the scene's failure
        warnings.append(f"local resolution at the residues: {e}")
    for c in comps:                                      # the alignments' values, on both models (the last wins)
        r = c.get("result")
        if not r:
            continue
        full = studio_align._cache_lookup(c, mpaths, sp)
        if full is None:
            continue
        for side, k in (("ref", c["ref"]), ("mob", c["mob"])):
            ix, pr = idx(k), full["per_residue"][side]
            for name in ("deviation", "lddt", "domain"):
                if name not in pr:
                    continue
                v = vals.setdefault(name, [None] * nres)
                for key, x in zip(pr["keys"], pr[name]):
                    j = ix.get((key[0], str(key[1])))
                    if j is not None:
                        v[j] = x
                if name not in of[k]:
                    of[k].append(name)
    for e in sp.get("attributes") or []:                 # files
        ks = [e["object"]] if e["object"] is not None else [k for k in mpaths]
        index = {k: idx(k) for k in ks if out["ranges"][k] is not None}
        v = vals.setdefault(e["name"], [None] * nres)
        hit, hitk = 0, set()                             # (the models a row reached: only they list it)
        for o, ch, num, x in e["rows"]:
            for k in ([o] if (o is not None and e["object"] is None) else ks):
                j = index.get(k, {}).get((ch, num)) if k in index else None
                if j is None and not ch and k in index:          # (no chain: every chain's residue of that number)
                    for (c2, n2), j2 in index[k].items():
                        if n2 == num:
                            v[j2] = x
                            hit += 1
                            hitk.add(k)
                    continue
                if j is not None:
                    v[j] = x
                    hit += 1
                    hitk.add(k)
        for k in ks:
            if k in hitk and e["name"] not in of[k]:
                of[k].append(e["name"])
        if not hit:
            warnings.append(f"attribute {e['name']}: none of its {len(e['rows'])} residues is in the "
                            + (f"model #{e['object'] + 1}" if e["object"] is not None else "scene's models"))
    defs = {}
    for name, v in vals.items():
        d = dict(DEFS.get(name) or dict(title=name, unit="", kind="continuous", palette="viridis", source="file"))
        xs = [x for x in v if x is not None]
        if not xs:
            continue
        lo, hi = float(min(xs)), float(max(xs))
        d["min"], d["max"] = round(lo, 4), round(hi, 4)
        if d["kind"] == "categorical":
            d["categories"] = sorted({int(x) for x in xs})
        elif "range" not in d:
            q = np.percentile(xs, [5, 95]) if name in ("bfactor", "localres") else (
                [0.0, max(3.0, math.ceil(float(np.percentile(xs, 95))))] if name == "deviation" else [lo, hi])
            d["range"] = [round(float(q[0]), 3), round(float(q[1]), 3)]
            if d["range"][0] == d["range"][1]:
                d["range"] = [d["range"][0] - 1, d["range"][0] + 1]
        d["objects"] = [k for k, names in enumerate(of) if name in names]
        defs[name] = d
    for k in range(len(of)):
        of[k] = [n for n in of[k] if n in defs]
    out["attributes"] = dict(defs=defs, values={n: v for n, v in vals.items() if n in defs}, of=of)

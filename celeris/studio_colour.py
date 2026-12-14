# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Studio's colour model in a scene spec (web/studiocolour.js; docs/studio.md "Colours"): the checks viewspec.normalize
runs on its keys, and the user's colour themes (a file in the Celeris folder, CELERIS_CONFIG_DIR).

    coloring  the scene's colour settings: elements {table, carbon, colors}, waters {show, near, within, style, size,
              color}, ions {size, color}, residue_colors {RES: '#rrggbb'}, order (reverse | shuffle:N, the palette's),
              fade {select, object, amount, to}
    themes    {name: theme} saved with the scene (theme save NAME)
    objects[i] chain_colors (a model's own palette), palette_order, color_from (color_by distance: from these atoms)
    reps[i]   carbon '#rrggbb' (the carbons of the layer's residues), adjust {op: lighten | darken | desaturate |
              saturate, amount 0 .. 1}, color_from, color_range

Every key is new (absent = drawn as before): an older scene needs no migration (viewspec SPEC_VERSION unchanged).

    load_themes() -> {name: {saved, theme}}; save_theme(name, theme) (checked, temp + replace); delete_theme(name) -> bool
"""
from __future__ import annotations

import json
import os
import re
import tempfile
import threading
import time
from . import pathmap

ELEMENT_TABLES = ("studio", "cpk", "jmol", "soft")                    # studiocolour.js ELEMENT_TABLES
WATER_SHOW = ("layers", "all", "none", "near")
WATER_STYLES = ("spheres", "ball", "dots", "sticks")
ION_SIZES = ("default", "ionic", "vdw", "ball")
FADE_TO = ("background", "grey", "white", "desaturate")     # (desaturate: greyed and lightened - the interface's grey rest)
ADJUST_OPS = ("lighten", "darken", "desaturate", "saturate")
# the residue schemes studiocolour.js computes (viewspec OBJECT_COLORS / PART_COLORS take them)
RES_SCHEMES = ("restype", "clustal", "resname", "contact", "burial", "distance", "depth", "alternate")
# the palettes studiocolour.js adds to studioscene.js's (viewspec CHAIN_COLORS)
PALETTES = ("tol_light", "tol_vibrant", "named", "primary", "greys", "cellular", "magma", "plasma")
ELEMENT = re.compile(r"^[A-Za-z]{1,2}$")
RESNAME = re.compile(r"^[A-Za-z0-9]{1,3}$")
ORDER = re.compile(r"^(reverse|shuffle:\d{1,9})$")
THEME_NAME = re.compile(r"^[\w][\w .-]{0,39}$")
MAX_THEMES = 100
MAX_LAYERS = 200
_lock = threading.Lock()                       # (one save / delete at a time in this process)


def _hex(v, where, errs):
    from .viewspec import HEX
    if not HEX.match(str(v)):
        errs.append(f"{where}: {v!r} is not '#rrggbb'")
        return None
    return str(v).lower()


def _dict(v, where, allowed, errs):
    if not isinstance(v, dict) or set(v) - set(allowed):
        errs.append(f"{where}: {{{', '.join(sorted(allowed))}}} expected, got {v!r}")
        return None
    return v


def check_coloring(v, errs, fade=True) -> dict | None:
    """spec coloring -> its canonical form (defaults dropped; None when nothing is set)."""
    from .viewspec import _choice, _num, _select, _index
    if v in (None, {}):
        return None
    keys = ("elements", "waters", "ions", "residue_colors", "order") + (("fade",) if fade else ())
    if _dict(v, "coloring", keys, errs) is None:
        return None
    out = {}
    e = v.get("elements")
    if e not in (None, {}) and _dict(e, "coloring.elements", ("table", "carbon", "colors"), errs) is not None:
        x = {}
        t = _choice(e.get("table"), ELEMENT_TABLES, "coloring.elements.table", errs) if e.get("table") else None
        if t and t != "studio":
            x["table"] = t
        c = e.get("carbon")
        if c not in (None, "", "model"):
            if str(c).lower() == "element":
                x["carbon"] = "element"
            else:
                h = _hex(c, "coloring.elements.carbon", errs)
                if h:
                    x["carbon"] = h
        cols = e.get("colors") or {}
        if not isinstance(cols, dict) or len(cols) > 60:
            errs.append(f"coloring.elements.colors: {{element: '#rrggbb'}} (at most 60), got {cols!r}")
        else:
            cc = {}
            for k, h in cols.items():
                if not ELEMENT.match(str(k)):
                    errs.append(f"coloring.elements.colors: {k!r} is not an element symbol")
                    continue
                h = _hex(h, f"coloring.elements.colors.{k}", errs)
                if h:
                    cc[str(k).upper()] = h
            if cc:
                x["colors"] = dict(sorted(cc.items()))
        if x:
            out["elements"] = x
    w = v.get("waters")
    if w not in (None, {}) and _dict(w, "coloring.waters", ("show", "near", "within", "style", "size", "color"), errs) is not None:
        x = {}
        s = _choice(w.get("show"), WATER_SHOW, "coloring.waters.show", errs) if w.get("show") else None
        if s and s != "layers":
            x["show"] = s
        if s == "near":
            sel = _select(w.get("near") or "ligands", "coloring.waters.near", errs)
            d = _num(w.get("within", 5.0), "coloring.waters.within", errs, 0.5, 30.0)
            if sel is not None and d is not None:
                x["near"], x["within"] = sel, d
        elif w.get("near") is not None or w.get("within") is not None:
            errs.append("coloring.waters: near / within go with show 'near'")
        if w.get("style"):
            st = _choice(w["style"], WATER_STYLES, "coloring.waters.style", errs)
            if st:
                x["style"] = st
        if w.get("size") is not None:
            z = _num(w["size"], "coloring.waters.size", errs, 0.1, 4.0)
            if z is not None:
                x["size"] = z
        if w.get("color"):
            h = _hex(w["color"], "coloring.waters.color", errs)
            if h:
                x["color"] = h
        if x:
            out["waters"] = x
    i = v.get("ions")
    if i not in (None, {}) and _dict(i, "coloring.ions", ("size", "color"), errs) is not None:
        x = {}
        if i.get("size"):
            z = _choice(i["size"], ION_SIZES, "coloring.ions.size", errs)
            if z and z != "default":
                x["size"] = z
        if i.get("color"):
            h = _hex(i["color"], "coloring.ions.color", errs)
            if h:
                x["color"] = h
        if x:
            out["ions"] = x
    rc = v.get("residue_colors")
    if rc not in (None, {}):
        if not isinstance(rc, dict) or len(rc) > 200:
            errs.append(f"coloring.residue_colors: {{residue name: '#rrggbb'}} (at most 200), got {rc!r}")
        else:
            x = {}
            for k, h in rc.items():
                if not RESNAME.match(str(k)):
                    errs.append(f"coloring.residue_colors: {k!r} is not a residue name")
                    continue
                h = _hex(h, f"coloring.residue_colors.{k}", errs)
                if h:
                    x[str(k).upper()] = h
            if x:
                out["residue_colors"] = dict(sorted(x.items()))
    o = v.get("order")
    if o not in (None, ""):
        if not ORDER.match(str(o)):
            errs.append(f"coloring.order: reverse or shuffle:<seed>, got {o!r}")
        else:
            out["order"] = str(o)
    f = v.get("fade") if fade else None
    if f not in (None, {}) and _dict(f, "coloring.fade", ("select", "object", "amount", "to"), errs) is not None:
        sel = _select(f.get("select") or "", "coloring.fade.select", errs) if f.get("select") else None
        if not sel:
            errs.append("coloring.fade: select (what keeps its colours) is needed")
        a = _num(f.get("amount", 0.7), "coloring.fade.amount", errs, 0.0, 1.0)
        to = _choice(f.get("to") or "background", FADE_TO, "coloring.fade.to", errs)
        if sel and a is not None and to:
            x = {"select": sel, "amount": a, "to": to}
            if f.get("object") is not None:
                k = _index(f["object"], "coloring.fade.object", errs)
                if k is not None:
                    x["object"] = k
            out["fade"] = x
    return out or None


def check_object(v: dict, o: dict, where: str, errs: list) -> None:
    """A model object's own palette (chain_colors, palette_order) and color_from (color_by distance)."""
    from .viewspec import CHAIN_COLORS, _choice, _select
    if v.get("chain_colors"):
        c = _choice(v["chain_colors"], CHAIN_COLORS, f"{where}.chain_colors", errs)
        if c:
            o["chain_colors"] = c
    po = v.get("palette_order")
    if po not in (None, ""):
        if not ORDER.match(str(po)):
            errs.append(f"{where}.palette_order: reverse or shuffle:<seed>, got {po!r}")
        else:
            o["palette_order"] = str(po)
    if v.get("color_from"):
        s = _select(v["color_from"], f"{where}.color_from", errs)
        if s:
            o["color_from"] = s
    if o.get("color_by") == "distance" and not o.get("color_from"):
        errs.append(f"{where}: color_by distance needs color_from (the atoms to measure from)")


REP_KEYS = ("carbon", "adjust", "color_from", "color_range")


def check_rep(e: dict, o: dict, where: str, errs: list) -> None:
    """A layer's carbons, adjustment, distance source and range."""
    from .viewspec import _choice, _num, _select, _vec
    if e.get("carbon"):
        h = _hex(e["carbon"], f"{where}.carbon", errs)
        if h:
            o["carbon"] = h
    a = e.get("adjust")
    if a is not None:
        if _dict(a, f"{where}.adjust", ("op", "amount"), errs) is not None:
            op = _choice(a.get("op"), ADJUST_OPS, f"{where}.adjust.op", errs)
            x = _num(a.get("amount", 0.3), f"{where}.adjust.amount", errs, 0.0, 1.0)
            if op and x is not None:
                o["adjust"] = {"op": op, "amount": x}
    if e.get("color_from"):
        s = _select(e["color_from"], f"{where}.color_from", errs)
        if s:
            o["color_from"] = s
    if e.get("color_range") is not None:
        r = _vec(e["color_range"], 2, f"{where}.color_range", errs)
        if r is not None:
            if r[0] == r[1]:
                errs.append(f"{where}.color_range: the two ends are equal ({r[0]})")
            else:
                o["color_range"] = r
    if o.get("color_by") == "distance" and not o.get("color_from"):
        errs.append(f"{where}: color_by distance needs color_from (the atoms to measure from)")


def check_theme(t, where: str, errs: list) -> dict | None:
    """A colour theme (studiocolour.js themeOf): {version, chain_colors, coloring, models, layers}."""
    from .viewspec import CHAIN_COLORS, OBJECT_COLORS, PART_COLORS, _choice, _select, _vec
    if _dict(t, where, ("version", "chain_colors", "coloring", "models", "layers"), errs) is None:
        return None
    out = {"version": 1, "chain_colors": None, "coloring": None, "models": [], "layers": []}
    if t.get("chain_colors"):
        out["chain_colors"] = _choice(t["chain_colors"], CHAIN_COLORS, f"{where}.chain_colors", errs)
    out["coloring"] = check_coloring(t.get("coloring"), errs, fade=False)
    ms = t.get("models") or []
    if not isinstance(ms, list) or len(ms) > 32:
        errs.append(f"{where}.models: a list (at most 32), got {ms!r}")
        ms = []
    for j, m in enumerate(ms):
        w = f"{where}.models[{j}]"
        if _dict(m, w, ("color_by", "color", "chain_colors", "palette_order", "color_from", "color_range", "attribute", "palette"), errs) is None:
            continue
        x = {}
        if m.get("color_by"):
            c = _choice(m["color_by"], OBJECT_COLORS, f"{w}.color_by", errs)
            if c:
                x["color_by"] = c
        if m.get("color"):
            h = _hex(m["color"], f"{w}.color", errs)
            if h:
                x["color"] = h
        for k in ("attribute", "palette"):
            if m.get(k):
                x[k] = str(m[k])[:40]
        if m.get("color_range") is not None:
            r = _vec(m["color_range"], 2, f"{w}.color_range", errs)
            if r is not None and r[0] != r[1]:
                x["color_range"] = r
        check_object(m, x, w, errs)
        out["models"].append(x)
    ls = t.get("layers") or []
    if not isinstance(ls, list) or len(ls) > MAX_LAYERS:
        errs.append(f"{where}.layers: a list (at most {MAX_LAYERS}), got {type(ls).__name__}")
        ls = []
    for j, e in enumerate(ls):
        w = f"{where}.layers[{j}]"
        if _dict(e, w, ("select", "style", "color", "color_by", "name") + REP_KEYS, errs) is None or not e.get("select"):
            if isinstance(e, dict) and not e.get("select"):
                errs.append(f"{w}: select is needed")
            continue
        if e.get("style", "keep") != "keep":
            errs.append(f"{w}: a colour layer (style keep), got style {e.get('style')!r}")
            continue
        sel = _select(e["select"], f"{w}.select", errs)
        if not sel:
            continue
        x = {"select": sel, "style": "keep"}
        if e.get("color"):
            h = _hex(e["color"], f"{w}.color", errs)
            if h:
                x["color"] = h
        if e.get("color_by"):
            c = _choice(e["color_by"], PART_COLORS, f"{w}.color_by", errs)
            if c:
                x["color_by"] = c
        if e.get("name"):
            x["name"] = str(e["name"]).strip()[:60]
        check_rep(e, x, w, errs)
        out["layers"].append(x)
    return out


def check_themes(v, errs: list) -> dict:
    """spec themes {name: theme} (at most 20 in a scene)."""
    if v in (None, {}):
        return {}
    if not isinstance(v, dict) or len(v) > 20:
        errs.append(f"themes: {{name: theme}} (at most 20), got {type(v).__name__}")
        return {}
    out = {}
    for k, t in v.items():
        if not THEME_NAME.match(str(k)):
            errs.append(f"themes: {k!r} is not a theme's name (letters, digits, space, . - _; at most 40)")
            continue
        x = check_theme(t, f"themes[{k!r}]", errs)
        if x is not None:
            out[str(k)] = x
    return out


# ---------------------------------------------------------------------------------------------- the user's themes
def themes_path() -> str:
    base = os.environ.get("CELERIS_CONFIG_DIR") or os.path.join("~", ".config", "celeris")
    return os.path.join(os.path.expanduser(base), "studio-themes.json")


def load_themes() -> dict:
    """{name: {saved, theme}} from the user's themes file ({} when there is none or it cannot be read)."""
    try:
        with open(themes_path(), encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict):
        return {}
    out = {}
    for k, rec in (d.get("themes") or {}).items():
        errs: list = []
        t = check_theme((rec or {}).get("theme"), f"themes[{k!r}]", errs) if isinstance(rec, dict) else None
        if t is not None and not errs and THEME_NAME.match(str(k)):
            out[str(k)] = {"saved": rec.get("saved"), "theme": t}
    return out


def _raw() -> dict:
    """The themes file's entries as stored ({} when there is no file); ValueError when it is there but unreadable -
    a save must not replace a file it could not read."""
    p = themes_path()
    if not os.path.exists(p):
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            d = json.load(fh)
    except (OSError, ValueError) as e:
        raise ValueError(f"the themes file {os.path.basename(p)} cannot be read ({e}); it is left as it is") from e
    if not isinstance(d, dict) or not isinstance(d.get("themes", {}), dict):
        raise ValueError(f"the themes file {os.path.basename(p)} is not a themes file; it is left as it is")
    return dict(d.get("themes") or {})


def _write(themes: dict) -> None:
    p = themes_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".themes-", suffix=".part", dir=os.path.dirname(p))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"themes": themes}, fh, indent=1)
        pathmap.replace(tmp, p)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save_theme(name: str, theme) -> dict:
    """A theme kept under its name in the user's themes (ValueError: a bad name or theme, too many)."""
    name = str(name or "").strip()
    if not THEME_NAME.match(name):
        raise ValueError(f"{name!r} is not a theme's name (letters, digits, space, . - _; at most 40)")
    errs: list = []
    t = check_theme(theme, "theme", errs)
    if errs or t is None:
        raise ValueError("; ".join(errs) or "not a theme")
    with _lock:
        cur = _raw()                               # (entries kept as stored, the others' untouched)
        if name not in cur and len(cur) >= MAX_THEMES:
            raise ValueError(f"at most {MAX_THEMES} themes: delete one first")
        cur[name] = {"saved": time.strftime("%Y-%m-%d %H:%M:%S"), "theme": t}
        _write(cur)
        return {"name": name, "saved": cur[name]["saved"]}


def delete_theme(name: str) -> bool:
    with _lock:
        try:
            cur = _raw()
        except ValueError:
            return False
        if name not in cur:
            return False
        del cur[name]
        _write(cur)
        return True

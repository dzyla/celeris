# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical settings and records as jobs store them, read by other jobs.

Most jobs store one value per helical setting (Refine3D, Class3D, TomoRefine3D ...). HeteroRefine's helical classes
store one per class (jobs_hetero.HeteroRefineSettings: helical_rise_a, helical_twist_deg, helical_sym,
helical_outer_a; blanks dropped, one value standing for every class - jobs_hetero.hetero_helical) and its summary's
`helical` record holds the classes' refined values under `classes` (one dict per class). A job that reads another
job's helical settings or record goes through here: a list read as one number failed ("float() argument must be ...
not 'list'"), and a per-class record read as one has no rise.

No imports beyond the standard library: the dashboard, job inputs and Live read these.
"""
from __future__ import annotations

PER_CLASS = ("helical_rise_a", "helical_twist_deg", "helical_sym", "helical_outer_a")


def _blank(x) -> bool:
    return x is None or str(x).strip() == ""


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return v if v == v else 0.0


def entries(v) -> list:
    """The values of a setting as a list: one value -> [it], a list / tuple -> its non-blank entries (as
    hetero_helical reads them), blank -> []."""
    if isinstance(v, (list, tuple)):
        return [x for x in v if not _blank(x)]
    return [] if _blank(v) else [v]


def rise_given(params: dict | None) -> bool:
    """Whether a job's settings give a helical rise: one value > 0, or any class's (a HeteroRefine with helical
    classes has a rise for every class: hetero_helical refuses some without)."""
    return any(_num(x) > 0 for x in entries((params or {}).get("helical_rise_a")))


def class_value(params: dict | None, key: str, cls: int = 0, default=None):
    """The value of helical setting `key` for class cls (1-based) of the job whose settings these are: the value
    itself when one is stored (it holds for every class), class cls's for one per class. cls 0 (no class chosen)
    with per-class values that differ is refused (ValueError): the caller names the class it works on
    (jobinputs.map_class resolves 0 to the class with most particles). default: when the setting is blank."""
    v = (params or {}).get(key)
    vals = entries(v)
    if not vals:
        return default
    if len(vals) == 1:
        return vals[0]
    if cls:
        if not 1 <= int(cls) <= len(vals):
            raise ValueError(f"{key}: no value for class {int(cls)} (the job has {len(vals)}, one per class)")
        return vals[int(cls) - 1]
    if len({str(x).strip() for x in vals}) == 1:
        return vals[0]
    raise ValueError(f"{key} holds one value per class ({len(vals)} classes): choose the class")


def class_rise(params: dict | None, cls: int = 0) -> float:
    """class_value of helical_rise_a as a number (0: none)."""
    return _num(class_value(params, "helical_rise_a", cls, 0.0))


def summary_record(summary: dict | None, cls: int = 0) -> dict:
    """A job summary's helical record for class cls: the record itself for a job with one map; for one with a record
    per class (HeteroRefine: `classes`) the record's common entries (z_percentage, unit, search ...) with class cls's own
    (rise_a, twist_deg, sym, outer_diameter_a, given ...) over them. {} without a record or for a class it does not
    hold; cls 0 with several classes is refused (ValueError), as in class_value."""
    h = (summary or {}).get("helical") if isinstance(summary, dict) else None
    if not isinstance(h, dict):
        return {}
    cl = h.get("classes")
    if not isinstance(cl, list):
        return h
    if len(cl) == 1:
        k = 1
    elif cls:
        k = int(cls)
    else:
        raise ValueError(f"the helical record holds one symmetry per class ({len(cl)} classes): choose the class")
    if not 1 <= k <= len(cl) or not isinstance(cl[k - 1], dict):
        return {}
    out = {x: y for x, y in h.items() if x != "classes"}
    out.update(cl[k - 1])
    return out


def class_settings(summary: dict | None, params: dict | None, cls: int) -> dict:
    """The one-value helical settings (Refine3D's helical_rise_a / helical_twist_deg / helical_sym / helical_outer_a)
    that continue class cls of a job with per-class helical classes (HeteroRefine): the class's refined rise and twist
    (its summary record), else the given ones; its point group about the axis and outer diameter. {} when the class is
    not helical."""
    rec = summary_record(summary, cls)
    rise = _num(rec.get("rise_a")) or class_rise(params, cls)
    if rise <= 0:
        return {}
    tw = rec.get("twist_deg")
    twist = _num(tw if tw is not None else class_value(params, "helical_twist_deg", cls, 0.0))
    out = dict(helical_rise_a=rise, helical_twist_deg=twist,
               helical_sym=str(rec.get("sym") or class_value(params, "helical_sym", cls, "") or "C1").upper())
    outer = _num(rec.get("outer_diameter_a")) or _num(class_value(params, "helical_outer_a", cls, 0.0))
    if outer > 0:
        out["helical_outer_a"] = outer
    return out

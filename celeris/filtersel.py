# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Select particles by their values: the numbers a particle carries (pick score, defocus, CTF fit of its micrograph,
the change CtfRefine made, a classification's probability, ...) of any particle job - an extraction, a Select (also
of another Select), a CtfRefine / Polish job, a classification - as histograms, and a Select job of the particles
inside the chosen ranges - and inside regions drawn on 2D plots of any two of the values (box / lasso polygons in the
axes' units, added and subtracted in order; AND the ranges). Used by the dashboard's "Select particles by their
values" page (webapp /api/project/values, /api/project/filter; its plots: valueplot_api.py, web/valueplot.js) and the
Live page's particle filter (livesession / jobs._live_round_source: rules and regions)."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from .project import PARTICLE_JOBS, STACK_LIST, Job, Project

# columns that are bookkeeping, not a property worth selecting on
SKIP = {"uid", "slice", "box", "apix", "mic_apix", "mic_ny", "mic_nx", "stack", "mic_path", "stem",
        "subdir", "copy", "stack_id", "sign", "stack_w"}
# values that name a group, not a quantity: a plot colours by them one colour per value, not along a colour scale
CATEGORICAL = {"cls", "model", "half", "optics_group", "movie_id", "filament_id", "used"}
MAX_LEVELS = 24                     # a categorical value with more levels than this is coloured along a scale
NAMES = {"score": "pick score", "local_std": "local contrast (sd)", "defocus_u": "defocus U (Å)",
         "defocus_v": "defocus V (Å)", "defocus": "defocus (Å)", "defocus_angle": "astigmatism angle (°)",
         "ctf_fit_res": "CTF fit of the micrograph (Å)", "x_a": "x on the micrograph (Å)",
         "y_a": "y on the micrograph (Å)", "dx_a": "re-centring x (Å)", "dy_a": "re-centring y (Å)",
         "ctf_delta_a": "CtfRefine defocus change (Å)", "ctf_cc_gain": "CtfRefine fit gain",
         "cls": "class (0-based)", "maxprob": "class probability", "track_rms_a": "Polish track rms (Å)",
         "track_mean_a": "Polish centre shift (Å)", "astigmatism": "astigmatism (Å)",
         "motion_path_a": "total drift of the micrograph (Å)", "local_rms_a": "local motion of the micrograph (Å)",
         "ctf_score": "CTF fit score of the micrograph", "ctf_tilt_deg": "ice tilt of the micrograph (°)",
         "ice_ring": "water ring of the micrograph (%)", "exposure_e_a2": "exposure of the micrograph (e/Å²)",
         "rot": "orientation: rot (°)", "tilt": "orientation: tilt (°)", "psi": "in-plane angle psi (°)",
         "shift_x_a": "alignment shift x (Å)", "shift_y_a": "alignment shift y (Å)", "fit": "fit to the map (score)",
         "scale": "contrast scale", "model": "model (0-based)", "used": "used in the reconstruction",
         "z": "z-score against the map", "p_control": "share of controls scoring higher", "p_real": "P(real)",
         "seg_score": "filament segment score", "ice_share": "ice area of the micrograph (region map)",
         "junk_box": "share of the box on junk (carbon, edges, contamination)",
         "junk_dist_a": "distance to the nearest junk (Å)", "half": "half set", "movie_id": "micrograph (number)",
         "optics_group": "optics group", "psi_prior_deg": "filament direction (psi prior, °)",
         "filament_id": "filament (number on its micrograph)", "track_len_a": "filament length (Å)",
         "mic_particles": "particles on its micrograph",
         "ice_a": "ice thickness of the micrograph (Å above the thinnest)",
         "defocus_offset_a": "defocus relative to its micrograph (Å)",
         "snr": "template-match SNR (best correlation / noise sd)", "log_p": "template-match -log10 p (z and SNR)",
         "search_mean": "mean correlation over orientations at the pick",
         "search_sd": "sd of the correlation over orientations at the pick",
         "ctf_failed": "untrusted CTF fit of the micrograph (1)"}


def _float(v) -> float:
    """A Stats value as a number; NaN for one that is not (a column a newer job writes as text never breaks a reader)."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def value_label(col: str) -> str:
    """A value's plain name (numbered columns: prob_3 -> probability of class 3, mode_2 -> coordinate on mode 2)."""
    m = re.match(r"(prob|mode)_(\d+)$", col)
    if m:
        return (f"probability of class {m.group(2)}" if m.group(1) == "prob" else f"coordinate on mode {m.group(2)}")
    m = re.match(r"track_c(\d)([xy])$", col)
    if m:
        return f"Polish track coefficient {m.group(1)} {m.group(2)} (Å)"
    return NAMES.get(col, col.replace("_", " "))


def source_types() -> list[str]:
    """Job types whose particles carry numbers to select on: every type holding particle images or poses
    (jobinputs.HOLDS: extractions, Selects, refinements, 3D classifications, Reconstruct, SymExpand, ...), 2D
    classifications, Modes3D (latent coordinates) and MapScore (z / P(real)); not TemplateMatch (picks without images:
    its Extract is the source)."""
    from .jobinputs import HOLDS
    t = [k for k, h in HOLDS.items() if {"images", "poses", "classes2d", "modes"} & set(h) and k != "TemplateMatch"]
    return t + [k for k in ("MapScore", "ImportParticles") if k not in t]


class Values:
    """The numbers of one row per particle of the source job, a column at a time: `tab[col]` reads that column alone,
    `uids` the particles' ids, `columns` the names (as values(): uid first, numeric, not all NaN, not constant). Memory
    is the row mapping and the column asked for: values() at 5M particles held 0.4 - 1 GB (the micrographs' text per
    particle), each request."""

    def __init__(self, project: Project, source):
        src = project.job(source)
        ex = src if src.type in PARTICLE_JOBS + ("ImportParticles",) else project.ancestor(src, PARTICLE_JOBS + ("ImportParticles",))
        if ex is None:
            raise ValueError(f"{src.name} does not descend from particles")
        self.project, self.src, self.ex = project, src, ex
        self.tab = project.table(ex, "particles")
        with project._db() as c:                      # rows appended, their chunk not in the catalog yet: not there
            ch = c.execute("SELECT movie_id, stack_path FROM chunks WHERE job_id=?", (ex.id,)).fetchall()
        chunked = np.asarray([r[0] for r in ch], np.int64)
        ids, counts = self.tab.segments()
        on = np.isin(ids, chunked)
        self.movies = [int(m) for m in ids[on]]       # this snapshot's micrographs: every column read has these rows
        self.counts = counts[on]
        self._uid0 = self.tab.read(["uid"], self.movies)["uid"] if self.movies else np.zeros(0, np.int64)
        self._mic, self._mic_ids = self._micrograph_columns(ex, ch)
        names = [*self.tab.columns]
        # the per-particle CTF of a CtfRefine / Polish is its table's; the others are the micrograph's
        extra = ["movie_id", "mic_particles", "stack", "box", "apix", "stem", "subdir", *self._mic, "mic_path", "mic_apix",
                 "mic_ny", "mic_nx"]
        if any(isinstance(r[1], str) and r[1].endswith(STACK_LIST) for r in ch):
            extra.append("sign")
        names += [k for k in extra if k not in names]
        have = set(names)
        if "defocus_u" in have and "defocus_v" in have:
            names += ["defocus", "astigmatism"]
        if {"defocus_u", "defocus_v"} <= set(self.tab.columns) and {"defocus_u", "defocus_v"} <= set(self._mic):
            names.append("defocus_offset_a")         # per-particle defocus (CtfRefine, TemplateMatch's depth)
        self._names = names
        self._rows = None                             # row mapping into the extraction's rows (None: all)
        if src.type in ("Select", "ParticleSets"):
            self._rows = np.flatnonzero(np.isin(self._uid0, project.selected_uids(src)))
            key = "source" if src.type == "Select" else "poses"     # (ParticleSets: the numbers of the poses it kept)
            try:                                      # a Select of a classification / refinement: its numbers too
                s0 = project.job(src.params[key]) if src.params.get(key) not in (None, "", 0) else None
            except KeyError:
                s0 = None
            own_of = s0 if s0 is not None and s0.id != ex.id and s0.type not in PARTICLE_JOBS else None
        else:
            own_of = src
        self._own, self._own_cols, self._own_at = None, [], None
        if own_of is not None and own_of.id != ex.id and own_of.type != "Select":
            own = project.table(own_of, "particles")
            cols = [c for c in own.columns if c not in set(names) or c == "uid"]
            if "uid" in cols and len(cols) > 1:       # (a job without its own particle numbers adds nothing)
                u = own.read(["uid"])["uid"]          # the first row of each uid, as drop_duplicates
                uniq, first = np.unique(u, return_index=True)
                base = self._uid0 if self._rows is None else self._uid0[self._rows]
                pos = np.searchsorted(uniq, base)
                pos[pos == len(uniq)] = 0
                found = uniq[pos] == base if len(uniq) else np.zeros(len(base), bool)
                if own_of is src:                     # inner: only the particles it holds (left order kept)
                    self._rows = np.flatnonzero(found) if self._rows is None else self._rows[found]
                    self._own_at = first[pos[found]]
                else:                                 # left: NaN where it has none
                    self._own_at = np.where(found, first[pos], -1)
                self._own, self._own_cols = own, [c for c in cols if c != "uid" and c != "movie"]
        self.uids = self._uid0 if self._rows is None else self._uid0[self._rows]
        self.n = len(self.uids)
        self._cols = None
        self._seen: dict = {}

    def __len__(self):
        return self.n

    def _micrograph_columns(self, ex: Job, ch) -> tuple[dict, np.ndarray]:
        """Per micrograph (sorted by movie id): the numbers particles() joins and _with_micrograph_numbers adds."""
        mi = self.project.micrographs(ex.params["micrographs"])
        ids = mi["movie_id"].to_numpy(np.int64)
        out = {k: pd.to_numeric(mi[k], errors="coerce").to_numpy(np.float64)
               for k in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res")}
        rows = []
        for meta in mi["meta"]:
            try:
                d = json.loads(meta) if isinstance(meta, str) else (meta or {})
            except ValueError:
                d = {}
            rows.append([d.get(k) for k in MIC_META])
        for i, k in enumerate(MIC_META):
            if k == "ctf_failed":                     # (the reason in words: 1 = untrusted, as tm2d's columns)
                out[k] = np.asarray([1.0 if r[i] else 0.0 for r in rows], np.float64)
                continue
            out[k] = np.asarray([np.nan if r[i] is None else _float(r[i]) for r in rows], np.float64)
        try:                                          # ice thickness above the thinnest (as Curate)
            from .preprocess import ICE_MFP_A, relative_thickness
            mfp = self.project.job(ex.params["micrographs"]).params.get("ice_mfp_a", ICE_MFP_A)
            out["ice_a"] = relative_thickness(out["exposure_e_a2"], mfp)
        except Exception:                             # noqa: BLE001 - no thickness: the other numbers
            pass
        return out, ids

    def _per_micrograph(self, col: str) -> np.ndarray | None:
        """A value that is its micrograph's, per micrograph of this snapshot; None for a per-particle one. (Rows of one
        micrograph are adjacent, np.repeat places them: a search per particle took 0.1 s per column at 5M.)"""
        if col in self.tab.columns:
            return None
        if col in ("defocus", "astigmatism"):
            u, v = self._per_micrograph("defocus_u"), self._per_micrograph("defocus_v")
            if u is None or v is None:
                return None
            return 0.5 * (u + v) if col == "defocus" else np.abs(u - v)
        if col not in self._mic:
            return None
        ids = np.asarray(self.movies, np.int64)
        if not len(self._mic_ids):
            return np.full(len(ids), np.nan)
        pos = np.searchsorted(self._mic_ids, ids)
        pos[pos == len(self._mic_ids)] = 0
        return np.where(self._mic_ids[pos] == ids, self._mic[col][pos], np.nan)

    def _raw(self, col: str) -> np.ndarray:
        """Column col of the extraction's rows of this snapshot."""
        if col == "movie_id":                         # (rows of one micrograph are adjacent)
            return np.repeat(np.asarray(self.movies, np.int64), self.counts)
        if col == "defocus_offset_a":                 # the particle's defocus relative to its micrograph's
            d = 0.5 * (self._raw("defocus_u").astype(np.float64) + self._raw("defocus_v").astype(np.float64))
            return d - np.repeat(self._micrograph_defocus(), self.counts)
        pm = self._per_micrograph(col)
        if pm is not None:
            return np.repeat(pm, self.counts)
        if col in self.tab.columns:
            v = self.tab.read([col], self.movies)[col] if self.movies else np.zeros(0, np.float32)
            if len(v) != len(self._uid0):             # a micrograph made again since: its rows changed
                raise ValueError(f"{self.ex.name} changed while it was read: load the page again")
            return v
        if col in ("defocus", "astigmatism"):         # per-particle CTF
            u, v = self._raw("defocus_u").astype(np.float64), self._raw("defocus_v").astype(np.float64)
            return 0.5 * (u + v) if col == "defocus" else np.abs(u - v)
        raise KeyError(col)

    def _micrograph_defocus(self) -> np.ndarray:
        """The micrographs' own mean defocus (the catalog's, not a per-particle column), per micrograph of the snapshot."""
        ids = np.asarray(self.movies, np.int64)
        if not len(self._mic_ids):
            return np.full(len(ids), np.nan)
        pos = np.searchsorted(self._mic_ids, ids)
        pos[pos == len(self._mic_ids)] = 0
        d = 0.5 * (self._mic["defocus_u"] + self._mic["defocus_v"])
        return np.where(self._mic_ids[pos] == ids, d[pos], np.nan)

    def __getitem__(self, col: str) -> np.ndarray:
        """All rows of one value, in the rows' order; the table's dtype, float64 where a row has none."""
        if col == "uid":
            return self.uids
        if col == "mic_particles":                    # how crowded its micrograph is, among this source's particles
            m = self["movie_id"]
            if not len(m):
                return np.zeros(0)
            _, inv, cnt = np.unique(m, return_inverse=True, return_counts=True)
            return cnt[inv.reshape(-1)].astype(np.float64)
        if col in self._own_cols:
            v = self._own.read([col])[col]
            return v[self._own_at] if (self._own_at >= 0).all() else np.where(self._own_at >= 0, v[self._own_at].astype(np.float64), np.nan)
        v = self._raw(col)
        return v if self._rows is None else v[self._rows]

    def _usable(self, col: str) -> bool:
        """values()'s test: numeric, not all NaN, more than one value."""
        hit = self._seen.get(col)
        if hit is None:
            if col in SKIP or col not in self._names + self._own_cols:
                hit = False
            else:
                pm = self._per_micrograph(col) if self._rows is None and col not in self._own_cols else None
                v = self[col] if pm is None else pm[self.counts > 0]
                if v.dtype.kind not in "biuf" or not len(v):
                    hit = False
                else:
                    a = v[~np.isnan(v)] if v.dtype.kind == "f" else v
                    hit = len(a) > 0 and a.min() != a.max()
                    if hit and col == "defocus_offset_a":   # (a copy of the micrograph's defocus: no offset)
                        hit = float(np.abs(a).max()) > 1.0
            self._seen[col] = hit
        return hit

    def has(self, col: str) -> bool:
        """Is col in .columns? (Reads that column alone.)"""
        return col == "uid" or self._usable(col)

    def stores(self, col: str) -> bool:
        """Is col one of the source's columns at all (usable or not: all NaN, one value)?"""
        return col in self._names + self._own_cols

    @property
    def columns(self) -> list[str]:
        if self._cols is None:
            self._cols = ["uid"] + [c for c in self._names + self._own_cols if self._usable(c)]
        return self._cols

    def frame(self) -> pd.DataFrame:
        """All columns as a DataFrame (values())."""
        return pd.DataFrame({c: self[c] for c in self.columns}).reset_index(drop=True)


def values(project: Project, source) -> pd.DataFrame:
    """One row per particle of the source job: uid and every numeric property (the extraction's columns and its
    micrographs', and the source's own table where it has more, e.g. a classification's class and probability)."""
    return Values(project, source).frame()


MIC_META = {"motion_path_a": "total drift of the micrograph (Å)", "local_rms_a": "local motion of the micrograph (Å)",
            "ctf_score": "CTF fit score of the micrograph", "ctf_tilt_deg": "ice tilt of the micrograph (°)",
            "ice_ring": "water ring of the micrograph (%)", "exposure_e_a2": "exposure of the micrograph (e/Å²)",
            "ice_share": "ice area of the micrograph (region map)",
            "ctf_rings": "Thon rings in the micrograph's CTF fit band",
            "ctf_failed": "untrusted CTF fit of the micrograph (1)"}


HIST_SAMPLE = 1_000_000            # particles a histogram is drawn from at most (the page says so); ranges, counts of a
                                   # selection and min / max are from every particle


def histograms(df, bins: int = 40) -> list[dict]:
    """Per column: name, label, min, max, and counts in `bins` equal bins (robust range: 0.1-99.9 %, so one wild value
    does not squash the histogram; the slider still reaches the extremes). df: a DataFrame or Values, one column in
    memory at a time. Past HIST_SAMPLE rows counts and range come from a fixed random sample (histogram_sample; the
    page says so); min, max and integer stay every row's. categorical: a group label (its levels when at most
    MAX_LEVELS), positive: every value > 0 (a log axis is possible)."""
    out = []
    n = len(df)
    idx = histogram_sample(n)
    for c in df.columns:
        if c == "uid":
            continue
        v = np.asarray(df[c], np.float64)
        mn, mx, whole = None, None, v[np.isfinite(v)]
        if not len(whole):                           # (values() leaves such a column out; inf-only)
            continue
        mn, mx = float(whole.min()), float(whole.max())
        integer = bool(np.all(whole == np.round(whole)))
        if idx is not None:
            v = v[idx]
            v = v[np.isfinite(v)]
        else:
            v = whole
        if not len(v):
            v = whole
        lo, hi = np.percentile(v, [0.1, 99.9])
        if hi <= lo:
            lo, hi = float(v.min()), float(v.max())
        h, e = np.histogram(np.clip(v, lo, hi), bins=bins, range=(lo, hi))
        cat = c in CATEGORICAL
        lev = np.unique(whole) if cat else None
        out.append(dict(name=c, label=value_label(c), min=mn, max=mx,
                        lo=float(lo), hi=float(hi), counts=h.tolist(), integer=integer, categorical=cat,
                        levels=lev.tolist() if lev is not None and len(lev) <= MAX_LEVELS else None, positive=mn > 0))
    return out


def histogram_sample(n: int) -> np.ndarray | None:
    """The rows histograms() draws from (fixed: the same every time), None for all."""
    return None if n <= HIST_SAMPLE else np.random.default_rng(0).integers(0, n, HIST_SAMPLE)


def _has(df, col: str) -> bool:
    """Is col one of df's values (Values: reads that column alone; a DataFrame: its columns)."""
    return df.has(col) if hasattr(df, "has") else col in df.columns


def is_categorical(df, col: str) -> bool:
    """A group label (class, half set, micrograph, ...) with at most MAX_LEVELS values."""
    if col not in CATEGORICAL:
        return False
    v = np.asarray(df[col], np.float64)
    return len(np.unique(v[np.isfinite(v)])) <= MAX_LEVELS


# values whose absence says nothing against a particle (the junk columns of a micrograph whose region map is not
# believed, or of particles cut before the job wrote them): a rule that keeps the clean side (junk_box up to a value,
# junk_dist_a from one) keeps the particles without one; a rule keeping the junk side (a control: junk_box from a
# value) does not. col -> (the bound that keeps the clean side, the other bound's value from which it is no bound:
# junk_box from 0, junk_dist_a up to the distance cap or more)
def _dist_cap() -> float:
    from .regions import JUNK_DIST_CAP_A
    return float(JUNK_DIST_CAP_A)


KEEP_MISSING = {"junk_box": ("max", lambda v: v <= 0.0), "junk_dist_a": ("min", lambda v: v >= _dist_cap())}


def keeps_missing(rule: dict) -> bool:
    """Does this range rule keep the particles without a value (KEEP_MISSING: it keeps the clean side only)?"""
    spec = KEEP_MISSING.get(rule.get("col"))
    if spec is None or rule.get(spec[0]) is None:
        return False
    other = rule.get("min" if spec[0] == "max" else "max")
    return other is None or bool(spec[1](float(other)))


def can_rule(df, col: str) -> bool:
    """May a range rule name col on df: one of its values, or a KEEP_MISSING column it holds with no value or one only
    (every map of a batch not believed: all NaN - the rule then keeps all or none, as keeps_missing says)."""
    return _has(df, col) or (col in KEEP_MISSING and (df.stores(col) if hasattr(df, "stores") else col in df))


def mask(df, rules: list[dict], regions=None, invert: bool = False) -> np.ndarray:
    """Particles inside every rule's range ({col, min, max}; a missing bound is open) and the regions (region_mask).
    A particle without a value (NaN) is outside a range, but inside a rule that keeps the clean side of a junk column
    (keeps_missing)."""
    keep = np.ones(len(df), bool)
    for r in rules:
        v = np.asarray(df[r["col"]], np.float64)
        ok = np.ones(len(v), bool)
        if r.get("min") is not None:
            ok &= v >= float(r["min"])
        if r.get("max") is not None:
            ok &= v <= float(r["max"])
        keep &= ok | np.isnan(v) if keeps_missing(r) else ok
    if regions:
        keep &= region_mask(df, regions, invert)
    return keep


# ---------------------------------------------------------------------------------------------- 2D regions, plots
def plot_units(v, log: bool) -> np.ndarray:
    """Values as a plot's axis places them: log10 on a log axis (values <= 0 NaN: off the plot)."""
    v = np.asarray(v, np.float64)
    if not log:
        return v
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, np.log10(np.where(v > 0, v, 1.0)), np.nan)


def check_regions(df, regions) -> list[dict]:
    """Regions as stored: {x, y, xlog, ylog, op: add | sub, kind: box | lasso, poly: [[x, y], ...]} - a polygon of
    at least 3 corners in the axes' own units (not log10), on values of df when given."""
    out = []
    for r in regions or []:
        x, y = str(r.get("x", "")), str(r.get("y", ""))
        if df is not None:
            for c in (x, y):
                if not _has(df, c):
                    raise ValueError(f"no value {c!r} for a region")
        op = r.get("op", "add")
        if op not in ("add", "sub"):
            raise ValueError(f"region op {op!r}: add or sub")
        poly = np.asarray(r.get("poly") or [], np.float64).reshape(-1, 2)
        if len(poly) < 3 or not np.isfinite(poly).all():
            raise ValueError("a region needs at least 3 finite corners")
        xlog, ylog = bool(r.get("xlog")), bool(r.get("ylog"))
        if (xlog and (poly[:, 0] <= 0).any()) or (ylog and (poly[:, 1] <= 0).any()):
            raise ValueError("a region on a log axis must lie above 0")
        out.append(dict(x=x, y=y, xlog=xlog, ylog=ylog, op=op, kind=str(r.get("kind") or "lasso"),
                        poly=[[float(a), float(b)] for a, b in poly]))
    return out


def inside(df, region: dict) -> np.ndarray:
    """Particles inside one region's polygon (even-odd; tested in the plot's units, so its edges are the straight
    lines drawn on a log axis too). A value missing or <= 0 on a log axis is outside."""
    from matplotlib.path import Path
    poly = np.asarray(region["poly"], np.float64)
    px, py = plot_units(poly[:, 0], region.get("xlog")), plot_units(poly[:, 1], region.get("ylog"))
    x, y = plot_units(df[region["x"]], region.get("xlog")), plot_units(df[region["y"]], region.get("ylog"))
    out = np.zeros(len(x), bool)
    with np.errstate(invalid="ignore"):
        bb = np.flatnonzero((x >= px.min()) & (x <= px.max()) & (y >= py.min()) & (y <= py.max()))
    if len(bb):
        out[bb] = Path(np.column_stack([px, py])).contains_points(np.column_stack([x[bb], y[bb]]))
    return out


def region_mask(df, regions, invert: bool = False) -> np.ndarray:
    """The particles the regions choose, in order: add = also these, sub = not these (a first region that subtracts
    starts from every particle); invert = the others. No region: every particle."""
    regions = check_regions(df, regions)
    if not regions:
        return np.ones(len(df), bool)
    sel = np.full(len(df), regions[0]["op"] == "sub")
    for r in regions:
        ins = inside(df, r)
        sel = (sel | ins) if r["op"] == "add" else (sel & ~ins)
    return ~sel if invert else sel


def axis_range(v: np.ndarray, robust: bool = True) -> tuple[float, float]:
    """An axis' extent in plot units: 0.5-99.5 % of the finite values (robust) or all of them."""
    f = v[np.isfinite(v)]
    if not len(f):
        return 0.0, 1.0
    lo, hi = (np.percentile(f, [0.5, 99.5]) if robust else (f.min(), f.max()))
    if hi <= lo:
        lo, hi = float(f.min()), float(f.max())
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    return float(lo), float(hi)


def bin_index(x: np.ndarray, y: np.ndarray, nx: int, ny: int, xr, yr) -> np.ndarray:
    """Flat bin (iy * nx + ix) of each point in equal bins over xr x yr (the last bin closed, as np.histogram2d);
    -1 outside or not finite."""
    with np.errstate(invalid="ignore"):
        ok = (x >= xr[0]) & (x <= xr[1]) & (y >= yr[0]) & (y <= yr[1])
    ix = np.minimum(((x[ok] - xr[0]) * (nx / (xr[1] - xr[0]))).astype(np.int64), nx - 1)
    iy = np.minimum(((y[ok] - yr[0]) * (ny / (yr[1] - yr[0]))).astype(np.int64), ny - 1)
    out = np.full(len(x), -1, np.int64)
    out[ok] = iy * nx + ix
    return out


def _need(df, *cols):
    for c in cols:
        if c and not _has(df, c):
            raise ValueError(f"no value {c!r}")


def density(df, x: str, y: str, bins: int = 120, xlog: bool = False, ylog: bool = False, robust: bool = True,
            xr=None, yr=None, keep: np.ndarray | None = None, color: str | None = None) -> dict:
    """A 2D histogram of two values for a plot: counts (ny, nx) of all particles and of the kept ones (keep; None:
    no selection), bin edges in plot units (log10 on a log axis), the particles off the plot, and with color the mean
    of that value per bin - or for a categorical value, the most common level per bin (as its index in levels) - over
    the kept particles when there is a selection (the plot greys the others)."""
    _need(df, x, y, color)
    bins = int(min(max(bins, 8), 400))
    xv, yv = plot_units(df[x], xlog), plot_units(df[y], ylog)
    xr = tuple(map(float, xr)) if xr else axis_range(xv, robust)
    yr = tuple(map(float, yr)) if yr else axis_range(yv, robust)
    if not (xr[1] > xr[0] and yr[1] > yr[0]):
        raise ValueError("an empty axis range")
    nb = bins * bins
    b = bin_index(xv, yv, bins, bins, xr, yr)
    on = b >= 0
    counts = np.bincount(b[on], minlength=nb)
    out = dict(x=x, y=y, xlog=xlog, ylog=ylog, xr=list(xr), yr=list(yr), bins=bins,
               xedges=np.linspace(xr[0], xr[1], bins + 1).tolist(), yedges=np.linspace(yr[0], yr[1], bins + 1).tolist(),
               counts=counts.reshape(bins, bins).tolist(), n=int(len(df)), shown=int(on.sum()),
               not_positive=int(np.sum(~np.isfinite(xv) | ~np.isfinite(yv))) if (xlog or ylog) else 0)
    if keep is not None:
        ks = on & keep
        out["sel"] = np.bincount(b[ks], minlength=nb).reshape(bins, bins).tolist()
        out["kept"] = int(keep.sum())
    if color:
        cv = np.asarray(df[color], np.float64)
        good = on & np.isfinite(cv) if keep is None else on & np.isfinite(cv) & keep
        if is_categorical(df, color):
            levels = np.unique(cv[np.isfinite(cv)])
            code = np.searchsorted(levels, cv[good])
            per = np.bincount(b[good] * len(levels) + code, minlength=nb * len(levels)).reshape(nb, len(levels))
            top = np.where(per.sum(1) > 0, per.argmax(1).astype(np.float64), np.nan)
            out.update(color=color, levels=levels.tolist(), cvalue=_nan_list(top.reshape(bins, bins)))
        else:
            sm = np.bincount(b[good], weights=cv[good], minlength=nb)
            k = np.bincount(b[good], minlength=nb)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(k > 0, sm / np.maximum(k, 1), np.nan)
            lo, hi = np.percentile(cv[good], [1, 99]) if good.any() else (0.0, 1.0)
            out.update(color=color, cvalue=_nan_list(mean.reshape(bins, bins)), crange=[float(lo), float(hi)])
    return out


def _nan_list(a: np.ndarray) -> list:
    """A float array as nested lists with None for NaN (JSON)."""
    return [[None if not np.isfinite(v) else round(float(v), 6) for v in row] for row in a]


def points(df, x: str, y: str, keep: np.ndarray | None = None, color: str | None = None, max_points: int = 50000,
           seed: int = 0, xlog: bool = False, ylog: bool = False) -> dict:
    """The particles as points for a scatter plot (plot units; at most max_points, a random sample beyond): x, y,
    color values, whether each is kept, its uid."""
    _need(df, x, y, color)
    n = len(df)
    idx = np.arange(n) if n <= max_points else np.sort(np.random.default_rng(seed).permutation(n)[:max_points])
    out = dict(x=plot_units(np.asarray(df[x])[idx], xlog).astype(np.float32),
               y=plot_units(np.asarray(df[y])[idx], ylog).astype(np.float32),
               uid=np.asarray(df["uid"])[idx], n=int(n), sampled=bool(n > max_points))
    if keep is not None:
        out["sel"] = keep[idx].astype(np.uint8)
        out["kept"] = int(keep.sum())
    if color:
        cv = np.asarray(df[color], np.float64)
        out["c"] = cv[idx].astype(np.float32)
        if is_categorical(df, color):
            out["levels"] = np.unique(cv[np.isfinite(cv)]).tolist()
    return out


def describe(rules: list[dict], regions: list[dict], invert: bool = False) -> str:
    """The ranges and regions in words (a Select job's note)."""
    fmt = lambda x: "-" if x is None else f"{float(x):.4g}"
    parts = [f"{value_label(r['col'])} {fmt(r.get('min'))} to {fmt(r.get('max'))}" for r in rules]
    for r in regions:
        parts.append(f"{'minus ' if r['op'] == 'sub' else ''}{r['kind']} on {value_label(r['x'])} x {value_label(r['y'])}")
    return "; ".join(parts) + ("; regions inverted" if invert and regions else "")


def select_by_values(project: Project, source, rules: list[dict], label: str = "", regions=None,
                     invert: bool = False, within=None) -> Job:
    """A Select job of the source's particles inside the ranges and regions (the others kept as its rejected
    particles); rules, regions and invert stored in its params (remake makes the same set again). within: only these
    uids may pass (the Live session: particles of micrographs its micrograph gate passes now; not stored - a remake
    takes every particle)."""
    src = project.job(source)
    rules = [dict(col=r["col"], min=r.get("min"), max=r.get("max")) for r in rules or []
             if r.get("min") is not None or r.get("max") is not None]
    df = Values(project, src)                         # (the Live gate: the rules' columns are all it reads)
    regions = check_regions(df, regions)
    if not rules and not regions:
        raise ValueError("set a range on at least one value, or draw a region on a plot")
    bad = [r["col"] for r in rules if not can_rule(df, r["col"])]
    if bad:
        raise ValueError(f"{src.name} has no value {bad}")
    keep = mask(df, rules, regions, invert)
    if within is not None:
        keep = keep & np.isin(np.asarray(df.uids, np.int64), np.asarray(within, np.int64))
    if not keep.any():
        raise ValueError("no particle is inside these ranges")
    job = project.select(src, df.uids[keep], label=label or f"values_of{src.id:03d}",
                         note=f"{int(keep.sum()):,} of {len(df):,} particles of {src.name}: {describe(rules, regions, invert)}"
                         + ("" if within is None else " (of micrographs the micrograph gate passes)"),
                         rejected=df.uids[~keep])
    project.update_params(job, rules=rules, **(dict(regions=regions, invert=bool(invert)) if regions else {}))
    return job


def remake(project: Project, select, label: str = "") -> Job:
    """A new Select job from a Select by values' stored source, ranges and regions: the same particles while the
    source is unchanged."""
    j = project.job(select)
    if j.type != "Select" or not (j.params.get("rules") or j.params.get("regions")):
        raise ValueError(f"{j.name} was not made by values")
    return select_by_values(project, j.params["source"], j.params.get("rules") or [], label or j.label or "",
                            j.params.get("regions"), bool(j.params.get("invert")))

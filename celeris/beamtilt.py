# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Beam-tilt (exposure) groups of movies: which movies share one beam tilt, for CtfRefine's per-group fits of the odd
aberrations (optics.py) and for the optics groups written on export.

Multi-shot collection (EPU's aberration-free image shift, SerialEM's multi-hole) records each shot of a pattern with
its own beam-image shift, and so with its own small residual beam tilt. The groups come from (`assign`):

  epu_name    EPU's file names, as our EPU_beamtiltclasses (github.com/dzyla/EPU_beamtiltclasses) does: the
              third number of FoilHole_<hole>_Data_<a>_<b>_<date>_<time>[_fractions] (b) names the shot's place in the
              acquisition template, the same for every hole; one group per value. The tool's RELION script took the
              third run of digits in the whole name, which a leading date ("2024_01_01_sample_FoilHole_...") or a job
              folder in the path shifts; its cryoSPARC script the 6-8-digit numbers - here the FoilHole_..._Data_a_b
              pattern itself, on the file name. Real sessions: A 1,036 movies -> 16 classes of 64-65 movies,
              B 8,800 -> 8 of 1,100, C 5,617 -> 8 of 701-703, D 5,601 -> 8 (284-1,113:
              multi-hole, 3-4 shots per hole).
  beam_shift  the beam / image shift in each movie's metadata (EPU .xml beside the movie, SerialEM .mdoc;
              optics.beam_shift) clustered by k-means: n_groups, or 0 = the smallest k whose clusters are tight
              (optics.assign_exposure_groups' rule, which CtfRefine used on its own before).
  relion      a RELION movies / micrographs / particles .star: each row's rlnOpticsGroup (or the older
              rlnBeamTiltClass), matched to the movies by file-name stem; the optics table's (or, RELION 3.0, the rows'
              median) rlnBeamTiltX / Y, rlnOddZernike, rlnEvenZernike, rlnMagMat kept per group.
  auto        relion when a .star is given, else epu_name when the names give >= 2 classes, else beam_shift when the
              metadata gives >= 2 tight clusters, else one group.
  none        one group.

An Import job keeps its groups in exposure_groups.json (data/; per movie id the group and, where read, the beam shift)
and draws them (exposure_groups.png: the beam-shift positions coloured by group, or movies per group without
metadata). Movies added to the job later (a live session) are placed by the same rule when asked (`movie_groups`).
Jobs downstream ask `particle_groups` (CtfRefine) or `movie_groups` (export: rlnOpticsGroup per group, the optics
table's rows named after the groups, a RELION star's fitted values written back).
"""
from __future__ import annotations

import json
import time
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

METHODS = ("auto", "epu_name", "beam_shift", "relion", "none")
FILE = "exposure_groups.json"
RELION_OPTICS = ("rlnBeamTiltX", "rlnBeamTiltY", "rlnOddZernike", "rlnEvenZernike", "rlnMagMat00", "rlnMagMat01",
                 "rlnMagMat10", "rlnMagMat11")
FIGURE_SHIFTS = 3000            # movies whose metadata is read for the figure when the groups need none (epu_name)
_EPU = re.compile(r"FoilHole_(\d+)_Data_(\d+)_(\d+)")
_EPU_NUM = re.compile(r"(?<!\d)\d{6,8}(?!\d)")


# --------------------------------------------------------------------------------------------- the rules
def epu_class(name: str) -> str | None:
    """EPU_beamtiltclasses' class of a movie or micrograph name: the third number of FoilHole_<hole>_Data_<a>_<b>
    (b), or None for a name that is not EPU's. Without the full pattern its cryoSPARC script's rule: of the 6-8-digit
    numbers of a FoilHole name, the third of five (the fourth of six: a leading number)."""
    b = os.path.basename(str(name))
    m = _EPU.search(b)
    if m:
        return m.group(3)
    if "FoilHole" in b:
        nums = _EPU_NUM.findall(b)
        if len(nums) == 6:
            return nums[3]
        if len(nums) == 5:
            return nums[2]
    return None


def normal_stem(name: str) -> str:
    """A movie / micrograph name's stem for matching across programs: the file name without extension(s) and without
    the _fractions / _Fractions / _EER suffix EPU and motion correction add or drop."""
    from .project import movie_stem
    s = movie_stem(os.path.basename(str(name)))
    s = re.sub(r"\.(mrc|mrcs|tif|tiff|eer)$", "", s, flags=re.I)
    return re.sub(r"_(fractions|EER)$", "", s, flags=re.I)


def gap_clusters(X: np.ndarray, min_ratio: float = 3.0, n_max: int = 2000, seed: int = 0):
    """(labels, centres) of tight, separated clusters without a number given, or None when there is no clear gap:
    single linkage cut at the largest jump (>= min_ratio x) between consecutive edge lengths of the minimum spanning
    tree (of at most n_max points; every point then to its nearest centre). A multi-shot pattern's beam shifts repeat
    to within ~1e-4 of their spacing, so the jump is large; k-means' tight-cluster rule (kmeans) merged neighbouring
    shots of a 3 x 3-hole x 4-shot pattern (28 of 36 groups)."""
    X = np.asarray(X, np.float64)
    n = len(X)
    sub = X if n <= n_max else X[np.random.default_rng(seed).choice(n, n_max, replace=False)]
    m = len(sub)
    if m < 3:
        return None
    in_tree = np.zeros(m, bool)
    in_tree[0] = True
    d = np.sqrt(((sub - sub[0]) ** 2).sum(1))
    parent = np.zeros(m, np.int64)
    edges = []
    for _ in range(m - 1):                       # Prim's algorithm, O(m^2)
        dd = np.where(in_tree, np.inf, d)
        j = int(dd.argmin())
        edges.append((int(parent[j]), j, float(dd[j])))
        in_tree[j] = True
        nd = np.sqrt(((sub - sub[j]) ** 2).sum(1))
        upd = ~in_tree & (nd < d)
        d[upd], parent[upd] = nd[upd], j
    L = np.array([e[2] for e in edges])
    spread = float(np.sqrt(((sub - sub.mean(0)) ** 2).sum(1).mean()))
    floor = 1e-3 * spread                      # below this, jitter (repeated positions read 0 apart)
    Ls = np.sort(L) + floor
    r = Ls[1:] / Ls[:-1]
    i = int(r.argmax())
    if r[i] < min_ratio or len(L) - (i + 1) + 1 > 50:
        return None
    cut = 0.5 * (Ls[i] + Ls[i + 1])
    lab = np.arange(m)                               # union-find of the edges below the cut

    def root(a):
        while lab[a] != a:
            lab[a] = lab[lab[a]]
            a = lab[a]
        return a
    for a, b, w in edges:
        if w + floor < cut:
            lab[root(a)] = root(b)
    roots = np.array([root(a) for a in range(m)])
    _, comp = np.unique(roots, return_inverse=True)
    c = np.array([sub[comp == q].mean(0) for q in range(int(comp.max()) + 1)])
    if len(c) < 2:
        return None
    full = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
    used, full = np.unique(full, return_inverse=True)
    return full.astype(np.int64), c[used]


def kmeans(X: np.ndarray, n_groups: int = 0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(labels, centres) of points X (n, 2): n_groups clusters by k-means, or 0 = tight separated clusters by the
    minimum spanning tree's largest gap (gap_clusters), else the smallest k whose k-means rms distance to the centres is
    < 10 % of the points' spread (optics.assign_exposure_groups' rule); at most 50."""
    X = np.asarray(X, np.float64)
    if len(X) < 2:
        return np.zeros(len(X), np.int64), X.mean(0, keepdims=True) if len(X) else np.zeros((1, 2))
    spread = float(np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()))
    if spread <= 1e-12:
        return np.zeros(len(X), np.int64), X.mean(0, keepdims=True)
    if not n_groups:
        r = gap_clusters(X, seed=seed)
        if r is not None:
            return r
    rng = np.random.default_rng(seed)

    def run(k):
        c = X[rng.choice(len(X), k, replace=False)]
        for _ in range(100):
            lab = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            c2 = np.array([X[lab == q].mean(0) if (lab == q).any() else c[q] for q in range(k)])
            if np.allclose(c2, c):
                break
            c = c2
        return lab, c, float(np.sqrt(((X - c[lab]) ** 2).sum(1).mean()))

    if n_groups:
        lab, c, _ = min((run(min(n_groups, len(X))) for _ in range(5)), key=lambda r: r[2])
    else:
        lab, c = np.zeros(len(X), np.int64), X.mean(0, keepdims=True)
        for k in range(1, min(len(X), 50) + 1):
            lab_, c_, rms = min((run(k) for _ in range(5)), key=lambda r: r[2])
            if rms < 0.1 * spread:
                lab, c = lab_, c_
                break
    used, lab = np.unique(lab, return_inverse=True)
    return lab.astype(np.int64), np.asarray(c)[used]


def read_shifts(paths: list, workers: int = 8) -> np.ndarray:
    """(n, 2) beam / image shifts from the movies' metadata (optics.beam_shift), NaN where there is none."""
    from .optics import beam_shift
    with ThreadPoolExecutor(workers) as ex:
        got = list(ex.map(beam_shift, paths))
    return np.array([g if g is not None else (np.nan, np.nan) for g in got], np.float64).reshape(-1, 2)


def _value(v):
    return v.item() if hasattr(v, "item") else v


def read_relion(path: str) -> dict:
    """A RELION movies / micrographs / particles .star's groups: {"by_stem": {normal stem: group name}, "names": [...],
    "optics": {name: {RELION optics column: value}}, "column": the grouping column}. Groups by rlnOpticsGroup (named by
    the optics table's rlnOpticsGroupName), or by rlnBeamTiltClass where the rows have it and a single optics group
    (RELION 3.0: the beam tilt per row, its median per class)."""
    from .star import read_star
    if not os.path.isfile(path):
        raise ValueError(f"{path}: no such file")
    blocks = read_star(path)
    optics = blocks.get("optics")
    rows = next((blocks[k] for k in ("movies", "micrographs", "particles") if k in blocks), None)
    if rows is None:
        rows = next((v for k, v in blocks.items() if k != "optics" and v.attrs.get("star") != "pairs"), None)
    if rows is None or not len(rows):
        raise ValueError(f"{path}: no table of movies, micrographs or particles")
    name_col = next((c for c in ("rlnMicrographMovieName", "rlnMicrographName") if c in rows), None)
    if name_col is None:
        raise ValueError(f"{path}: no rlnMicrographMovieName / rlnMicrographName column to match the movies by")
    og = rows["rlnOpticsGroup"].to_numpy() if "rlnOpticsGroup" in rows else np.ones(len(rows), np.int64)
    use_class = "rlnBeamTiltClass" in rows and len(np.unique(og)) < 2
    key = rows["rlnBeamTiltClass"].to_numpy() if use_class else og
    names_of, opt_of = {}, {}
    orows = {} if optics is None else {int(r["rlnOpticsGroup"]): r for r in optics.to_dict("records")
                                       if "rlnOpticsGroup" in r}
    for k in dict.fromkeys(key.tolist()):
        if use_class:
            nm = f"beamTiltClass{int(k)}"
            sel = key == k
            vals = {c: float(np.median(rows[c].to_numpy(np.float64)[sel])) for c in ("rlnBeamTiltX", "rlnBeamTiltY")
                    if c in rows}
        else:
            r = orows.get(int(k), {})
            nm = str(r.get("rlnOpticsGroupName") or f"opticsGroup{int(k)}")
            vals = {c: _value(r[c]) for c in RELION_OPTICS if c in r}
            if not vals:          # (beam tilt per row in a 3.1 file with one table per group: rare) - the rows' median
                vals = {c: float(np.median(rows[c].to_numpy(np.float64)[og == k])) for c in ("rlnBeamTiltX", "rlnBeamTiltY")
                        if c in rows}
        names_of[k], opt_of[nm] = nm, vals
    by_stem = {}
    for nm_, k in zip(rows[name_col].astype(str), key.tolist()):
        by_stem.setdefault(normal_stem(nm_), names_of[k])
    names = list(dict.fromkeys(names_of.values()))
    return dict(by_stem=by_stem, names=names, optics=opt_of, column="rlnBeamTiltClass" if use_class else "rlnOpticsGroup")


def assign(paths: list, method: str = "auto", n_groups: int = 0, optics_star: str = "", read_metadata: bool = True,
           log=print) -> dict:
    """Groups of movies (paths): {"method": the rule used, "requested", "names": group names, "group": (n,) index
    into names, "shift": (n, 2) beam shifts (NaN unread / none), "optics": per group the RELION optics values given
    (relion) or {}, "centres": per group the beam-shift centre (beam_shift), "unmatched": movies a star did not name}.
    read_metadata: also read the shifts for the figure when the rule needs none (at most FIGURE_SHIFTS movies)."""
    method = str(method or "auto").lower()
    if method not in METHODS:
        raise ValueError(f"beam-tilt groups {method!r}: one of {', '.join(METHODS)}")
    from . import pathmap                           # (movies and star recorded on WSL or Windows)
    paths, optics_star = [pathmap.native(p) for p in paths], pathmap.native(optics_star)
    n = len(paths)
    shift = np.full((n, 2), np.nan)
    out = dict(requested=method, n_groups=int(n_groups or 0), source=optics_star or "")
    if method == "relion" and not optics_star:
        raise ValueError("beam-tilt groups relion: give the RELION .star (optics_star)")
    if method == "relion" or (method == "auto" and optics_star):
        r = read_relion(optics_star)
        stems = [normal_stem(p) for p in paths]
        nm = [r["by_stem"].get(s) for s in stems]
        miss = [i for i, x in enumerate(nm) if x is None]
        names = list(dict.fromkeys([x for x in nm if x is not None])) or ["1"]
        if miss:
            names.append("unmatched")
        idx = {x: i for i, x in enumerate(names)}
        g = np.array([idx[x] if x is not None else idx["unmatched"] for x in nm], np.int64)
        if not (len(nm) - len(miss)):
            raise ValueError(f"{optics_star}: none of its {len(r['by_stem'])} names matches a movie of this job "
                             f"(by file name: e.g. {next(iter(r['by_stem']), '-')} vs {stems[0] if stems else '-'})")
        out.update(method="relion", names=names, group=g, optics=[r["optics"].get(x, {}) for x in names],
                   column=r["column"], unmatched=len(miss))
        if read_metadata:
            k = _sample(n)
            shift[k] = read_shifts([paths[i] for i in k])
        out["shift"] = shift
        return out
    if method in ("auto", "epu_name"):
        cls = [epu_class(p) for p in paths]
        have = [c for c in cls if c is not None]
        if method == "epu_name" or (len(set(have)) >= 2 and len(have) >= 0.9 * n):
            names = sorted(set(have), key=lambda c: (len(c), c)) + (["other"] if len(have) < n else [])
            idx = {x: i for i, x in enumerate(names)}
            g = np.array([idx[c] if c is not None else idx["other"] for c in cls], np.int64)
            if read_metadata:
                k = _sample(n)
                shift[k] = read_shifts([paths[i] for i in k])
            out.update(method="epu_name", names=names, group=g, shift=shift, optics=[{} for _ in names])
            return out
    if method in ("auto", "beam_shift"):
        shift = read_shifts(paths)
        ok = np.isfinite(shift).all(1)
        if ok.sum() >= 2:
            lab, c = kmeans(shift[ok], n_groups)
            if method == "beam_shift" or len(c) >= 2:
                g = np.zeros(n, np.int64)
                g[ok] = lab
                names = [str(i + 1) for i in range(len(c))]
                if (~ok).any():
                    names.append("no metadata")
                    g[~ok] = len(c)
                out.update(method="beam_shift", names=names, group=g, shift=shift, optics=[{} for _ in names],
                           centres=np.asarray(c).tolist())
                return out
        elif method == "beam_shift":
            log("[groups] no beam / image shifts in the movies' metadata (EPU .xml, SerialEM .mdoc): one group")
    out.update(method="none", names=["1"], group=np.zeros(n, np.int64), shift=shift, optics=[{}])
    return out


def _sample(n: int) -> np.ndarray:
    return np.arange(n) if n <= FIGURE_SHIFTS else np.linspace(0, n - 1, FIGURE_SHIFTS).round().astype(np.int64)


# --------------------------------------------------------------------------------------------- an Import job's groups
def group_import(project, job, method: str = "auto", n_groups: int = 0, optics_star: str = "", log=print) -> dict:
    """The groups of an Import job's movies: exposure_groups.json + its figure; returns the summary's numbers."""
    mv = project.movies(job)
    if not len(mv):
        return {}
    res = assign(mv["path"].tolist(), method, n_groups, optics_star, log=log)
    ids = mv["id"].to_numpy(np.int64)
    sh = res["shift"]
    doc = dict(method=res["method"], requested=res["requested"], n_groups=res["n_groups"], source=res["source"],
               names=res["names"], optics=res["optics"], centres=res.get("centres"),
               counts=np.bincount(res["group"], minlength=len(res["names"])).tolist(),
               movie_id=ids.tolist(), group=res["group"].tolist(),
               shift_x=[None if not np.isfinite(v) else round(float(v), 6) for v in sh[:, 0]],
               shift_y=[None if not np.isfinite(v) else round(float(v), 6) for v in sh[:, 1]])
    if res.get("unmatched"):
        doc["unmatched"] = int(res["unmatched"])
    with open(job.out(FILE), "w", encoding="utf-8") as f:
        json.dump(doc, f)
    _CACHE.pop((project.root, job.id), None)
    figure(job.out("exposure_groups.png"), doc, f"{job.name} · {len(ids):,} movies · {_METHOD_TEXT[doc['method']]}")
    summ = dict(beam_tilt_groups=len(doc["names"]), beam_tilt_method=doc["method"])
    if doc.get("unmatched"):
        summ["beam_tilt_unmatched"] = doc["unmatched"]
    log(f"[groups] {len(doc['names'])} beam-tilt group(s) by {_METHOD_TEXT[doc['method']]}: "
        + ", ".join(f"{nm} {c}" for nm, c in list(zip(doc["names"], doc["counts"]))[:20]))
    return summ


def regroup(project, job, method: str = "auto", n_groups: int = 0, optics_star: str = "", log=print) -> dict:
    """Beam-tilt groups made (again) for an Import job after it ran - an Import made before groups existed, or another
    rule: group_import on its movies, the summary's numbers merged. Jobs that already used groups keep theirs; CtfRefine
    and export read the new ones from now on."""
    j = project.job(job)
    if j.type != "Import":
        raise ValueError(f"{j.name} is not an Import movies job")
    if getattr(project, "remote", False):
        raise ValueError("not on a cluster node")
    method = str(method or "auto").lower()
    if method not in METHODS:
        raise ValueError(f"method {method!r}: one of {', '.join(METHODS)}")
    if method == "relion" and not optics_star:
        raise ValueError("relion: give the RELION .star with the optics groups")
    summ = group_import(project, j, method, int(n_groups or 0), optics_star or "", log=log)
    if not summ:
        raise ValueError(f"{j.name} has no movies")
    project.write_summary(j, {**project.summary_of(j), **summ, "beam_tilt_regrouped": time.time()})
    return summ


_METHOD_TEXT = dict(epu_name="EPU file names", beam_shift="beam shifts", relion="a RELION star file", none="one group")
_CACHE: dict = {}
_STARS: dict = {}


def load(project, job) -> dict | None:
    """An Import job's exposure_groups.json (None: made before groups existed, or not an Import job)."""
    j = project.job(job)
    p = j.find(FILE)
    if p is None:
        return None
    key = (project.root, j.id)
    mt = os.path.getmtime(p)
    if key in _CACHE and _CACHE[key][0] == mt:
        return _CACHE[key][1]
    with open(p, encoding="utf-8") as f:
        doc = json.load(f)
    _CACHE[key] = (mt, doc)
    return doc


def _place(doc: dict, path: str) -> str:
    """A movie the job's file does not hold (added later: Continue, a Live session): the name of its group by the
    job's rule - an EPU class or a RELION group the job did not have is named, not put into the job's first group
    (that one's optics would be fitted to it): an unseen class is a group of its own, a movie the star does not name
    "unmatched", a movie without beam-shift metadata "no metadata"."""
    names, m = doc["names"], doc["method"]
    if m == "epu_name":
        c = epu_class(path)
        return c if c is not None else "other"
    if m == "beam_shift" and doc.get("centres"):
        from .optics import beam_shift
        s = beam_shift(path)
        if s is None:
            return "no metadata"
        c = np.asarray(doc["centres"], np.float64)
        return names[int(((c - np.asarray(s)) ** 2).sum(1).argmin())]
    if m == "relion" and doc.get("source") and os.path.isfile(doc["source"]):
        src = doc["source"]
        key = (src, os.path.getmtime(src))
        if key not in _STARS:
            _STARS.clear()
            _STARS[key] = read_relion(src)
        nm = _STARS[key]["by_stem"].get(normal_stem(path))
        return nm if nm in names else "unmatched"
    return names[0]


def movie_groups(project, movie_ids) -> dict | None:
    """The beam-tilt groups of these movies from their Import jobs: {"group": (n,) index into "names", "names",
    "optics": per group the RELION values given or {}, "methods": the rules}, or None when no Import job of them has
    groups (made before they existed). Group names are shared across Import jobs (the same EPU class or RELION group
    is one group); a movie of an Import job without groups goes to a group of its own job ("jNNN")."""
    ids = np.asarray(movie_ids, np.int64).reshape(-1)
    if not len(ids):
        return None
    mv = project.movies().set_index("id")
    have = mv.index.isin(ids)
    mv = mv[have]
    docs = {int(j): load(project, int(j)) for j in mv["import_job"].dropna().unique()}
    if not any(d is not None for d in docs.values()):
        return None
    names, optics, methods = [], [], set()
    out = np.zeros(len(ids), np.int64)
    pos = {}
    for jid, doc in docs.items():
        if doc is not None:
            pos[jid] = {int(m): int(g) for m, g in zip(doc["movie_id"], doc["group"])}
            methods.add(doc["method"])
    for i, m in enumerate(ids):
        if m not in mv.index:
            nm, opt = "unknown", {}
        else:
            jid = int(mv.at[m, "import_job"])
            doc = docs.get(jid)
            if doc is None:
                nm, opt = f"j{jid:03d}", {}
            else:
                g = pos[jid].get(int(m))
                opts = doc.get("optics") or [{}] * len(doc["names"])
                if g is None:                     # (added later: its group by the job's rule, by name)
                    nm = _place(doc, mv.at[m, "path"])
                    opt = opts[doc["names"].index(nm)] if nm in doc["names"] else {}
                else:
                    nm, opt = doc["names"][g], opts[g]
        if nm not in names:
            names.append(nm)
            optics.append(opt or {})
        out[i] = names.index(nm)
    return dict(group=out, names=names, optics=optics, methods=sorted(methods))


# --------------------------------------------------------------------------------------------- particles
def particle_groups(project, ex, uid, mov, mode: str = "auto", n_groups: int = 0, log=print) -> dict:
    """Exposure groups of particles for CtfRefine: {"group": (N,) 0..G-1, "names", "optics": per group the RELION
    optics values given (beam tilt, odd Zernike ...) or {}, "source"}. mode: auto = the particles' own optics groups
    (an imported set's rlnOpticsGroup / beam-tilt classes) when they have several, else their movies' Import groups,
    else (or n_groups > 0) the beam shifts in the movies' metadata by k-means (n_groups; 0 = tight clusters: as
    CtfRefine did before groups existed); particles / import / beam_shift: only that source; one: one group."""
    from .optics import assign_exposure_groups
    uid = np.asarray(uid, np.int64)
    mov = np.asarray(mov, np.int64)
    N = len(uid)
    mode = str(mode or "auto").lower()
    one = dict(group=np.zeros(N, np.int64), names=["1"], optics=[{}], source="one group")
    if mode == "one":
        return one
    if mode in ("auto", "particles") and not (mode == "auto" and n_groups):
        r = _imported_groups(project, ex, uid)
        if r is not None and (len(r["names"]) > 1 or mode == "particles"):
            return r
        if mode == "particles":
            return one
    if mode in ("auto", "import") and not (mode == "auto" and n_groups):
        um, inv = np.unique(mov, return_inverse=True)
        r = movie_groups(project, um)
        if r is not None:
            return _compact(r["group"][inv], r["names"], r["optics"], "Import: " + ", ".join(
                _METHOD_TEXT.get(m, m) for m in r["methods"]))
        if mode == "import":
            return one
    if mode in ("auto", "epu_name") and not (mode == "auto" and n_groups):
        r = _epu_groups(project, mov)          # movies of an Import job made before groups existed: read their names
        if r is not None:
            return r
        if mode == "epu_name":
            return one
    um, inv = np.unique(mov, return_inverse=True)
    g = assign_exposure_groups([project.movie(int(m))["path"] for m in um], n_groups)
    if len(np.unique(g)) < 2:
        return dict(one, source="one group (no beam shifts in the movies' metadata)")
    return _compact(g[inv], [str(i + 1) for i in range(int(g.max()) + 1)], [{}] * (int(g.max()) + 1),
                    "beam shifts (k-means)")


def _epu_groups(project, mov) -> dict | None:
    """Groups from the movies' EPU file names (epu_class), when every movie has one and they give >= 2 classes."""
    import os
    um, inv = np.unique(np.asarray(mov, np.int64), return_inverse=True)
    cls = [epu_class(os.path.basename(str(project.movie(int(m))["path"]))) for m in um]
    if any(c is None for c in cls) or len(set(cls)) < 2:
        return None
    names = sorted(set(cls), key=lambda c: (len(c), c))
    idx = {c: i for i, c in enumerate(names)}
    g = np.array([idx[c] for c in cls], np.int64)[inv]
    return _compact(g, names, [{}] * len(names), "EPU file names (read from the movies; their Import job has no groups)")


def _compact(g, names, optics, source) -> dict:
    """Groups numbered 0..G-1 in name order of those present."""
    used, inv = np.unique(np.asarray(g, np.int64), return_inverse=True)
    return dict(group=inv.astype(np.int64), names=[names[i] for i in used], optics=[optics[i] or {} for i in used],
                source=source)


def _imported_groups(project, ex, uid) -> dict | None:
    """The optics groups an imported particle set carries (ImportParticles: column optics_group, the input's optics
    table in the Extract job's params), or None."""
    if ex is None:
        return None
    ex = project.job(ex)
    ext = ex if ex.type == "Extract" else project.ancestor(ex, "Extract")
    if ext is None:
        return None
    given = ext.params.get("optics_groups") or []
    if "optics_group" not in project.table(ext, "particles").columns:
        if len(given) != 1:                     # one imported group has no column: every particle is in it
            return None
        given = [dict(given[0], rlnOpticsGroup=1)]
        og = np.ones(len(np.asarray(uid)), np.int64)
    else:
        from .export import _column_from
        og = np.asarray(_column_from(project, ext, uid, "optics_group"), np.float64)
        og = np.where(np.isfinite(og), og, 1).astype(np.int64)
    rows = {int(r.get("rlnOpticsGroup", i + 1)): r for i, r in enumerate(given)}
    keys = sorted(np.unique(og).tolist())
    names = [str(rows.get(k, {}).get("rlnOpticsGroupName") or f"opticsGroup{k}") for k in keys]
    optics = [{c: rows[k][c] for c in RELION_OPTICS if k in rows and rows[k].get(c) is not None} for k in keys]
    return dict(group=np.searchsorted(keys, og).astype(np.int64), names=names, optics=optics,
                source="the particles' optics groups")


def relion_rows(base: dict, names: list, optics: list) -> list:
    """RELION optics-table rows, one per group (rlnOpticsGroup from 1, named after the group; the values a RELION star
    gave), from a base row."""
    return [dict(base, rlnOpticsGroup=i + 1, rlnOpticsGroupName=str(nm), **{k: v for k, v in (o or {}).items()
                                                                          if k in RELION_OPTICS})
            for i, (nm, o) in enumerate(zip(names, optics))]


# --------------------------------------------------------------------------------------------- figure
def figure(path, doc: dict, title_: str):
    from .plotstyle import themed
    return themed(_draw)(path, doc, title_)


def _draw(path, doc, title_):
    """Beam-shift positions coloured by group (each group's number at its centre), or movies per group without
    shifts; beside them the movies per group."""
    from .plotstyle import T, grid_y, note, plt, title
    names, g = doc["names"], np.asarray(doc["group"], np.int64)
    x = np.array([np.nan if v is None else v for v in doc["shift_x"]], np.float64)
    y = np.array([np.nan if v is None else v for v in doc["shift_y"]], np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    # 8.4 x 4 in: the Import page shows it in a card ~700 px wide; at 12 x 5.2 in its text was 6-7 px there
    fig, ax = plt.subplots(1, 2, figsize=(8.4, 4.0), gridspec_kw=dict(width_ratios=(1.25, 1)))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.8, bottom=0.14, wspace=0.32)
    a = ax[0]
    marks = ("o", "s", "^", "D", "v", "P")
    if ok.any():
        span = float(max(np.ptp(x[ok]), np.ptp(y[ok]), 1e-12))
        for i, nm in enumerate(names):
            k = ok & (g == i)
            if not k.any():
                continue
            c = T.series[i % len(T.series)]
            a.scatter(x[k], y[k], s=14, color=c, marker=marks[(i // len(T.series)) % len(marks)], alpha=0.75,
                      label=f"{i + 1}: {nm}")
            a.text(float(np.median(x[k])), float(np.max(y[k])) + 0.025 * span, str(i + 1), color=T.ink2, fontsize=9,
                   ha="center", va="bottom")
        a.set(xlabel="beam shift x", ylabel="beam shift y", title="Beam-shift positions by group")
        a.set_aspect("equal", adjustable="datalim")
        if len(names) <= 16:
            a.legend(fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, markerscale=1.5)
        if ok.sum() < len(x):
            note(a, f"{int(ok.sum()):,} of {len(x):,} movies with a beam shift read", "lower right")
    else:
        a.text(0.5, 0.5, "no beam / image shifts in the movies' metadata\n(EPU .xml, SerialEM .mdoc)",
               transform=a.transAxes, ha="center", va="center", color=T.ink2)
        a.set(xticks=[], yticks=[], title="Beam-shift positions")
    b = ax[1]
    cnt = np.bincount(g, minlength=len(names))
    b.bar(np.arange(1, len(names) + 1), cnt, color=T.series[0], width=0.8)
    b.set(xlabel="group", ylabel="movies", title="Movies per group")
    if len(names) <= 24:
        b.set_xticks(np.arange(1, len(names) + 1))
    grid_y(b)
    title(fig, "Beam-tilt groups", title_)
    fig.savefig(path)
    plt.close(fig)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The volume explorer's data (web/latent.js, latent_api.py): a heterogeneity job's per-particle latent coordinates and
the map at any point of that latent space, for a page that shows the particles as a scatter plot and recomputes the map
as the pointer moves over it.

One interface for every heterogeneity model, a provider per job type (PROVIDERS):

    info(project, job)            what the page needs: the axes (each latent dimension with its reproducibility), the
                                  per-particle columns (coordinates, labels, values), how the map at a point is made
    points(project, job)          the per-particle columns: {"uid": int64, key: float32, ...}, rows in one fixed order
    volume(project, job, z)       the map at the latent point z (np.float32 (b, b, b), pixel size)
    basis(project, job, size)     linear models only: mean + K modes as one payload (gallery-style bytes) that the browser
                                  combines itself, so moving over the scatter needs no request
    path_job(project, job, pts)   a job that writes the maps along a path (a ChimeraX volume series)

Modes3D (and ModeMaps, which reads its Modes3D job) is linear - map(z) = mean + sum_k z_k sd_k u_k (modes.py: z in prior
standard deviations, u_k unit-norm, sd_k the model's standard deviation along u_k) - and is computed in the browser. A
nonlinear model (a decoder network) sets `browser` False in its info and serves volume(); the page then asks
/api/project/latent/volume for the map at the pointer, debounced. This module's providers show the
interface for a new one.
"""
from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import struct
import threading

import numpy as np

VERSION = 1
MAX_BROWSER_MODES = 7           # the browser holds mean + 7 modes as the 8 channels of two RGBA textures (volume.js)
PROVIDERS: dict = {}            # job type -> provider


def register(job_type: str):
    def deco(cls):
        PROVIDERS[job_type] = cls()
        return cls
    return deco


def provider_of(job):
    p = PROVIDERS.get(job.type)
    if p is None:
        raise ValueError(f"{job.name} ({job.type}) has no latent space to explore")
    return p


def wants(project, job) -> bool:
    p = PROVIDERS.get(job.type)
    try:
        return bool(p and job.status == "finished" and p.wants(project, job))
    except (OSError, KeyError, ValueError):
        return False


def b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


_points_cache: collections.OrderedDict = collections.OrderedDict()
_cache_lock = threading.Lock()


def _table_sig(project, job, name="particles") -> str:
    d = os.path.join(project.job(job).path, name)
    try:
        st = os.stat(os.path.join(d, "index.json"))
        return f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        try:
            return str(os.stat(d).st_mtime_ns)
        except OSError:
            return ""


def points(project, job) -> dict:
    """provider.points, kept in memory per job and table version (a few for the page's requests: info, select)."""
    job = project.job(job)
    key = (project.root, job.id, _table_sig(project, job))
    with _cache_lock:
        if key in _points_cache:
            _points_cache.move_to_end(key)
            return _points_cache[key]
    got = provider_of(job).points(project, job)
    with _cache_lock:
        _points_cache[key] = got
        while len(_points_cache) > 6:
            _points_cache.popitem(last=False)
    return got


def info(project, job) -> dict:
    """The page's first request: provider.info with the point columns (base64 float32, rows in points' order)."""
    job = project.job(job)
    prov = provider_of(job)
    d = prov.info(project, job)
    pts = points(project, job)
    n = len(pts["uid"])
    from .filtersel import value_label
    have = {c["key"] for c in d["columns"]}
    d["columns"] += [dict(key=k, label=value_label(k), kind="value") for k in pts if k != "uid" and k not in have]
    cols = {}
    for c in d["columns"]:
        v = pts.get(c["key"])
        if v is None:
            continue
        v = np.asarray(v, np.float32)
        cols[c["key"]] = b64(v)
        if c.get("kind") != "category":
            f = v[np.isfinite(v)]
            c["range"] = [float(np.percentile(f, 0.5)), float(np.percentile(f, 99.5))] if f.size else [0.0, 1.0]
            c["mean"] = float(f.mean()) if f.size else 0.0
            c["sd"] = float(f.std()) if f.size else 0.0
        else:
            c["categories"] = sorted({int(x) for x in np.unique(v[np.isfinite(v)])})
    d["columns"] = [c for c in d["columns"] if c["key"] in cols]
    for a in d["axes"]:
        c = next((c for c in d["columns"] if c["key"] == a["key"]), None)
        if c:
            a.update(range=c["range"], mean=c["mean"], z_sd=round(c["sd"], 4))
    try:                                             # the artefact check's verdict per mode (modecheck), if there is one
        from . import modecheck
        if not hasattr(prov, "modes_job"):           # modecheck reads a linear model's mode_k columns
            raise KeyError("no modes")
        own = job if job.type == "Modes3D" or (project.summary_of(job).get("kind") in ("clusters", "bins")) \
            else prov.modes_job(project, job)        # a series / path: its Modes3D job's check
        chk = modecheck.peek(project, own)
        by = {r["name"].replace(" ", "_"): r for r in (chk or {}).get("rows") or []}
        for a in d["axes"]:
            if a["key"] in by:
                a["artefact"] = by[a["key"]]
        d["artefact_check"] = dict(job=own.name, ready=chk is not None, flagged=(chk or {}).get("flagged", 0))
    except (OSError, ValueError, KeyError):
        d["artefact_check"] = None
    d.update(version=VERSION, job=job.name, type=job.type, n=n, points=cols, dtype="float32")
    return d


def values(project, job, col: str) -> np.ndarray:
    """One more per-particle value (filtersel.Values of the job: the particle's own numbers - defocus, pick score, CTF
    fit, ...) in points' row order; NaN where a particle has none."""
    from .filtersel import Values
    job = project.job(job)
    pts = points(project, job)
    if col in pts and col != "uid":                 # a column of the job's own table
        return np.asarray(pts[col], np.float32)
    from .tomo_class2d import is_tomo
    if is_tomo(project, job):                       # subtomograms: their tilt series, depth, defocus, ...
        tv = _tomo_values(project, job)
        if col not in tv:
            raise ValueError(f"{col}: not a value of these subtomogram particles ({', '.join(tv) or 'none'})")
        return tv[col][1]
    src = provider_of(job).values_source(project, job)
    v = Values(project, src)
    x = np.asarray(v[col], np.float64)
    uid = np.asarray(v.uids, np.int64)
    o = np.argsort(uid)
    pos = np.searchsorted(uid[o], pts["uid"]).clip(0, max(len(o) - 1, 0))
    ok = (uid[o[pos]] == pts["uid"]) if len(o) else np.zeros(len(pts["uid"]), bool)
    out = np.full(len(pts["uid"]), np.nan, np.float32)
    out[ok] = x[o[pos[ok]]]
    return out


_TOMO_VALUES: dict = {}


def _tomo_values(project, job) -> dict:
    """The per-particle values of subtomogram particles that the artefact check uses (tomo_modes.covariates: tilt
    series and its order, defocus of the lowest tilt, depth, number of tilt images, that view's tilt, pose fit), in
    points' row order: {key: (label, float32 values)}; computed once per job (the latent pages' Colour menu)."""
    from . import tomo_modes
    pts = points(project, job)
    uid = np.asarray(pts["uid"], np.int64)
    # the particle table's version and its rows in order (count and sum were the same for a reordered table, whose
    # colours then went to the wrong points)
    key = (project.root, job.id, _table_sig(project, job), hashlib.sha1(uid.tobytes()).hexdigest())
    if key not in _TOMO_VALUES:
        out = {}

        def put(k, label, kind, vals, **kw):
            a = np.asarray(vals, np.float64)
            if a.ndim == 1:                         # (the 2D viewing direction is the check's, not a colour)
                lab = label.removeprefix("the ")
                out[k] = (lab[:1].upper() + lab[1:], a.astype(np.float32))
        modes_job = provider_of(job).modes_job(project, job) if hasattr(provider_of(job), "modes_job") else job
        try:
            tomo_modes.covariates(project, modes_job, uid, put, [])
        except (KeyError, OSError, ValueError):
            pass
        if len(_TOMO_VALUES) > 32:
            _TOMO_VALUES.clear()
        _TOMO_VALUES[key] = out
    return _TOMO_VALUES[key]


def value_columns(project, job) -> list[dict]:
    """The particle values values() can give for this job (name and plain label), latent columns left out."""
    from .filtersel import Values, value_label
    from .tomo_class2d import is_tomo
    job = project.job(job)
    if is_tomo(project, job):
        skip = set(points(project, job))
        return [dict(key=k, label=lab) for k, (lab, _) in _tomo_values(project, job).items() if k not in skip]
    try:
        v = Values(project, provider_of(job).values_source(project, job))
        names = [c for c in v.columns if c != "uid"]
    except (ValueError, KeyError, OSError):
        return []
    skip = {c["key"] for c in provider_of(job).info(project, job)["columns"]} | set(points(project, job))
    return [dict(key=c, label=value_label(c)) for c in names if c not in skip and not c.startswith("mode_")]


def volume_file(project, job, z) -> str:
    """The map at latent point z written as an MRC in the job's data folder (data/NNN/latent/, the newest 16 kept), for
    the 3D viewer's payload (/api/project/latent/volume) and for opening in ChimeraX."""
    job = project.job(job)
    z = [round(float(x), 4) for x in z]
    prov = provider_of(job)
    # with the header origin of the job's own maps (a region's frame): else the file opened the region's offset away
    # from the job's mean and series. The origin is part of the file's key: a file kept from before (written with
    # origin 0) is not served again
    org = prov.origin(project, job) if hasattr(prov, "origin") else None
    key = [job.id, z] + ([[round(float(x), 3) for x in org]] if org is not None else [])
    h = hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]
    d = os.path.join(project.root, "data", f"{job.id:03d}", "latent")
    path = os.path.join(d, f"z_{h}.mrc")
    if not os.path.exists(path):
        from .maputil import write_mrc
        v, apix = prov.volume(project, job, z)
        os.makedirs(d, exist_ok=True)
        write_mrc(path, v, apix, origin_a=org)
        old = sorted((f for f in os.listdir(d) if f.startswith("z_") and f.endswith(".mrc")),
                     key=lambda f: os.path.getmtime(os.path.join(d, f)))
        for f in old[:max(0, len(old) - 16)]:
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass
    return path


def select(project, job, rows=None, uids=None, label: str = "", reconstruct: bool = False, note: str = "") -> dict:
    """A Select job of the chosen particles (rows: indices into points' order, or uids), the others its rejected ones;
    reconstruct: also queue a Reconstruct of them at the poses the latent model was solved at."""
    job = project.job(job)
    prov = provider_of(job)
    pts = points(project, job)
    allu = np.asarray(pts["uid"], np.int64)
    copies = None
    if rows is not None:
        r = np.asarray(rows, np.int64)
        if r.size and (r.min() < 0 or r.max() >= len(allu)):
            raise ValueError("rows outside the particles of this job")
        chosen = np.unique(allu[r])
        cp = prov.copies(project, job) if hasattr(prov, "copies") else None
        if cp is not None and len(cp) == len(allu) and (cp > 0).any():     # rows of symmetry copies: those chosen
            copies = (allu[r], cp[r])
    else:
        chosen = np.intersect1d(np.asarray(uids or [], np.int64), allu)
    if not len(chosen):
        raise ValueError("no particles chosen")
    src = prov.particles_job(project, job)
    from .jobs_class2d import copies_file
    sel = project.select(src, chosen, label=label or f"latent{len(chosen)}_of{job.id:03d}",
                         note=note or f"{len(chosen):,} of {len(allu):,} particles chosen on the latent coordinates of "
                                      f"{job.name}", inputs=(job,), rejected=np.setdiff1d(allu, chosen),
                         before_finish=None if copies is None else (lambda j: copies_file(project, j, *copies)))
    project.update_params(sel, latent_of=job.id)
    out = dict(job=sel.name, particles=int(len(chosen)), of=int(len(allu)))
    if copies is not None:
        # a latent job over symmetry-expanded rows: a point is one copy of a particle. The Select holds each chosen
        # particle once and the copies chosen beside it (jobs.write_selected_copies, as a class choice on expanded
        # copies), so a job taking it with the expanded poses - the Reconstruct below - uses these copies only.
        # Without it every copy of a chosen particle came back, the ones in the other states too. (Written by
        # project.select before the Select is finished: copies_file)
        out["copies"] = int(len(copies[0]))
    if reconstruct:
        from .scheduler import queue_job
        from .tomo_class2d import is_tomo
        poses = prov.poses_job(project, job)
        if is_tomo(project, src):                   # subtomograms: their tilt stacks at the poses
            sym = str((poses.params if poses else {}).get("sym") or "C1")
            rj = queue_job(project, "TomoReconstructParticle", {"stacks": sel.id}, {"sym": sym},
                           f"latent_of{job.id:03d}")
        else:
            rj = queue_job(project, "Reconstruct", {"particles": sel.id, **({"poses": poses.id} if poses else {})},
                           {}, f"latent_of{job.id:03d}")
        out["reconstruct"] = rj.name
    return out


def path_job(project, job, pts, n_frames: int = 20, label: str = "") -> dict:
    """The provider's job that writes the maps along a path of latent points (queued)."""
    job = project.job(job)
    pts = [[float(x) for x in p] for p in pts]
    if len(pts) < 2:
        raise ValueError("a path needs two points or more")
    return provider_of(job).path_job(project, job, pts, int(n_frames), label)


def path_text(pts) -> str:
    """Latent points as the ModeMaps `path` setting: 'z1 z2 z3; z1 z2 z3; ...'."""
    return "; ".join(" ".join(f"{float(x):.4g}" for x in p) for p in pts)


def parse_path(text: str, dims: int) -> np.ndarray:
    """The ModeMaps `path` setting as points (n, dims): missing coordinates 0, extra ones an error."""
    rows = []
    for part in str(text or "").replace("\n", ";").split(";"):
        part = part.replace(",", " ").strip()
        if not part:
            continue
        v = [float(x) for x in part.split()]
        if len(v) > dims:
            raise ValueError(f"path point {part!r} has {len(v)} coordinates: the job has {dims} modes")
        rows.append(v + [0.0] * (dims - len(v)))
    if len(rows) < 2:
        raise ValueError("path: two points or more, 'z1 z2 ...; z1 z2 ...'")
    return np.asarray(rows, np.float64)


def resample_path(p: np.ndarray, n: int) -> np.ndarray:
    """n points evenly spaced along the polyline p (by length), its ends kept (web/latentgeom.js resamplePath)."""
    p = np.asarray(p, np.float64)
    seg = np.sqrt((np.diff(p, axis=0) ** 2).sum(1))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(p[:1], n, 0)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(p.shape[1])], 1)


# --------------------------------------------------------------------------------------------- Modes3D (linear)
class _Linear:
    """Modes3D and ModeMaps: mean + sum z_k sd_k u_k, the modes shown low-passed to where their halves agree (as the
    job's figures and series)."""

    def modes_job(self, project, job):
        return job

    def wants(self, project, job) -> bool:
        v = self.modes_job(project, job)
        return bool(v.find("mean.mrc") and v.find("mode_01.mrc"))

    def particles_job(self, project, job):
        return project.job(self.modes_job(project, job).params["particles"])

    def poses_job(self, project, job):
        p = self.modes_job(project, job).params.get("poses")
        return project.job(p) if p not in (None, "", 0) else None

    def values_source(self, project, job):
        return job

    def _modes(self, project, job) -> list:
        return project.summary_of(self.modes_job(project, job)).get("modes") or []

    def axes(self, project, job) -> list:
        from .modes import REPRODUCIBLE
        out = []
        for m in self._modes(project, job):
            cc = m.get("half_cc")
            out.append(dict(key=f"mode_{m['mode']}", label=f"Mode {m['mode']}", sd=m.get("sd"),
                            sd_rel=m.get("sd_rel_mean"), half_cc=cc, status=m.get("status"),
                            reproducible=None if cc is None else bool(cc >= REPRODUCIBLE),
                            display_res_a=m.get("display_res_a")))
        return out

    def info(self, project, job) -> dict:
        from .modes import REPRODUCIBLE
        v = self.modes_job(project, job)
        s = project.summary_of(v)
        ax = self.axes(project, job)
        cols = [dict(key=a["key"], label=a["label"], kind="latent") for a in ax]
        cols += [dict(key="scale", label="contrast scale", kind="value"), dict(key="half", label="half set", kind="category")]
        poses = self.poses_job(project, job)
        return dict(provider="modes3d", kind="linear", browser=True, dims=len(ax), axes=ax, columns=cols,
                    modes_job=v.name, reproducible_cc=REPRODUCIBLE, filter_res_a=s.get("filter_res_a"),
                    particles=self.particles_job(project, job).name, poses=poses.name if poses else None,
                    model="map(z) = mean + Σ z_k · sd_k · u_k  (z in standard deviations of the prior)",
                    mean=project.rel(v.find("mean.mrc")), browser_modes=min(len(ax), MAX_BROWSER_MODES))

    def _half(self, project, job, uid: np.ndarray) -> np.ndarray | None:
        from .tomo_class2d import is_tomo
        if is_tomo(project, job):               # subtomograms: the Modes3D job's own table has each particle's half
            try:                                # (0 / 1; the tilt-stack jobs keep theirs with their poses)
                t = project.table(self.modes_job(project, job), "particles").read(["uid", "half"])
            except (KeyError, OSError, ValueError):
                return None
        else:
            # the Modes3D job's own split when its table has it: the half solves ran on that one, which is not the
            # poses job's when those poses had no halves or their filaments were split again (jobs before it was
            # written: the poses job's, as before)
            t = None
            try:
                v = self.modes_job(project, job)
                if "half" in project.table(v, "particles").columns:
                    t = project.table(v, "particles").read(["uid", "half"])
            except (KeyError, OSError, ValueError):
                t = None
            if t is None or "half" not in t:
                q = self.poses_job(project, job)
                if q is None:
                    return None
                try:
                    t = project.table(q, "particles").read(["uid", "half"])
                except (KeyError, OSError, ValueError):
                    return None
        if "half" not in t or not len(t["uid"]):
            return None
        u = np.asarray(t["uid"], np.int64)
        o = np.argsort(u)
        pos = np.searchsorted(u[o], uid).clip(0, max(len(o) - 1, 0))
        ok = u[o[pos]] == uid
        out = np.full(len(uid), np.nan, np.float32)
        out[ok] = np.asarray(t["half"], np.float32)[o[pos[ok]]] + 1
        return out

    def points(self, project, job) -> dict:
        t = project.table(job, "particles").read()
        uid = np.asarray(t["uid"], np.int64)
        out = dict(uid=uid)
        for k, v in t.items():                  # every number of the job's own table (coordinates, cls, prob_k, ...)
            if k not in ("uid", "movie", "half", "copy") and np.asarray(v).dtype.kind in "fiub":
                out[k] = np.asarray(v, np.float32)
        if "half" in t:
            out["half"] = np.asarray(t["half"], np.float32) + 1
        else:
            h = self._half(project, job, uid)
            if h is not None:
                out["half"] = h
        return out

    def copies(self, project, job) -> np.ndarray | None:
        """Each point's symmetry copy number, in points' row order (the table points reads); None: whole particles."""
        try:
            t = project.table(job, "particles")
            if "copy" not in t.columns:
                return None
            return np.asarray(t.read(["copy"])["copy"], np.int64)
        except (KeyError, OSError, ValueError):
            return None

    def _arrays(self, project, job):
        """mean, unit-norm modes (display-filtered), sd, mask, pixel size."""
        from .maputil import read_mrc
        from .modes import lowpass_modes
        v = self.modes_job(project, job)
        ms = self._modes(project, job)
        mean, apix = read_mrc(v.find("mean.mrc"))
        basis = np.stack([read_mrc(v.find(f"mode_{m['mode']:02d}.mrc"))[0] for m in ms])
        filt = float(project.summary_of(v).get("filter_res_a") or 8.0)
        basis = lowpass_modes(basis, apix, [m.get("display_res_a") or filt for m in ms], filt)
        sd = np.asarray([float(m["sd"]) for m in ms])
        mask = read_mrc(v.find("mask.mrc"))[0] if v.find("mask.mrc") else None
        return mean, basis, sd, mask, apix

    def volume(self, project, job, z):
        mean, basis, sd, _, apix = self._arrays(project, job)
        z = np.asarray(list(z)[:len(sd)] + [0.0] * max(0, len(sd) - len(z)), np.float64)
        return (mean + np.tensordot(z * sd, basis, 1)).astype(np.float32), apix

    def origin(self, project, job):
        """The header origin of the job's maps (x, y, z A; modes.map_origin of the mean), None when zero."""
        from .modes import map_origin
        return map_origin(self.modes_job(project, job).find("mean.mrc"))

    def basis(self, project, job, size: int = 160) -> bytes:
        return basis_payload(*self._arrays(project, job), size=size,
                             names=["mean"] + [a["label"] for a in self.axes(project, job)])

    def path_job(self, project, job, pts, n_frames, label):
        from .scheduler import queue_job
        v = self.modes_job(project, job)
        j = queue_job(project, "ModeMaps", {"modes3d": v.id},
                      dict(kind="path", path=path_text(pts), n_frames=max(2, min(int(n_frames), 200))), label)
        return dict(job=j.name, status=j.status)


@register("Modes3D")
class Modes3DProvider(_Linear):
    pass


@register("ModeMaps")
class ModeMapsProvider(_Linear):
    """ModeMaps: its own table where it has one (clusters / bins: the coordinates with cls, prob_k, half, fit), else (a
    series / path) its Modes3D job's; maps from the Modes3D job."""

    def modes_job(self, project, job):
        return job if job.type == "Modes3D" else project.job(job.params["modes3d"])   # (points pass the Modes3D job)

    def values_source(self, project, job):
        return job if project.summary_of(job).get("kind") in ("clusters", "bins") else self.modes_job(project, job)

    def info(self, project, job) -> dict:
        d = super().info(project, job)
        s = project.summary_of(job)
        d["mode_maps"] = dict(kind=s.get("kind"), modes=s.get("modes"))
        if s.get("kind") in ("clusters", "bins"):
            d["columns"].insert(len(d["axes"]), dict(key="cls", label="cluster" if s["kind"] == "clusters" else "bin",
                                                     kind="category"))
            d["classes"] = [dict(cls=r["cls"], particles=r.get("particles"), share=r.get("share"),
                                 resolution_a=r.get("resolution_a"), centre=r.get("coordinates_mean"),
                                 map=project.rel(job.find(f"class{r['cls']:02d}_map.mrc"))
                                 if job.find(f"class{r['cls']:02d}_map.mrc") else None)
                            for r in s.get("class_table") or []]
            if s.get("bin_edges"):
                d["mode_maps"]["bin_edges"] = s["bin_edges"]
        if s.get("kind") == "path":
            d["path"] = s.get("path_points")
        return d

    def copies(self, project, job) -> np.ndarray | None:
        s = project.summary_of(job)                 # (the table points reads: its own, or its Modes3D job's)
        return super().copies(project, job if s.get("kind") in ("clusters", "bins") else self.modes_job(project, job))

    def points(self, project, job) -> dict:
        s = project.summary_of(job)
        if s.get("kind") not in ("clusters", "bins"):
            return super().points(project, self.modes_job(project, job))
        out = super().points(project, job)
        if "cls" in out:
            out["cls"] = page_classes(out["cls"], s, legacy=lambda c: _modemaps_legacy(c, s))
        return out


def _modemaps_legacy(c: np.ndarray, s: dict) -> np.ndarray:
    """A ModeMaps job without cls_base: tables were written 0-based or (older) 1-based, told apart by the smallest
    label (a 0-based table whose first class is empty reads 1-based: the ambiguous case these jobs keep)."""
    first = min((r["cls"] for r in s.get("class_table") or []), default=1)
    return c + 1 if len(c) and c.min() == first - 1 else c


def page_classes(cls: np.ndarray, summ: dict, legacy) -> np.ndarray:
    """A class job's table labels as the page's 1-based class numbers (0: none). Jobs whose summary says cls_base 0
    (ModeMaps) are converted exactly, whatever classes are empty; older jobs, written 0- or
    1-based without saying which, by the base their class table's particle counts fit (_base_by_counts), else through
    legacy (their earlier reading)."""
    c = np.asarray(cls)
    base = 0 if (summ or {}).get("cls_base") == 0 else _base_by_counts(c, summ)
    if base == 0:
        return np.where(c >= 0, c + 1, 0).astype(c.dtype)
    if base == 1:
        return np.where(c >= 1, c, 0).astype(c.dtype)
    return legacy(c)


def _base_by_counts(c: np.ndarray, summ: dict) -> int | None:
    """The label base (0 or 1) of an unmarked table, from its class table's particle counts: the one base under which
    every class k holds exactly its `particles` rows (label k - 1 + base); None when neither or both fit (then the
    earlier reading). An old ModeMaps with bin 1 empty (0-based labels 1, 2, counts 0 / 3 / 3) read as bins 1 and 2
    beside cards 2 and 3."""
    rows = [(int(r["cls"]), int(r["particles"])) for r in (summ or {}).get("class_table") or []
            if r.get("cls") is not None and r.get("particles") is not None]
    if not rows or not len(c):
        return None
    c = np.asarray(c).astype(np.int64)
    fit = [b for b in (0, 1) if all(int((c == k - 1 + b).sum()) == n for k, n in rows)]
    return fit[0] if len(fit) == 1 else None


# ------------------------------------------------------------------------------------------- the browser payload
def basis_payload(mean: np.ndarray, basis: np.ndarray, sd: np.ndarray, mask=None, apix: float = 1.0, size: int = 160,
                  names=None) -> bytes:
    """mean + modes for the browser (volume.js loadMulti, kind "linear"): cropped to the particle's cube and
    downsampled as gallery.compare_payload, each channel quantised to 8 bits in its own range (lo, hi: value = lo + q
    (hi - lo), q = byte / 255): channel 0 the mean, 1..K the unit-norm modes (K <= MAX_BROWSER_MODES). The header's sd
    (per mode) and level (the mean's clean level) let the page form any map(z) = mean + sum z_k sd_k u_k and its field
    (web/latentgeom.js weights). Binary: JSON header length, header, ceil(n / 4) blocks of uint8 RGBA (z, y, x, 4)."""
    from scipy import ndimage

    from .gallery import _clean_level, _coarse_look, _cube, _downsample
    K = min(len(basis), MAX_BROWSER_MODES)
    look = _coarse_look(mean, False)
    # the cube: the mean's particle plus where the modes reach (a domain that moves out of the mean's body)
    reach = look["reach"]
    if mask is not None and mask.shape == mean.shape:
        on = np.argwhere(_downsample(mask, 128) > 0.05)
        if len(on):
            c = (np.array(_downsample(mask, 128).shape) - 1) / 2
            reach = max(reach, float(np.sqrt((((on - c) / 64.0) ** 2).sum(1)).max()))
    cut = _cube(mean.shape, min(1.0, reach))
    crop = max(sl.stop - sl.start for sl in cut)
    chans = [_downsample(mean[cut], size)] + [_downsample(basis[k][cut], size) for k in range(K)]
    n_sh = max(chans[0].shape)
    apix_d = apix * crop / n_sh
    m = chans[0]
    lvl0 = look["level"]
    lvl, _ = _clean_level(m, lvl0, 0.5 * lvl0, float(np.percentile(m, 99.9)))
    lo = [float(min(np.percentile(m, 0.5), 0.0))] + [-float(np.abs(c).max()) or -1e-12 for c in chans[1:]]
    hi = [float(np.percentile(m, 99.995))] + [float(np.abs(c).max()) or 1e-12 for c in chans[1:]]
    q = [np.clip((c - a) / max(b - a, 1e-30), 0, 1) for c, a, b in zip(chans, lo, hi)]
    n = len(q)
    groups = (n + 3) // 4
    blocks = []
    for g in range(groups):
        rgba = np.zeros(chans[0].shape + (4,), np.uint8)
        for c in range(4):
            k = 4 * g + c
            if k < n:
                rgba[..., c] = np.round(q[k] * 255).astype(np.uint8)
        blocks.append(rgba.tobytes(order="C"))
    on = np.argwhere(ndimage.binary_opening(m >= lvl))
    head = dict(kind="linear", shape=list(chans[0].shape), apix=apix_d, apix_file=apix, box=max(mean.shape), crop=crop,
                crop_start=[int(sl.start) for sl in cut], crop_size=[int(sl.stop - sl.start) for sl in cut], n=n,
                names=list(names or ["mean"] + [f"Mode {k + 1}" for k in range(K)])[:n], lo=lo, hi=hi,
                levels=[float(lvl)] + [0.0] * K, level=float(lvl), sd=[float(x) for x in sd[:K]], modes=K,
                modes_total=int(len(basis)))
    if len(on):
        c = (np.array(m.shape) - 1) / 2
        head["extent"] = round(float(np.sqrt((((on - c) / (max(m.shape) / 2)) ** 2).sum(1)).max()), 3)
    h = json.dumps(head).encode()
    return struct.pack("<I", len(h)) + h + b"".join(blocks)

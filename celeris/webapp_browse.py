# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: the file browser and what it finds - particle files and their counts (peek), cryoSPARC and RELION projects
and their jobs (discover), a Celeris project's card (project_info), the project folders under a directory
(project_dirs) - and the user's lists of projects and recent inputs (Projects, Recent). Moved from webapp.py.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time

import numpy as np

from . import pathmap

__all__ = ('INFO_BUDGET_S', 'LIST_CAP', 'PARTICLE_EXT', 'Projects', 'Recent', 'SCAN_CAP', '_CS_JOB', '_INFO',
           '_INFO_LOCK', '_INFO_POOL', '_INFO_RUNNING', '_RELION_JOB', '_RELION_NO_PARTICLES', '_RELION_TYPES',
           '_cache', '_cached', '_cs_count', '_cs_job', '_csg_info', '_info_key', '_is_cs_project',
           '_is_relion_project', '_json_cached', '_mrc_info', '_natkey', '_particle_kind', '_pmap', '_relion_outputs',
           '_star_count', 'discover', 'discover_cryosparc', 'discover_relion', 'find_project', 'list_dir', 'peek',
           'project_dirs', 'project_info', 'project_info_cached', 'project_infos')


# ------------------------------------------------------------------------------------- file discovery
LIST_CAP = 2000          # entries returned per directory listing
SCAN_CAP = 50_000        # entries looked at before giving up on sorting a huge directory
PARTICLE_EXT = (".star", ".cs", ".csg", ".mrcs", ".mrc")
_CS_JOB = re.compile(r"^J\d+$")
_RELION_JOB = re.compile(r"^job\d+$")
_RELION_NO_PARTICLES = {"MotionCorr", "CtfFind", "ManualPick", "AutoPick", "MaskCreate", "PostProcess", "LocalRes",
                        "ModelAngelo", "Movies", "Micrographs", "Import_movies", "DynaMight", "Tomo"}
_RELION_TYPES = {"Import", "Extract", "Select", "Class2D", "Class3D", "InitialModel", "Refine3D", "Polish", "CtfRefine",
                 "Subtract", "JoinStar", "MultiBody", "External", "MotionCorr", "CtfFind", "AutoPick", "ManualPick",
                 "MaskCreate", "PostProcess", "LocalRes"}
_cache = {}              # (kind, path, size, mtime) -> value


def _natkey(name):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def _cached(kind, path, fn):
    try:
        s = os.stat(path)
    except OSError:
        return None
    key = (kind, path, s.st_size, s.st_mtime)
    if key not in _cache:
        if len(_cache) > 5000:
            _cache.clear()
        try:
            _cache[key] = fn(path, s.st_size)
        except Exception:
            _cache[key] = None
    return _cache[key]


def _csg_info(path, size=0):
    """cryoSPARC .csg: group type/title and particle count (num_items) without reading the .cs files."""
    import yaml
    if size > 1 << 20:
        return None
    with open(path, encoding="utf-8") as fh:
        g = yaml.safe_load(fh) or {}
    grp, res = g.get("group") or {}, g.get("results") or {}
    n = None
    for key in ("blob", "ctf", "alignments2D", "location"):
        if isinstance(res.get(key), dict) and "num_items" in res[key]:
            n = int(res[key]["num_items"])
            break
    if n is None:
        ns = [int(v["num_items"]) for v in res.values() if isinstance(v, dict) and "num_items" in v]
        n = max(ns) if ns else None
    return dict(type=grp.get("type"), title=grp.get("title") or grp.get("name"), count=n,
                has_blob="blob" in res, fields=sorted(res))


def _cs_count(path, size=0):
    """Row count of a cryoSPARC .cs (numpy .npy layout) from its header only."""
    with open(path, "rb") as fh:
        ver = np.lib.format.read_magic(fh)
        hdr = np.lib.format.read_array_header_2_0 if ver[0] >= 2 else np.lib.format.read_array_header_1_0
        shape, _, dt = hdr(fh)
    return dict(count=int(shape[0]) if shape else 0, has_blob=bool(dt.names) and "blob/path" in dt.names)


def _mrc_info(path, size=0):
    """nx, ny, nz and pixel size from an MRC header."""
    with open(path, "rb") as fh:
        h = fh.read(1024)
    nx, ny, nz = np.frombuffer(h[:12], "<i4")
    mx = np.frombuffer(h[28:32], "<i4")[0]
    cella = np.frombuffer(h[40:44], "<f4")[0]
    apix = float(cella / mx) if mx > 0 else None
    return dict(count=int(nz), box=int(nx), ny=int(ny), apix=round(apix, 4) if apix else None)


def _star_count(path, size=0, exact_limit=1 << 30):
    """Particles in a RELION star file: rows of data_particles (RELION 3.1+) or of the first loop with
    _rlnImageName (3.0). Exact up to exact_limit bytes, otherwise estimated from the mean row length."""
    with open(path, "rb") as fh:
        head = fh.read(1 << 20)
        lines = head.split(b"\n")
        pos, block, labels, start, in_loop, blocks = 0, None, [], None, False, []
        for ln in lines[:-1]:
            s = ln.strip()
            if s.startswith(b"data_"):
                block, labels, in_loop = s[5:].decode(errors="replace"), [], False
                blocks.append(block)
            elif s == b"loop_":
                in_loop, labels = True, []
            elif s.startswith(b"_") and in_loop:
                labels.append(s.split()[0].decode(errors="replace"))
            elif s and in_loop and labels and not s.startswith(b"#"):
                if block == "particles" or ("_rlnImageName" in labels and "optics" not in blocks):
                    start = pos
                    break
                in_loop = False
            pos += len(ln) + 1
        if start is None:
            return dict(count=0 if blocks else None, blocks=blocks)
        fh.seek(start)
        if size - start > exact_limit:   # estimate from the first rows
            sample = fh.read(4 << 20)
            nl = max(sample.count(b"\n"), 1)
            return dict(count=int((size - start) / (len(sample) / nl)), approx=True, blocks=blocks)
        n, carry, last = 0, b"", b""
        while True:
            chunk = fh.read(16 << 20)
            if not chunk:
                break
            buf = carry + chunk
            j = 0 if buf.startswith(b"data_") else buf.find(b"\ndata_")
            stop = j >= 0
            if stop:   # another block follows: count up to it
                buf = buf[:j + 1] if j else b""
            k = buf.rfind(b"\n")
            complete, carry = buf[:k + 1], buf[k + 1:]
            n += complete.count(b"\n")
            if complete:
                last = complete[-65536:]
            if stop:
                carry = b""
                break
        for ln in reversed(last.split(b"\n")[:-1]):   # trailing blank / comment lines are not particles
            s = ln.strip()
            if s and not s.startswith(b"#"):
                break
            n -= 1
        if carry.strip():
            n += 1
        return dict(count=max(n, 0), blocks=blocks)


def _particle_kind(name):
    """Coarse guess from the file name only (cheap enough for big listings)."""
    low = name.lower()
    if low.endswith(".csg"):
        return "csg"
    if low.endswith(".cs"):
        return "cs-particles" if "particle" in low and "passthrough" not in low else "cs"
    if low.endswith(".star"):
        return ("star-particles" if low == "particles.star" or low.endswith("_data.star") or low.startswith("particles")
                or low in ("shiny.star", "join_particles.star") else "star")
    if low.endswith(".mrcs"):
        return "stack"
    if low.endswith(".mrc"):
        return "mrc"
    return None


def peek(path, exact=True):
    """What a candidate input file is: format, particle count, box/pixel size when cheap."""
    path = os.path.abspath(os.path.expanduser(path))
    if not os.path.exists(path):
        return dict(path=path, exists=False, error="file not found")
    if os.path.isdir(path):
        return dict(path=path, exists=True, is_dir=True, error="this is a folder - choose a particle file inside it")
    kind = _particle_kind(os.path.basename(path))
    out = dict(path=path, exists=True, kind=kind, size=os.path.getsize(path))
    try:
        if kind == "csg":
            info = _cached("csg", path, _csg_info) or {}
            out.update(format="cryoSPARC group (.csg)", count=info.get("count"), title=info.get("title"))
            if info.get("type") and info["type"] != "particle":
                out["warning"] = f"this .csg holds '{info['type']}' items, not particles"
            elif info and not info.get("has_blob"):
                out["warning"] = "no particle images in this group (picks only): use an extraction job's output"
        elif kind in ("cs", "cs-particles"):
            info = _cached("cs", path, _cs_count) or {}
            out.update(format="cryoSPARC dataset (.cs)", count=info.get("count"))
            if info and not info.get("has_blob"):
                out["warning"] = ("no particle images in this .cs (blob/path missing) - if the job has a .csg, "
                                  "choose that instead")
        elif kind in ("star", "star-particles"):
            info = _cached("star", path, lambda p, s: _star_count(p, s, (1 << 30) if exact else (64 << 20))) or {}
            out.update(format="RELION star", count=info.get("count"), approx=info.get("approx", False))
            if info.get("count") is None:
                out["warning"] = "no particle table found in this star file"
        elif kind in ("stack", "mrc"):
            info = _cached("mrc", path, _mrc_info) or {}
            out.update(format="MRC stack" if kind == "stack" else "MRC file", count=info.get("count"),
                       box=info.get("box"), apix=info.get("apix"))
            out["note"] = "plain stack: no CTF information"
        else:
            out["error"] = "not a particle file (.star, .cs, .csg, .mrcs or .mrc expected)"
    except PermissionError:
        out["error"] = "permission denied"
    except Exception as e:  # noqa: BLE001 - a peek must never fail the page
        out["error"] = f"could not read: {type(e).__name__}: {e}"
    proj = find_project(os.path.dirname(path))
    if proj:
        out["project"] = proj
    return out


def _is_cs_project(d):
    return os.path.isfile(os.path.join(d, "project.json")) or os.path.isfile(os.path.join(d, "job_manifest.json"))


def _is_relion_project(d):
    if _RELION_JOB.match(os.path.basename(d)):   # job dirs carry their own default_pipeline.star copy
        return False
    if os.path.isfile(os.path.join(d, "default_pipeline.star")):
        return True
    try:
        names = [e.name for e in os.scandir(d) if e.name in _RELION_TYPES and e.is_dir()]
    except OSError:
        return False
    return any(os.path.isdir(os.path.join(d, n, j)) for n in names for j in os.listdir(os.path.join(d, n))[:50]
               if _RELION_JOB.match(j))


def find_project(start, levels=4):
    """The cryoSPARC / RELION project that contains `start` (start itself or up to `levels` parents)."""
    d = os.path.abspath(start)
    for _ in range(levels + 1):
        try:
            if _is_cs_project(d):
                return dict(kind="cryosparc", root=d)
            if _is_relion_project(d):
                return dict(kind="relion", root=d)
        except OSError:
            pass
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return None


def list_dir(path, show_hidden=False, sort="name", ext=""):
    """Directory listing for the file browser: dirs first, then particle-like files, then the rest; capped. sort "time":
    dirs first, then files, each newest first (sorted before the cap, so the newest are never the ones cut off). ext:
    comma-separated endings (".mrc,.map.gz"): only files with one of them (folders all), filtered before the cap;
    the answer's `hidden_files` counts the others."""
    ends = tuple(e.strip().lower() for e in str(ext or "").split(",") if e.strip())
    req = os.path.abspath(os.path.expanduser(path or "~"))
    note, d = None, req
    if os.path.isfile(d):
        d = os.path.dirname(d)
    while not os.path.isdir(d):   # missing: fall back to the nearest existing parent
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    if d != req and not os.path.isfile(req):
        note = f"{req} does not exist; showing {d}"
    crumbs, p = [], d
    while True:
        crumbs.append(dict(name=os.path.basename(p) or p, path=p))
        np_ = os.path.dirname(p)
        if np_ == p:
            break
        p = np_
    out = dict(path=d, parent=os.path.dirname(d) if os.path.dirname(d) != d else None, crumbs=crumbs[::-1],
               home=os.path.expanduser("~"), dirs=[], files=[], truncated=False, note=note,
               selected=req if os.path.isfile(req) else None)
    entries, scanned, n_other = [], 0, 0
    try:
        with os.scandir(d) as it:
            for e in it:
                scanned += 1
                if scanned > SCAN_CAP:
                    out["truncated"] = True
                    break
                if not show_hidden and e.name.startswith("."):
                    continue
                try:
                    is_dir = e.is_dir()
                except OSError:
                    is_dir = False
                if ends and not is_dir and not e.name.lower().endswith(ends):
                    n_other += 1
                    continue
                entries.append((e, is_dir))
    except PermissionError:
        out["error"] = f"permission denied: {d}"
        return out
    except OSError as e:
        out["error"] = f"cannot list {d}: {e.strerror or e}"
        return out
    if sort == "time":
        def _mt(e):
            try:
                return e.stat().st_mtime
            except OSError:
                return 0.0
        entries.sort(key=lambda t: (0 if t[1] else 1, -_mt(t[0]), _natkey(t[0].name)))
    else:
        rank = lambda t: (0 if t[1] else 1 if _particle_kind(t[0].name) else 2, _natkey(t[0].name))  # noqa: E731
        entries.sort(key=rank)
    out["sort"] = "time" if sort == "time" else "name"
    out["hidden_files"] = n_other
    out["total"] = len(entries)
    if len(entries) > LIST_CAP:
        out["truncated"] = True
        entries = entries[:LIST_CAP]
    n_csg = 0
    for e, is_dir in entries:
        try:
            s = e.stat()
            size, mtime = s.st_size, s.st_mtime
        except OSError:
            size, mtime = None, None
        if is_dir:
            hint = ("cryoSPARC job" if _CS_JOB.match(e.name) else "RELION job" if _RELION_JOB.match(e.name)
                    else "RELION job type" if e.name in _RELION_TYPES else None)
            out["dirs"].append(dict(name=e.name, path=e.path, mtime=mtime, hint=hint))
            continue
        kind = _particle_kind(e.name)
        f = dict(name=e.name, path=e.path, size=size, mtime=mtime, kind=kind, particles=False)
        if kind == "csg" and n_csg < 300:   # tiny YAML files: read them for type + count
            n_csg += 1
            info = _cached("csg", e.path, _csg_info)
            if info:
                f.update(count=info["count"], title=info["title"],
                         particles=info["type"] == "particle" and info["has_blob"])
        elif kind == "cs-particles" and n_csg < 300:   # row count from the .npy header only
            n_csg += 1
            info = _cached("cs", e.path, _cs_count)
            f["particles"] = bool(info and info.get("has_blob"))
            if info:
                f["count"] = info["count"]
        elif kind in ("cs-particles", "star-particles", "stack"):
            f["particles"] = True
        out["files"].append(f)
    out["project"] = find_project(d)
    return out


def _json_cached(path):
    return _cached("json", path, lambda p, s: json.load(open(p, encoding="utf-8")))


def _cs_job(root, j):
    """Particle outputs of one cryoSPARC job dir (None if it has none)."""
    jd = os.path.join(root, j)
    try:
        files = os.listdir(jd)
    except OSError:
        return None
    outs = []
    for fn in files:
        if fn.endswith(".csg"):
            info = _cached("csg", os.path.join(jd, fn), _csg_info)
            if info and info.get("type") == "particle":
                outs.append(dict(name=fn, path=os.path.join(jd, fn), count=info["count"], title=info["title"],
                                 format="csg", images=info["has_blob"]))
    if not outs:   # older cryoSPARC: no .csg, take the particle .cs files
        for fn in files:
            if _particle_kind(fn) == "cs-particles":
                info = _cached("cs", os.path.join(jd, fn), _cs_count)
                if info and info.get("has_blob"):
                    outs.append(dict(name=fn, path=os.path.join(jd, fn), count=info["count"], format="cs", images=True))
    if not outs:
        return None
    outs.sort(key=lambda o: (not o["images"], "excluded" in o["name"], "rejected" in o["name"], _natkey(o["name"])))
    meta = _json_cached(os.path.join(jd, "job.json")) or {}
    return dict(job=j, type=meta.get("job_type") or meta.get("type"), status=meta.get("status"),
                title=meta.get("title") or "", outputs=outs)


def _pmap(fn, items):
    """Network file systems answer one metadata request at a time per thread: fan the job dirs out."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(16) as ex:
        return list(ex.map(fn, items))


def discover_cryosparc(root):
    try:
        names = [e.name for e in os.scandir(root) if _CS_JOB.match(e.name) and e.is_dir()]
    except OSError as e:
        return dict(kind="cryosparc", root=root, jobs=[], error=f"cannot list {root}: {e.strerror or e}")
    names.sort(key=_natkey, reverse=True)
    jobs = [j for j in _pmap(lambda j: _cs_job(root, j), names) if j]
    proj = _json_cached(os.path.join(root, "project.json")) or {}
    return dict(kind="cryosparc", root=root, title=proj.get("title"), jobs=jobs)


def _relion_outputs(jd):
    try:
        files = os.listdir(jd)
    except OSError:
        return []
    picks, iters = [], {}
    for fn in files:
        low = fn.lower()
        if not low.endswith(".star"):
            continue
        m = re.match(r"^(.*?)_it(\d+)_data\.star$", fn)
        if m:   # keep only the last iteration of each run
            if m.group(1) not in iters or int(m.group(2)) > iters[m.group(1)][0]:
                iters[m.group(1)] = (int(m.group(2)), fn)
        elif low == "particles.star" or low.endswith("_data.star") or low.startswith("particles") \
                or low in ("shiny.star", "join_particles.star"):
            picks.append(fn)
    picks += [fn for _, fn in iters.values()]
    return sorted(picks, key=_natkey)


def discover_relion(root, count_limit=64 << 20):
    jobs = []
    try:
        types = [e.name for e in os.scandir(root) if e.is_dir() and not e.name.startswith(".")
                 and e.name not in _RELION_NO_PARTICLES]
    except OSError as e:
        return dict(kind="relion", root=root, jobs=[], error=f"cannot list {root}: {e.strerror or e}")
    for t in types:
        td = os.path.join(root, t)
        try:
            ents = list(os.scandir(td))
        except OSError:
            continue
        alias = {}
        for e in ents:   # RELION aliases are symlinks next to the jobNNN dirs
            if e.is_symlink():
                alias[os.path.basename(os.path.normpath(os.readlink(e.path)))] = e.name
        def one(e, t=t, alias=alias):
            outs = []
            for fn in _relion_outputs(e.path):
                fp = os.path.join(e.path, fn)
                info = _cached("star-d", fp, lambda p, s: _star_count(p, s, count_limit)) or {}
                if info.get("count"):
                    outs.append(dict(name=fn, path=fp, count=info["count"], approx=info.get("approx", False),
                                     format="star", images=True))
            if not outs:
                return None
            status = next((s.split("_")[-1].lower() for s in ("RELION_JOB_EXIT_SUCCESS", "RELION_JOB_EXIT_FAILURE",
                           "RELION_JOB_EXIT_ABORTED") if os.path.exists(os.path.join(e.path, s))), "running/unknown")
            return dict(job=f"{t}/{e.name}", type=t, status=dict(success="completed", failure="failed").get(status, status),
                        title=alias.get(e.name, ""), outputs=outs, _n=int(e.name[3:]))
        dirs = [e for e in ents if _RELION_JOB.match(e.name) and e.is_dir() and not e.is_symlink()]
        jobs += [j for j in _pmap(one, dirs) if j]
    jobs.sort(key=lambda j: -j.pop("_n"))
    return dict(kind="relion", root=root, jobs=jobs)


def discover(path):
    """Particle outputs of the cryoSPARC / RELION project that contains `path`."""
    path = os.path.abspath(os.path.expanduser(path))
    proj = find_project(path if os.path.isdir(path) else os.path.dirname(path))
    if not proj:
        return dict(kind=None, root=path, jobs=[],
                    error="not inside a cryoSPARC project (Jxx job folders) or a RELION project (Extract/, Class2D/, ...)")
    t0 = time.perf_counter()
    out = discover_cryosparc(proj["root"]) if proj["kind"] == "cryosparc" else discover_relion(proj["root"])
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def project_info(root: str) -> dict:
    """Name, job count and last change of the Celeris project at root (read-only: nothing is created there); {} if
    root is not one."""
    db = os.path.join(root, "project.db")
    if not os.path.isfile(db):
        return {}
    times = []
    for f in (db, db + "-wal"):          # SQLite removes the -wal file when its last connection closes: it can go
        try:                             # between a look and a stat (the project list's "not on disk: project.db-wal")
            times.append(os.path.getmtime(f))
        except OSError:
            pass
    if not times:
        return {}
    out = dict(name=os.path.basename(os.path.normpath(root)), jobs=None, updated=max(times))
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as fh:
            out["name"] = json.load(fh).get("name") or out["name"]
    except (OSError, ValueError):
        pass
    try:
        import sqlite3
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        try:
            out["jobs"] = int(c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
        finally:
            c.close()
    except Exception:       # noqa: BLE001 - a locked / older catalog: the count is optional
        pass
    return out


_INFO: dict = {}             # root -> (stat key of its files, project_info)
_INFO_RUNNING: dict = {}     # root -> the future looking at it now (one per root: a hung disk holds one thread, not more)
_INFO_POOL: list = []
_INFO_LOCK = threading.Lock()
INFO_BUDGET_S = 2.0          # the project list / browser waits this long for its projects' disks; the rest: "checking"


def _info_key(root: str):
    out = []
    for f in ("project.db", "project.db-wal", "project.json"):
        try:
            s = os.stat(os.path.join(root, f))
            out.append((s.st_ino, s.st_mtime_ns, s.st_size))
        except OSError:
            out.append(None)
    return tuple(out)


def project_info_cached(root: str) -> dict:
    """project_info, read again only when its files changed (three stats instead of a catalog connection and a count
    of its jobs)."""
    root = os.path.abspath(root)
    key = _info_key(root)
    hit = _INFO.get(root)
    if hit is not None and hit[0] == key:
        return hit[1]
    info = project_info(root)
    _INFO[root] = (key, info)
    return info


def project_infos(roots, budget: float = INFO_BUDGET_S) -> dict:
    """{root: project_info} of many roots looked at in parallel, waiting at most budget s: a root whose disk did not
    answer by then gets its last known info, or None (not known yet). The look goes on in the background and the next
    call finds it. On a dashboard with many projects the project list took 36 - 57 s and the browser 45 s while its disk was
    busy, one catalog after the other."""
    from concurrent.futures import ThreadPoolExecutor, wait
    roots = [os.path.abspath(r) for r in roots]
    futs = {}
    with _INFO_LOCK:
        if not _INFO_POOL:
            _INFO_POOL.append(ThreadPoolExecutor(16, thread_name_prefix="project-info"))
        for r in roots:
            f = _INFO_RUNNING.get(r)
            if f is None or f.done():
                f = _INFO_RUNNING[r] = _INFO_POOL[0].submit(project_info_cached, r)
            futs[r] = f
    if futs:
        wait(list(futs.values()), timeout=budget)
    out = {}
    for r, f in futs.items():
        if f.done() and f.exception() is None:
            out[r] = f.result()
        else:
            hit = _INFO.get(r)
            out[r] = hit[1] if hit is not None else None
    return out


def project_dirs(path: str) -> dict:
    """A folder for the project browser: its sub-folders (Celeris projects marked, with name and job count),
    breadcrumbs, and whether the folder itself is a project or empty (where a new project may go)."""
    req = os.path.abspath(os.path.expanduser(path or "~"))
    d, note = req, None
    while not os.path.isdir(d):
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    if d != req:
        note = f"{req} does not exist; showing {d}"
    crumbs, p = [], d
    while True:
        crumbs.append(dict(name=os.path.basename(p) or p, path=p))
        np_ = os.path.dirname(p)
        if np_ == p:
            break
        p = np_
    out = dict(path=d, requested=req, parent=os.path.dirname(d) if os.path.dirname(d) != d else None,
               crumbs=crumbs[::-1], home=os.path.expanduser("~"), note=note, project=project_info_cached(d) or None,
               empty=False, dirs=[], truncated=False)
    try:
        with os.scandir(d) as it:
            ents = []
            for i, e in enumerate(it):
                if i >= SCAN_CAP:
                    out["truncated"] = True
                    break
                ents.append(e)
    except OSError as e:
        out["error"] = f"cannot list {d}: {e.strerror or e}"
        return out
    out["empty"] = not ents
    dirs, projs = [], []
    for e in ents:
        if e.name.startswith("."):
            continue
        try:
            if not e.is_dir():
                continue
        except OSError:
            continue
        if os.path.isfile(os.path.join(e.path, "project.db")):
            projs.append(e.path)
        dirs.append(dict(name=e.name, path=e.path, project=None))
    infos = project_infos(projs)                 # (in parallel, at most INFO_BUDGET_S: a folder of 200 projects on a busy
    for x in dirs:                               # disk read every catalog one after the other: 45 s)
        if x["path"] in infos:
            x["project"] = infos[x["path"]] or dict(name=x["name"], jobs=None, updated=None, pending=True)
    dirs.sort(key=lambda x: (x["project"] is None, _natkey(x["name"])))
    out["truncated"] = out["truncated"] or len(dirs) > LIST_CAP
    out["dirs"] = dirs[:LIST_CAP]
    return out


class Projects:
    """The projects this user has opened, newest first: userprojects.py's one file per user (~/.config/celeris/
    projects.json), shared by every dashboard, cel.open and the CLI. An older dashboard's <workdir>/projects.json is
    merged into it once."""

    def __init__(self, workdir, n=30):
        from . import userprojects
        self.n = n
        self.here = os.path.join(workdir, "projects.json")      # this dashboard's own: the last project opened here
        userprojects.adopt(self.here)

    def add(self, root):
        from . import userprojects
        userprojects.add(root)
        try:                                                    # (atomic: the shared list is the one to switch from)
            r = os.path.abspath(root)
            os.makedirs(os.path.dirname(self.here), exist_ok=True)
            tmp = f"{self.here}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(dict(projects=[dict(root=r, opened=time.time())] +
                               [x for x in self._here() if x.get("root") != r][:self.n - 1]), fh, indent=1)
            pathmap.replace(tmp, self.here)
        except OSError:
            pass

    def _here(self) -> list:
        try:
            with open(self.here, encoding="utf-8") as fh:
                return [x for x in json.load(fh).get("projects", []) if isinstance(x, dict) and x.get("root")]
        except (OSError, ValueError):
            return []

    def last_here(self) -> str | None:
        """The project this dashboard had open last (a restart without --project resumes its live session only,
        never another dashboard's)."""
        h = self._here()
        return h[0]["root"] if h else None

    def forget(self, root):
        from . import userprojects
        userprojects.forget(root)

    def list(self) -> list:
        """Each remembered project with its name, job count and last change (missing ones flagged, not dropped:
        a disk that is not mounted now, or a project on another machine's disk)."""
        from . import userprojects
        xs = userprojects.read()[:max(self.n, 30)]
        infos = project_infos([x["root"] for x in xs])
        out = []
        for x in xs:
            info = infos.get(x["root"])
            if info is None:                     # (its disk did not answer within INFO_BUDGET_S: listed, looked at again
                out.append(dict(x, exists=True, pending=True, name=os.path.basename(os.path.normpath(x["root"])),
                                jobs=None, updated=None))     # by the next call)
            else:
                out.append(dict(x, exists=bool(info), **info))
        return out

    def last_known(self) -> str | None:
        """The most recently opened project known to exist, from what the list last saw (no disk is asked: the
        project browser's start folder)."""
        from . import userprojects
        for x in userprojects.read():
            hit = _INFO.get(os.path.abspath(x["root"]))
            if hit is None or hit[1]:
                return x["root"]
        return None


class Recent:
    """Recently loaded inputs, kept in <workdir>/recent.json so they survive restarts."""

    def __init__(self, workdir, n=15):
        self.fn, self.n, self.lock = os.path.join(workdir, "recent.json"), n, threading.Lock()

    def read(self):
        try:
            with open(self.fn, encoding="utf-8") as fh:
                d = json.load(fh)
            return dict(paths=list(d.get("paths", [])), last_dir=d.get("last_dir"))
        except (OSError, ValueError):
            return dict(paths=[], last_dir=None)

    def _write(self, d):
        tmp = self.fn + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(d, fh, indent=1)
        pathmap.replace(tmp, self.fn)

    def add(self, path, **info):
        with self.lock:
            d = self.read()
            path = os.path.abspath(path)
            d["paths"] = [dict(path=path, t=time.time(), **{k: v for k, v in info.items() if v not in (None, "")})] + \
                         [p for p in d["paths"] if p.get("path") != path]
            d["paths"] = d["paths"][:self.n]
            d["last_dir"] = os.path.dirname(path)
            try:
                self._write(d)
            except OSError:
                pass
            return d

    def remove(self, path):
        with self.lock:
            d = self.read()
            d["paths"] = [p for p in d["paths"] if p.get("path") != path]
            try:
                self._write(d)
            except OSError:
                pass
            return d

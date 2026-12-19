# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Validation markers drawn on a model in the 3D view (the kinds shown by Croll 2018 and Emsley et al. 2010): cis and twisted peptides, Ramachandran outliers and
allowed residues, rotamer outliers. Atom indices are those of the page's trace (modelval.trace_dict: heavy atoms in model
order), so the markers follow the atoms as they move. GET /api/project/modelmarkers?job= (the editor's autosaved
current.cif when it is newer than the job's model: the markers follow accepted edits). Cached per model file and mtime in
the job's data/NNN/model_markers.json."""
from __future__ import annotations

import json
import os

import numpy as np
from . import pathmap


def markers(m) -> dict:
    """dict(n_atoms, cis [{key, atoms [CA, C, N', CA'], pro (the next residue a proline), twisted}], rama [{key, cls 0
    outlier / 1 allowed, atom CA}], rotamer [{key, pct (Top8000 percentile), atoms (the side chain's heavy atoms, CB
    first)}]) of model m."""
    import torch

    from . import modelgeom as mg
    from . import modelval as mv
    from . import restraints as rs
    keep = ~np.isin(np.asarray(m.element).astype(str), ("H", "D"))
    sub = mv.subset(m, keep)
    g = mg.geometry(sub, clash="none")
    rr = mg.residues(sub)
    bb = mg.backbone(sub, rr)
    A, keys, names = bb["atoms"], rr["key"], np.asarray(rr["name"]).astype(str)
    out = dict(n_atoms=int(len(sub)), cis=[], rama=[], rotamer=[])
    for i in range(len(keys)):
        c = int(g["cis"][i]) if np.isfinite(g["cis"][i]) else 0
        if c and i + 1 < len(keys):
            at = [int(A["CA"][i]), int(A["C"][i]), int(A["N"][i + 1]), int(A["CA"][i + 1])]
            if min(at) >= 0:
                out["cis"].append(dict(key=str(keys[i]), atoms=at, pro=names[i + 1] == "PRO", twisted=c == 2))
        r = int(g["rama"][i])
        if r in (0, 1) and A["CA"][i] >= 0:
            out["rama"].append(dict(key=str(keys[i]), cls=r, atom=int(A["CA"][i])))
    try:                                         # rotamers: Top8000 grids on the restraints' topology (heavy atoms in order)
        one = mv.one_conformer_keep(sub)         # alternates: the restraints take each residue's highest-occupancy
        idx = np.arange(len(sub)) if one is None else np.flatnonzero(one)      # conformer (indices back into sub)
        T = rs.build(sub if one is None else mv.subset(sub, idx))
        if T.n == len(idx):
            tt = rs.Tensors(T, torch.device("cpu"))
            with torch.no_grad():
                rot = rs.rotamer_values(mg.validation_tensors(tt, T.x0), torch.from_numpy(T.x0))
            first = {}
            for a, r in enumerate(np.asarray(T.atom_res).tolist()):
                first.setdefault(int(r), int(idx[a]))
            an = sub.name.astype(str)
            for _name, (res, val) in rot.items():
                for r, p in zip(np.asarray(res).tolist(), np.asarray(val, float).tolist()):
                    if p >= rs.ROT_OUTLIER or int(r) not in first:
                        continue
                    k = int(rr["atom_res"][first[int(r)]])
                    side = [int(a) for a in np.flatnonzero(rr["atom_res"] == k) if an[a] not in ("N", "CA", "C", "O", "OXT")]
                    if side:
                        out["rotamer"].append(dict(key=str(keys[k]), pct=round(100 * p, 3), atoms=side))
    except Exception as e:                       # noqa: BLE001 - a model the restraints cannot type: no rotamer markers
        out["rotamer_error"] = f"{type(e).__name__}: {e}"
    return out


def for_job(project, ref, own_process: bool = False) -> dict:
    """markers() of a job's model (RefineModel / FitModel: fitted.cif; the editor's current.cif when newer), cached.
    own_process (the dashboard): a model not in the cache is measured in a process of its own (`python -m
    celeris.modelmarkers ROOT JOB`, which writes the cache) - restraints.build of a large model is seconds of Python
    (8 - 27 s a request on a large model, again after every accepted edit: the editor's model is newer) and in
    the dashboard's process it held the interpreter's lock from every other request meanwhile."""
    from . import modelval as mv
    from .access import cache_path, viewing
    j = project.job(ref)
    if viewing():                                # (a view-only server: measured here, kept in its own cache)
        own_process = False
    if own_process:
        src, cache, stamp, edited = _source(project, j)
        if src is None:
            return dict(n_atoms=0, cis=[], rama=[], rotamer=[], none=f"{j.name}: no model file found")
        d = _read_cache(cache, stamp)
        if d is not None:
            return d
        import subprocess
        import sys
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env.setdefault("CELERIS_DEVICE", "cpu")
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        r = subprocess.run([sys.executable, "-m", "celeris.modelmarkers", project.root, j.name], capture_output=True,
                           text=True, timeout=600, env=child_env(env))
        d = _read_cache(cache, stamp)
        if d is None:                            # an edit saved the model meanwhile: the child measured that one (its
            src2, cache2, stamp2, _ = _source(project, j)       # stamp is the newer file's; the editor saves often)
            d = _read_cache(cache2, stamp2) if src2 is not None and stamp2 != stamp else None
        if d is None and r.returncode == 0:      # saved twice meanwhile (Extend / Fill gap accept residue by residue):
            d = _read_cache_newer(cache, stamp)  # the child's markers of the same file, as new as asked or newer
        if d is None:
            raise ValueError(f"{j.name}: the model's markers could not be made" + (
                f" (exit {r.returncode})" if r.returncode else "") + ": " + (r.stderr or r.stdout).strip()[-400:])
        return d
    src, cache, stamp, edited = _source(project, j)
    if src is None:
        return dict(n_atoms=0, cis=[], rama=[], rotamer=[], none=f"{j.name}: no model file found")
    d = _read_cache(cache, stamp)
    if d is not None:
        return d
    cache = cache_path(cache)                    # (a view-only server's: its own folder, access.cache_path)
    d = _read_cache(cache, stamp)
    if d is not None:
        return d
    d = dict(markers(mv.read_model(src)), stamp=stamp, edited=edited)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tmp = f"{cache}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
    pathmap.replace(tmp, cache)
    return d


def _read_cache(cache: str, stamp):
    try:
        with open(cache, encoding="utf-8") as f:
            d = json.load(f)
        if d.get("stamp") == stamp:
            return d
    except (OSError, ValueError):
        pass
    return None


def _read_cache_newer(cache: str, stamp):
    """The cache when it measured the same model file at stamp's time or later (the next poll brings the newest)."""
    try:
        with open(cache, encoding="utf-8") as f:
            d = json.load(f)
        s = d.get("stamp") or []
        if len(s) >= 2 and s[2:] == stamp[2:] and s[0] == stamp[0] and float(s[1]) >= float(stamp[1]):
            return d
    except (OSError, ValueError, TypeError):
        pass
    return None


def _source(project, j):
    """(model file, cache file, stamp, edited) of a job's markers; model file None when it has none."""
    from . import modelval as mv
    src = j.find("fitted.cif") or mv.model_file(j)
    if not src:                                  # a job that reads its model (ModelValidate): the one it names
        mj, name = (j.params or {}).get("model_job"), str((j.params or {}).get("model") or "")
        try:
            src = mv.model_file(project.job(mj)) if mj not in (None, "", 0) and not name else \
                (mv.model_source(project, name, log=lambda *a, **k: None) if name else None)
        except Exception:                        # noqa: BLE001 - no model to mark: an empty set, not an error
            src = None
    if not src or not os.path.isfile(src):
        return None, None, None, False
    cur = os.path.join(j.data_path, "model_edit", "current.cif")
    if os.path.isfile(cur) and os.path.getmtime(cur) >= os.path.getmtime(src):
        _, files = committed_model_files(os.path.dirname(cur))
        if "cif" in files:
            src = cur
    from .modelgeom import ROTAMER_DEFINITION
    stamp = [os.path.abspath(src), os.path.getmtime(src), ROTAMER_DEFINITION]
    return src, os.path.join(j.data_path, "model_markers.json"), stamp, src == cur


def committed_model_files(folder: str) -> tuple[str | None, set[str]]:
    """The current state's revision and the available model formats. Older sessions are upgraded on reopen."""
    try:
        with open(os.path.join(folder, "state.json"), encoding="utf-8") as f:
            st = json.load(f)
    except (OSError, ValueError):
        st = {}
    if not isinstance(st, dict) or "files_revision" not in st:
        return None, {"cif", "pdb"}
    revision = st["files_revision"]
    return revision, published_model_files(folder, revision)


def published_model_files(folder: str, revision: str | None) -> set[str]:
    """The files published for this revision. A model can have a valid mmCIF and no PDB representation."""
    if not revision:
        return set()
    try:
        with open(os.path.join(folder, "current_revision.json"), encoding="utf-8") as f:
            stamp = json.load(f)
        if isinstance(stamp, dict) and stamp.get("revision") == revision:
            return {kind for kind in ("cif", "pdb") if kind in (stamp.get("files") or ())
                    and os.path.isfile(os.path.join(folder, f"current.{kind}"))}
    except (OSError, ValueError):
        pass
    return set()


if __name__ == "__main__":                       # python -m celeris.modelmarkers ROOT JOB: the cache made (for_job)
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    import sys

    from .project import Project
    for_job(Project(sys.argv[1], sync_maps=False), sys.argv[2])

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""RELION 5 trajectory sets (motion.star, relion_tomo_align --motion): read, write, and the conversion between them and
Celeris's per-particle 3D displacements (TomoPolish `motion`, tomo_motion.py).

The format (RELION 5 docs, Reference / STA / Datatypes / "Trajectory set"; the motion.star files RELION 5 writes): a
list block data_general with _rlnParticleNumber P, then one loop block per
particle, named by its rlnTomoParticleName, with _rlnOriginXAngst, _rlnOriginYAngst, _rlnOriginZAngst - one row per
tilt of its tilt series, in the row order of that series' tilt-series STAR (not dose order), in Å along the tomogram's
axes (those of rlnCenteredCoordinate*Angst), relative to the particle's position in the tilt with the lowest
pre-exposure (that row is 0, 0, 0). The particle's position in tilt f is its coordinate (rlnCenteredCoordinate*Angst -
A_subtomogram rlnOrigin*Angst) + row f: a displacement, added (a particle's rlnOrigin is subtracted). Checked on the
RELION 5 tutorial's Polish/job070/motion.star: every block has one row per row of its TS_xx.star, zero at the 0 deg
(first) exposure.

Celeris keeps a particle's motion as D_pf (tomo_motion.fit: per tilt, relative to its mean over the tilts it has an
image in - its refined centre X_p is that mean), and every per-image shift as a 2D vector d = [A_t D]_xy (ishifts/,
ptilts' ishift_dx_a / ishift_dy_a). Export (write_extraction / write_refinement) keeps the particles' coordinates and
writes rows = D in Celeris's gauge: RELION adds the rows to the coordinates (checked on the tutorial's files), so
the positions are exact though the lowest-dose row is not 0 - to_relion() gives RELION's gauge for comparisons. A 2D
shift without a fitted 3D motion (a refinement's local shifts, a tilt series' image warp at the particle) is written as
its minimum-norm 3D vector A_t^T d (in the tilt's image plane: the same image position, no change in depth). Tilts a
particle has no image in hold the value of the nearest tilt it has one in, in dose order (earlier first)."""
from __future__ import annotations

import os
import re

import numpy as np
from . import pathmap
from .star import strip_format

COLUMNS = ("rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst")


# ------------------------------------------------------------------------------------------------ files
def read_trajectory_set(path: str) -> dict[str, np.ndarray]:
    """{particle name: (F, 3) Å} of a RELION 5 motion.star, rows as in the file (the tilt-series STAR's order).
    Blocks without the three columns (data_general) are skipped; old files with blocks named 0, 1, ... are returned
    under those names."""
    from .star import read_star
    out = {}
    for name, df in read_star(path).items():
        if name == "general" or not all(c in df for c in COLUMNS):
            continue
        out[str(name)] = np.c_[[df[c].to_numpy(np.float64) for c in COLUMNS]].T.reshape(-1, 3)
    return out


def write_trajectory_set(path: str, trajectories: dict[str, np.ndarray]) -> str:
    """A RELION 5 motion.star of {particle name: (F, 3) Å} (rows in the tilt-series STAR's order; see the module
    docstring for the gauge). Written atomically."""
    lines = ["", "# version 50001", "", "data_general", "", f"_rlnParticleNumber {len(trajectories)}", "", ""]
    for name, d in trajectories.items():
        d = np.asarray(d, np.float64).reshape(-1, 3)
        lines += ["# version 50001", "", f"data_{name}", "", "loop_"]
        lines += [f"_{c} #{i + 1}" for i, c in enumerate(COLUMNS)]
        lines += [f"{x:13.6f} {y:13.6f} {z:13.6f}" for x, y, z in d]
        lines += ["", ""]
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    pathmap.replace(tmp, path)
    return path


def tilt_key(name: str) -> str:
    """A tilt image's name for matching between programs: the file name without folders, extension, an _EVN / _ODD /
    _PS suffix, with dots turned into underscores (RELION's frames/TS_01_000_0.0.mrc and its micrograph
    TS_01_000_0_0.mrc, Celeris's data/002/Tilts/TS_01/TS_01_000_0_0.mrc: all TS_01_000_0_0)."""
    b = os.path.basename(str(name).replace("\\", "/"))
    b = strip_format(b)
    b = re.sub(r"\.(mrcs?|tiff?|eer|st|mrc\.bz2)$", "", b, flags=re.I)
    b = re.sub(r"_(EVN|ODD|PS)$", "", b)
    return b.replace(".", "_")


def star_rows(tilt_star: str) -> tuple[list[str], np.ndarray]:
    """The tilt keys (tilt_key of rlnMicrographMovieName, else rlnMicrographName) and pre-exposures of a RELION tilt-series
    STAR, in its row order (the order of a trajectory's rows)."""
    from .star import read_star
    d = read_star(tilt_star)
    df = next(iter(d.values()))
    n = len(df)
    movie = df["rlnMicrographMovieName"].astype(str).tolist() if "rlnMicrographMovieName" in df else [""] * n
    mic = df["rlnMicrographName"].astype(str).tolist() if "rlnMicrographName" in df else [""] * n
    keys = tilt_keys(movie, mic)
    pre = df["rlnMicrographPreExposure"].to_numpy(np.float64) if "rlnMicrographPreExposure" in df else \
        np.arange(len(df), dtype=np.float64)
    return keys, pre


def named_movies(movies, isdir=os.path.isdir) -> list[str]:
    """The movie names of one series' tilts that name a movie, "" for the others: a value is none when it is empty, a
    directory, or repeated across the series' tilts - TomoImport jobs of older versions stored the working folder
    (os.path.abspath("")) as the movie of every tilt without a SubFramePath, and their RELION stars wrote it. A movie that
    is named but not on disk (not copied along, or the frames not there yet) stays named. One rule for the RELION export
    (tomo_io.write_relion_tilt_series) and the keys (tilt_keys)."""
    mv = [x if isinstance(x, str) else "" for x in movies]
    count = {}
    for m in mv:
        count[m] = count.get(m, 0) + 1
    return [m if m and count[m] == 1 and not isdir(m) else "" for m in mv]


def tilt_keys(movies, micrographs) -> list[str]:
    """One key per tilt: tilt_key of its movie, else of its micrograph (a tilt without a movie, by named_movies' rule)."""
    n = max(len(movies), len(micrographs))
    mv = named_movies(list(movies) + [""] * (n - len(movies)))
    mc = [str(x) if isinstance(x, str) else "" for x in micrographs] + [""] * (n - len(micrographs))
    return [tilt_key(m or g) if (m or g) else "" for m, g in zip(mv, mc)]


OLD_IMPORT = ("; a series imported by an earlier version may name the working folder as the movie of tilts without one "
              "(TomoImport, and the RELION stars written from it): import it again, or export its star again")


def row_map(star_keys: list[str], our_keys: list[str], alt_keys: list[str] | None = None) -> np.ndarray:
    """For each of our tilts (our_keys; else alt_keys, e.g. the micrographs' keys when our key is the movie's), the row
    of the RELION star holding it (-1: none). Empty keys match nothing. Refuses (ValueError) a key that names two rows
    of the star, and two of our tilts on one row: a dict keeping the last row gave every tilt of such a series the
    same trajectory."""
    idx = {}
    for i, k in enumerate(star_keys):
        if not k:
            continue
        if k in idx:
            raise ValueError(f"tilt key {k!r} names rows {idx[k] + 1} and {i + 1} of the tilt-series STAR: its tilts "
                             "cannot be matched to ours (rlnMicrographMovieName / rlnMicrographName must differ per tilt)"
                             + OLD_IMPORT)
        idx[k] = i
    alt = list(alt_keys) if alt_keys is not None else [""] * len(our_keys)
    out = np.array([idx.get(k, -1) if k and k in idx else (idx.get(a, -1) if a else -1) for k, a in zip(our_keys, alt)],
                   np.int64)
    hit = out[out >= 0]
    if len(np.unique(hit)) < len(hit):
        r = int(next(x for x in hit if (hit == x).sum() > 1))
        raise ValueError(f"two of our tilts ({', '.join(repr(our_keys[i]) for i in np.flatnonzero(out == r))}) match row "
                         f"{r + 1} of the tilt-series STAR: their movies / micrographs do not tell them apart" + OLD_IMPORT)
    return out


# ------------------------------------------------------------------------------------------------ gauges
def hold_unseen(D: np.ndarray, pre: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """D (n, F, 3) with each particle's tilts it has no image in (seen (n, F) False) set to the nearest tilt it has one
    in, in dose order (pre (F,) pre-exposures; earlier first). Particles without any image keep their rows."""
    D = np.array(D, np.float64)
    order = np.argsort(np.asarray(pre, np.float64), kind="stable")
    for p in range(len(D)):
        k = np.flatnonzero(np.asarray(seen[p], bool)[order])
        if not len(k) or len(k) == len(order):
            continue
        pos = np.searchsorted(k, np.arange(len(order)), side="right") - 1
        src = np.where(pos >= 0, k[np.clip(pos, 0, None)], k[0])
        D[p, order] = D[p, order][src]
    return D


def to_relion(D: np.ndarray, pre: np.ndarray, seen: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One series' displacements in Celeris's gauge -> RELION's.

    D (n, F, 3) Å per particle and tilt (any order of the F tilts), pre (F,) their pre-exposures, seen (n, F) bool the
    tilts each particle has an image in (None: all; the others hold_unseen). Returns (rows (n, F, 3): D minus its value
    in the lowest-dose tilt - RELION's trajectory rows, in the same tilt order as D; p0 (n, 3): the particle's
    displacement in that tilt - added to the refined centre it gives RELION's particle position)."""
    D = np.asarray(D, np.float64)
    if seen is not None:
        D = hold_unseen(D, pre, seen)
    p0 = D[:, int(np.argmin(np.asarray(pre, np.float64)))].copy()
    return D - p0[:, None], p0


def from_relion(rows: np.ndarray, seen: np.ndarray | None = None) -> np.ndarray:
    """RELION trajectory rows (n, F, 3) Å (RELION's gauge) -> displacements about each particle's mean over the
    tilts it has an image in (seen (n, F) bool; None: all) - Celeris's gauge, for comparisons; to cut images at
    RELION's positions use the rows as they are with RELION's particle coordinates."""
    rows = np.asarray(rows, np.float64)
    seen = np.ones(rows.shape[:2], bool) if seen is None else np.asarray(seen, bool)
    w = seen / np.maximum(seen.sum(1, keepdims=True), 1)
    return rows - (w[..., None] * rows).sum(1, keepdims=True)


def image_shifts(rows: np.ndarray, A: np.ndarray) -> np.ndarray:
    """2D image shifts (n, F, 2) Å of 3D displacements rows (n, F, 3) through each tilt's projection A (F, 3, 3)
    (tomo_io.tilt_matrices: image = A x, the first two rows)."""
    return np.einsum("fij,nfj->nfi", np.asarray(A, np.float64)[:, :2], np.asarray(rows, np.float64))


def lift(A: np.ndarray, d2: np.ndarray, D3: np.ndarray | None = None) -> np.ndarray:
    """3D displacements (m, 3) Å whose projections [A D]_xy are the image shifts d2 (m, 2): D3 (m, 3) where a 3D motion
    was fitted, plus the minimum-norm vector A^T r of the rest r = d2 - [A D3]_xy (A (m, 3, 3) rotations: in the tilt's
    image plane)."""
    A = np.asarray(A, np.float64)
    D3 = np.zeros((len(A), 3)) if D3 is None else np.asarray(D3, np.float64)
    r = np.asarray(d2, np.float64) - np.einsum("mij,mj->mi", A[:, :2], D3)
    return D3 + np.einsum("mji,mj->mi", A[:, :2], r)


def _motion_3d(project, job) -> tuple[dict, np.ndarray] | None:
    """{(uid, tilt_uid): row} and the 3D displacements (rows, 3) of a job's ishifts/ when it holds them (mx_a, my_a,
    mz_a: TomoPolish motion, a RELION trajectory import), else None."""
    if job is None or not os.path.isdir(os.path.join(project.job(job).path, "ishifts")):
        return None
    z = project.table(project.job(job), "ishifts").read()
    if "mx_a" not in z:
        return None
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(z["uid"], z["tilt_uid"]))}
    return key, np.c_[z["mx_a"], z["my_a"], z["mz_a"]].astype(np.float64)


def write_extraction(project, job, folder: str, src, shift_job=None, series=None) -> str | None:
    """relion/motion.star of a TomoExtract job cut at moved positions (ptilts shift_dx_a / shift_dy_a nonzero: the tilt
    series' image warp + the per-image shifts): per particle (TS/<number>, as its particles.star) one row per row of
    its tomograms/<ts>.star (the series' enabled tilts), lifted to 3D with the 3D motion of shift_job where it has one
    (lift). None when no image was moved. The warp (TomoPolish fields) is here because RELION's tomograms.star holds
    only its mean (in each tilt's shift); trajectories of the per-image shifts alone (ishift_dx_a) left it out, and
    RELION's programs cut a warped series' particles where we had not. series (indices): only the particles of these
    series, as particles.star holds them (relion_placed leaves out series whose tomogram size is not known)."""
    z = project.table(job, "ptilts").read()
    col = "shift" if "shift_dx_a" in z else "ishift"
    if f"{col}_dx_a" not in z:
        return None
    d2 = np.c_[z[f"{col}_dx_a"], z[f"{col}_dy_a"]].astype(np.float64)
    if not np.any(d2):
        return None
    m3 = _motion_3d(project, shift_job)
    parts = project.table(job, "particles").read()
    ts_p = np.asarray(parts["movie"], np.int32)
    ts_t = np.asarray(z["movie"], np.int32)
    out = {}
    for ts in np.unique(ts_p):
        if series is not None and int(ts) not in series:
            continue
        rows, A, _ = src.geometry(int(ts))
        pre = np.asarray(src.tilts["pre_exposure"], np.float64)[rows]
        sel = np.flatnonzero(ts_t == ts)
        uid_t, row_t = np.asarray(z["uid"])[sel].astype(np.int64), np.asarray(z["row"])[sel].astype(int)
        tu_t = np.asarray(z["tilt_uid"])[sel].astype(np.int64)
        D3 = None
        if m3 is not None:
            key, v = m3
            k = np.array([key.get((int(a), int(b)), -1) for a, b in zip(uid_t, tu_t)], np.int64)
            D3 = np.where(k[:, None] >= 0, v[np.maximum(k, 0)], 0.0)
        D = lift(A[row_t], d2[sel], D3)
        pu = np.asarray(parts["uid"])[ts_p == ts].astype(np.int64)
        num = np.asarray(parts["number"])[ts_p == ts].astype(int)
        at = {int(u): i for i, u in enumerate(pu)}
        n = len(pu)
        full = np.zeros((n, len(rows), 3))
        seen = np.zeros((n, len(rows)), bool)
        ip = np.array([at[int(u)] for u in uid_t], np.int64)
        full[ip, row_t] = D
        seen[ip, row_t] = True
        full = hold_unseen(full, pre, seen)
        name = src.series[int(ts)]["name"]
        out.update({f"{name}/{int(nr)}": full[i] for i, nr in enumerate(num)})
    return write_trajectory_set(os.path.join(folder, "motion.star"), out)


def write_refinement(project, job, folder: str, extraction_folder: str, names: list[str], uids: np.ndarray,
                     ts_of: np.ndarray, src) -> str | None:
    """relion/motion.star of a TomoRefine3D / TomoReconstructParticle export: the extraction's trajectories (its
    relion/motion.star, by particle name) plus the refinement's own per-image shifts (ishifts/, lifted to 3D in each
    tilt's image plane); None when neither exists. names, uids, ts_of: the exported particles (rlnTomoParticleName,
    uid, series index)."""
    from .tomo_warp import _shift_table
    # the extraction's trajectories only when its optimisation set names them (a motion.star of an earlier export or
    # run left beside it is not this export's)
    base_p = ""
    opt = os.path.join(extraction_folder, "optimisation_set.star")
    if os.path.exists(opt):
        from .star import read_star
        b = read_star(opt).get("optimisation_set")
        if b is not None and "rlnTomoTrajectoriesFile" in b and len(b):
            base_p = str(b["rlnTomoTrajectoriesFile"].iloc[0])
    base = read_trajectory_set(base_p) if base_p and os.path.exists(base_p) else {}
    own = _shift_table(project, job)
    if not base and own is None:
        return None
    out = {}
    for ts in np.unique(ts_of):
        rows, A, _ = src.geometry(int(ts))
        tu = np.asarray(src.tilts["tilt_uid"], np.int64)[rows]
        for i in np.flatnonzero(ts_of == ts):
            D = np.array(base.get(names[i], np.zeros((len(rows), 3))), np.float64)
            if len(D) != len(rows):
                D = np.zeros((len(rows), 3))
            if own is not None:
                key, d = own
                k = np.array([key.get((int(uids[i]), int(t)), -1) for t in tu], np.int64)
                if (k >= 0).any():
                    d2 = np.where(k[:, None] >= 0, d[np.maximum(k, 0)], 0.0)
                    D = D + lift(A, d2)
            out[names[i]] = D
    return write_trajectory_set(os.path.join(folder, "motion.star"), out)

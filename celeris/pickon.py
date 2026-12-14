# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking on denoised micrographs: Pick / DeepPick `pick_on` denoised.

The picker reads a finished Denoise job's copies of the micrographs; the positions are written in the raw
micrograph's frame, so Extract cuts the particles from the motion-corrected micrographs as for any pick job.

A Denoise job's copy is the micrograph Fourier-binned to the job's working pixel (denoise.fourier_bin: the field kept,
sample j of the copy on raw sample j n_raw / n_den along each axis, rows and columns in the raw array's order) and
denoised. `on_raw_grid` zero-pads its spectrum back to the raw micrograph's size (the inverse of the binning's crop),
so the picker gets an image of the raw shape and pixel size: positions, the padded border, region maps and figures
are those of the raw micrograph with no scaling of their own. The copy holds nothing finer than twice its pixel
(6 A at the default 3 A).

The Denoise job is fixed when the picking job is made (params denoise_job), as TomoPick's `tomogram` fixes its copy
job (tomo_pick.tomogram_copies): the newest finished Denoise job of the micrographs, and it must hold a copy of every
micrograph the job would pick now. No fallback to the raw micrograph: picks from raw and denoised images on one job
would mix two score scales under one threshold (DeepPick's is absolute), and the job's record would not say which
micrograph was picked on what. A micrograph added later without a copy stops the job with that message.
"""
from __future__ import annotations

import os

import numpy as np

PICK_ON = ("raw", "denoised")               # PickSettings / DeepPickSettings.pick_on
DENOISED_MODES = "blob (auto, disk, log) and template picking"


class NoCopy(ValueError):
    """A micrograph the fixed Denoise job holds no denoised copy of."""


def check(value: str) -> str:
    v = str(value or "raw").strip().lower()
    if v not in PICK_ON:
        raise ValueError(f"pick_on {value!r}: one of {', '.join(PICK_ON)}")
    return v


def wanted(params: dict) -> bool:
    """Does a picking job with these parameters pick on denoised micrographs? (Jobs made before the setting: raw.)"""
    return str((params or {}).get("pick_on") or "raw").strip().lower() == "denoised"


def _sources(project, mic_job) -> list:
    """The MotionCtf jobs whose Denoise jobs hold copies of mic_job's micrographs: itself and, for a CTF refit, the
    job that corrected the motion (a refit's catalog rows name its source's micrograph files)."""
    from .ctfrefit import motion_source
    ids = [mic_job]
    src = motion_source(project, mic_job)
    if src.id != mic_job.id:
        ids.append(src)
    return ids


def denoise_job_for(project, mic_job):
    """The newest finished Denoise job of mic_job's micrographs (denoise.latest_for). ValueError when there is none,
    or the newest one has not finished."""
    from .denoise import latest_for
    mic_job = project.job(mic_job)
    found = [j for j in (latest_for(project, m, "micrographs") for m in _sources(project, mic_job)) if j is not None]
    done = [j for j in found if j.status == "finished"]
    if done:
        return max(done, key=lambda j: j.id)
    if found:
        j = max(found, key=lambda j: j.id)
        raise ValueError(f"pick_on denoised: {j.name} is {j.status} - make this job when it has finished (or pick on "
                         "the raw micrographs)")
    raise ValueError(f"pick_on denoised: no Denoise job of {mic_job.name}'s micrographs - run Denoise on them first "
                     "(or pick on the raw micrographs)")


def copy_path(project, den_job, movie: dict) -> str:
    """A micrograph's denoised copy in a Denoise job (data/NNN/Denoised/<subdir>/<stem>.mrc; denoise._Mics.out_path)."""
    return os.path.join(den_job.data_path, "Denoised", movie["subdir"] or "", movie["stem"] + ".mrc")


def _copied_stems(den_job) -> set:
    root = os.path.join(den_job.data_path, "Denoised")
    out = set()
    for dp, _, fs in os.walk(root):
        rel = os.path.relpath(dp, root)
        out |= {os.path.normpath(os.path.join(rel, f[:-4])) for f in fs if f.endswith(".mrc")}
    return out


def missing(project, den_job, mic_job, curate=None) -> list:
    """Stems of mic_job's micrographs (those curate accepts, when given) that den_job holds no copy of."""
    mics = project.micrographs(mic_job)
    if not len(mics):
        return []
    have = _copied_stems(den_job)
    cj = None
    if curate:
        from . import curate as cur
        cj = project.job(int(curate))
    out = []
    subdirs = mics["subdir"] if "subdir" in mics else [""] * len(mics)
    for m, stem, sub in zip(mics["movie_id"], mics["stem"], subdirs):
        if os.path.normpath(os.path.join(sub or "", stem)) in have:
            continue
        if cj is not None and not cur.accepted(project, cj, int(m)):
            continue
        out.append(str(stem))
    return out


def fix(project, mic_job, curate=None) -> dict:
    """At make: (the params that fix the Denoise job a pick_on denoised job reads - denoise_job -, that job: the
    caller adds it to the job's inputs). ValueError: no finished Denoise job, or one without a copy of some of the
    micrographs (those curate accepts)."""
    mic_job = project.job(mic_job)
    den = denoise_job_for(project, mic_job)
    miss = missing(project, den, mic_job, curate)
    if miss:
        raise ValueError(f"pick_on denoised: {den.name} has no denoised copy of {len(miss)} of {mic_job.name}'s "
                         f"micrographs ({', '.join(miss[:5])}{' ...' if len(miss) > 5 else ''}). Run Denoise on "
                         "every micrograph (apply all), leave them out with a Curate job, or pick on the raw "
                         "micrographs")
    return dict(denoise_job=den.id), den


def resolved(project, job, log=print):
    """The Denoise job a running pick_on denoised job reads: the one fixed at make (or by a settings change), else
    (parameters written some other way) the newest finished one, checked and fixed now as at make."""
    did = job.params.get("denoise_job")
    if did not in (None, "", 0):
        den = project.job(int(did))
        if den.status != "finished":
            raise ValueError(f"pick_on denoised: {den.name}, the Denoise job this job was made with, is {den.status}")
        return den
    cur = job.params.get("curate")
    params, den = fix(project, project.job(int(job.params["micrographs"])),
                      int(cur) if str(cur or "").isdigit() and int(cur) else None)
    project.set_params(job, **params)              # (these keys only: json_set)
    project.add_inputs(project.job(job.id), den)
    log(f"[{job.name}] pick_on denoised: {den.name} fixed now (no Denoise job was fixed when the job was made)")
    return den


def describe(project, den_job) -> str:
    """The run log's line: which Denoise job, its working pixel and training."""
    from .denoise import DEFAULT_APIX_2D
    s = project.summary_of(den_job) or {}
    p = den_job.params
    ap = s.get("apix") or p.get("apix_a") or DEFAULT_APIX_2D
    bits = ([f"the network of job {int(p['network']):03d}"] if p.get("network") else
            [f"start {p.get('start', 'auto')}", f"{p.get('train_items', '?')} training items",
             f"time_s {p.get('time_s') or 'default'}", f"step_timing {p.get('step_timing', 'first')}"])
    return (f"picking on the denoised micrographs of {den_job.name} ({float(ap):g} Å/px, {', '.join(bits)}); "
            "positions in the raw micrographs' frame, particles extracted from the raw micrographs")


def _read(path: str) -> np.ndarray:
    import mrcfile
    with mrcfile.open(path, permissive=True) as f:
        d = np.asarray(f.data)
    return d[0] if d.ndim == 3 else d


def on_raw_grid(den, shape):
    """A denoised copy (m_y, m_x) back on the raw micrograph's grid (n_y, n_x): its spectrum zero-padded, the inverse
    of denoise.fourier_bin's crop (rfft2 norm forward: values kept). An array of the raw shape is returned as it is."""
    import torch
    my, mx = int(den.shape[0]), int(den.shape[1])
    ny, nx = int(shape[0]), int(shape[1])
    if (my, mx) == (ny, nx):
        return den.float()
    if my > ny or mx > nx:
        raise ValueError(f"denoised copy {my} x {mx} is larger than the micrograph {ny} x {nx}")
    ft = torch.fft.rfft2(den.float(), norm="forward")
    if mx % 2 == 0:                                  # the copy's Nyquist column stands for +k and -k: on the larger
        ft[:, mx // 2] *= 0.5                        # grid it is one column whose conjugate is implied - half of it
    out = torch.zeros((ny, nx // 2 + 1), dtype=ft.dtype, device=ft.device)
    hp, hn = (my + 1) // 2, my // 2
    kx = mx // 2 + 1
    out[:hp, :kx] = ft[:hp, :kx]
    if hn:
        out[ny - hn:, :kx] = ft[my - hn:, :kx]
    if my % 2 == 0 and my < ny:                      # the Nyquist row (-my/2): half at -my/2, half at +my/2
        out[ny - hn] *= 0.5
        out[my // 2] = out[ny - hn]
    return torch.fft.irfft2(out, s=(ny, nx), norm="forward")


def same_field(den_shape, raw_shape) -> bool:
    """Is a copy of this shape a Fourier-binned copy of a micrograph of raw_shape (both axes binned by one factor
    to within the even rounding)? A transposed or other micrograph's copy is not."""
    my, mx = den_shape[:2]
    ny, nx = raw_shape[:2]
    f = ny / max(my, 1)
    return abs(nx / f - mx) <= 2.0 and my <= ny and mx <= nx


def image(project, den_job, movie_id: int, raw, mic_job=None):
    """The micrograph a pick_on denoised job picks on: den_job's copy of it on the raw micrograph's grid, on raw's
    device. NoCopy when there is none, or (mic_job given) when the micrograph was made again after the copy."""
    import torch
    mv = project.movie(int(movie_id))
    p = copy_path(project, den_job, mv)
    if not os.path.exists(p):
        raise NoCopy(f"pick_on denoised: {den_job.name} has no denoised copy of {mv['stem']} (a micrograph added after "
                     "it ran, or one it did not denoise): run Denoise on it, or pick on the raw micrographs")
    if mic_job is not None:
        try:
            src = project.abs(project.micrograph(mic_job, int(movie_id))["path"])
            stale = os.path.getmtime(src) > os.path.getmtime(p) + 1.0
        except (KeyError, OSError):
            stale = False
        if stale:
            raise NoCopy(f"pick_on denoised: {mv['stem']} was made again after {den_job.name} denoised it: run "
                         "Denoise again, or pick on the raw micrographs")
    d = _read(p)
    if not same_field(d.shape, tuple(raw.shape)):
        raise ValueError(f"pick_on denoised: {den_job.name}'s copy of {mv['stem']} ({d.shape[0]} x {d.shape[1]}) is "
                         f"not a binned copy of the micrograph ({raw.shape[0]} x {raw.shape[1]}): made from other "
                         "micrographs? Run Denoise again")
    t = torch.from_numpy(np.ascontiguousarray(d, dtype=np.float32)).to(raw.device)
    out = on_raw_grid(t, raw.shape)
    if not bool(torch.isfinite(out).all()):
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return padded_as(out, raw)


def padded_as(img, raw):
    """img with raw's padded border (picking.valid_bounds: edge rows / columns that repeat the last real one) made
    the same way - its own edge row / column repeated - so every reader of the border (Pick's inside column, DeepPick's
    valid area and training labels) finds the raw micrograph's real area on it too. No border: img as it is."""
    import torch.nn.functional as F
    from .picking import valid_bounds
    ny, nx = int(raw.shape[0]), int(raw.shape[1])
    x0, x1, y0, y1 = valid_bounds(raw)
    if (x0, x1, y0, y1) == (0, nx, 0, ny) or x1 - x0 < 2 or y1 - y0 < 2:
        return img
    core = img[y0:y1, x0:x1][None, None]
    return F.pad(core, (x0, nx - x1, y0, ny - y1), mode="replicate")[0, 0]

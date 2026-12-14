# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle defocus landscapes of a CtfRefine job (also written as CSV): the
score of every particle against its half map's projection at each defocus offset of the coarse search grid, with what
the job made of it - the raw best offset, the micrograph plane, the offset applied after shrinkage
(ctfrefine._shrink), the particle's measurement noise from its peak's sharpness, and the offsets of the two
halves of the band's pixels (ring blocks with a guard between them: ctfrefine._pixel_halves) (their agreement says whether per-particle offsets are signal).

Written by run_ctf_refine as data/jNNN_defocus_landscapes.npz (scores float16, n x grid; ~240 bytes a particle at the
default 121 offsets), drawn as defocus_landscapes.png (+ .plot.json: the job page's interactive figure), summarised in
the job's summary under `landscape` (`judge`). CSV on request (one row per particle, one column per offset):

    python -m celeris.ctflandscape PROJECT JOB [out.csv]       # or GET /api/project/ctflandscape.csv?job=
    cel.open(PROJECT).job(JOB).defocus_landscapes("out.csv")

What decides whether CtfRefine helped (judge): `split_r`, the correlation of the per-particle offsets about the
micrograph plane measured from two disjoint halves of the band's pixels (noise alone gives ~0; real per-particle defocus
differences give r = spread^2 / (spread^2 + 2 noise^2)); `sharp_share`, the particles measured more sharply than the
real spread (their own offset counts more than the plane); the micrographs' own change (`mic_change_a`, the spread of
the micrograph medians) against its error (`mic_error_a`); and the fit gain at the applied offsets
(`gain_applied`, the mean score change from the landscapes).
"""
from __future__ import annotations

import os
import sys

import numpy as np
from . import pathmap

NAME = "defocus_landscapes.npz"
FIGURE = "defocus_landscapes.png"


def save(job, **arrays) -> str:
    """The landscapes and per-particle values (numpy arrays) into the job's data folder."""
    path = job.out(NAME)
    tmp = path + f".tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, **arrays)
    pathmap.replace(tmp, path)
    return path


def load(job) -> dict:
    p = job.find(NAME)
    if p is None:
        raise ValueError(f"{job.name} has no defocus landscapes (a CtfRefine job made before they were written, or "
                         f"another job type)")
    with np.load(p) as z:
        return {k: z[k] for k in z.files}


def _interp_rows(scores: np.ndarray, grid: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Each row's score (linear in the grid) at its own offset x (clipped to the grid)."""
    g = np.clip(x, grid[0], grid[-1])
    i = np.clip(np.searchsorted(grid, g) - 1, 0, len(grid) - 2)
    f = (g - grid[i]) / np.maximum(grid[i + 1] - grid[i], 1e-9)
    r = np.arange(len(x))
    s = scores.astype(np.float32)
    return s[r, i] * (1 - f) + s[r, i + 1] * f


def judge(d: dict) -> dict:
    """Numbers that say whether the per-particle and per-micrograph defocus changes are real (see the module doc)."""
    ok = ~d["at_edge"].astype(bool)
    out = dict(particles=int(len(ok)), grid_a=[float(d["offsets"][0]), float(d["offsets"][-1]),
                                                 float(d["offsets"][1] - d["offsets"][0])])
    if "da" in d and ok.sum() >= 20:
        a, b = (d["da"] - d["plane"])[ok], (d["db"] - d["plane"])[ok]
        lim = np.percentile(np.abs(np.r_[a, b]), 99) + 1
        a, b = np.clip(a, -lim, lim), np.clip(b, -lim, lim)
        a, b = a - a.mean(), b - b.mean()
        out["split_r"] = round(float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-20)), 3)
    nz = d.get("noise_a")
    tau = float(d.get("tau_a", np.nan))
    if nz is not None and np.isfinite(nz[ok]).any() and np.isfinite(tau):
        good = ok & np.isfinite(nz)
        out.update(noise_median_a=round(float(np.median(nz[good])), 1), tau_a=round(tau, 1),
                   sharp_share=round(float((nz[good] < tau).mean()), 3) if tau > 0 else 0.0)
    mov = d["movie"]
    med, err = [], []
    for m in np.unique(mov):
        k = (mov == m) & ok
        if k.sum() >= 8:
            med.append(float(np.median(d["delta"][k])))
            res = d["delta"][k] - d["plane"][k]                      # about the plane: the scatter, not the tilt
            sd = 1.4826 * np.median(np.abs(res - np.median(res)))
            err.append(1.2533 * sd / np.sqrt(k.sum()))               # standard error of a median
    if med:
        out.update(micrographs=len(med), mic_change_a=round(float(np.sqrt(np.mean(np.square(med)))), 1),
                   mic_error_a=round(float(np.median(err)), 1))
    if "scores" in d:
        s0 = _interp_rows(d["scores"], d["offsets"], np.zeros(len(ok)))
        s1 = _interp_rows(d["scores"], d["offsets"], d["use"])
        sr = _interp_rows(d["scores"], d["offsets"], d["delta"])
        out.update(gain_applied=round(float(np.mean(s1 - s0)), 5), gain_raw=round(float(np.mean(sr - s0)), 5),
                   improved_share=round(float(np.mean(s1 > s0)), 3))
    out["verdict"] = verdict(out)
    return out


def verdict(j: dict) -> str:
    """One sentence on what the numbers say."""
    parts = []
    r = j.get("split_r")
    if r is not None:
        if r >= 0.2:
            parts.append(f"per-particle offsets are measured (the two halves of the band agree, r = {r:.2f})")
        elif r >= 0.05:
            parts.append(f"per-particle offsets are weakly measured (halves of the band agree r = {r:.2f}): most of "
                         f"each is pulled to its micrograph plane")
        else:
            parts.append(f"per-particle offsets are noise (halves of the band agree r = {r:.2f}): the micrograph planes "
                         f"carry the change")
    mc, me = j.get("mic_change_a"), j.get("mic_error_a")
    if mc is not None and me is not None:
        parts.append(f"micrographs moved {mc:.0f} A rms ({'well above' if mc > 3 * me else 'near'} their error, "
                     f"{me:.0f} A)")
    text = "; ".join(parts)
    return text[:1].upper() + text[1:] + "." if parts else ""


def examples(d: dict, k: int = 1) -> dict:
    """Indices of example particles: sharp (well measured), flat (poorly measured) and shrunk (pulled furthest toward
    the plane), among those not at the search edge."""
    ok = np.flatnonzero(~d["at_edge"].astype(bool))
    if not len(ok):
        return {}
    nz = d.get("noise_a")
    if nz is None or not np.isfinite(nz[ok]).any():
        nz = 1.0 / np.maximum(d["curv"], 1e-12)
    o = ok[np.argsort(nz[ok])]
    q = lambda p: o[min(len(o) - 1, int(p * (len(o) - 1)))]      # noqa: E731
    pull = np.abs(d["delta"] - d["use"])[ok]
    return dict(sharp=[int(q(0.05))], flat=[int(q(0.95))], shrunk=[int(ok[np.argsort(pull)[-max(1, len(ok) // 20)]])])


def micrograph_example(d: dict) -> int:
    """The micrograph with the most particles."""
    m, c = np.unique(d["movie"], return_counts=True)
    return int(m[np.argmax(c)])


def figure(path: str, d: dict, j: dict, title_: str):
    from .plotstyle import themed
    themed(_draw)(path, d, j, title_)


def _draw(path, d, j, title_):
    from .plotstyle import T, grid_y, note, plt, title
    fig, ax = plt.subplots(2, 3, figsize=(15, 8.4))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.08, wspace=0.28, hspace=0.42)
    ok = ~d["at_edge"].astype(bool)
    grid = d["offsets"]
    # 1. how sharply each particle's offset is measured
    a = ax[0, 0]
    nz = d.get("noise_a")
    if nz is not None and np.isfinite(nz[ok]).any():
        v = nz[ok & np.isfinite(nz)]
        hi = float(np.percentile(v, 99)) * 1.05
        a.hist(np.clip(v, 0, hi), bins=60, color=T.series[0])
        if j.get("tau_a"):
            a.axvline(j["tau_a"], color=T.series[1], lw=1.5, ls="--", label=f"real spread {j['tau_a']:.0f} Å")
            a.legend(loc="upper right")
        a.set(xlabel="measurement noise of the offset (Å, from the peak's sharpness)", ylabel="particles")
        if "sharp_share" in j:
            note(a, f"{j['sharp_share'] * 100:.0f}% sharper than the spread", "center right")
    else:
        c = d["curv"][ok]
        a.hist(np.log10(np.maximum(c, 1e-12)), bins=60, color=T.series[0])
        a.set(xlabel="log10 peak sharpness (1/Å²)", ylabel="particles")
    a.set(title="Sharpness of the score peaks")
    grid_y(a)
    # 2. split-band agreement: is a particle's offset about its plane signal?
    a = ax[0, 1]
    if "da" in d:
        x, y = (d["da"] - d["plane"])[ok], (d["db"] - d["plane"])[ok]
        lim = float(np.percentile(np.abs(np.r_[x, y]), 98)) * 1.1 + 10
        sub = np.random.default_rng(0).permutation(len(x))[:8000]
        a.plot(x[sub], y[sub], "o", ms=1.6, color=T.series[0], alpha=0.35)
        a.plot([-lim, lim], [-lim, lim], color=T.ink3, lw=1, ls="--")
        a.set(xlim=(-lim, lim), ylim=(-lim, lim))
        note(a, f"r = {j.get('split_r', float('nan')):.2f}\n(noise alone: 0)", "upper left")
    a.set(title="Two halves of the band agree?", xlabel="offset about the plane, pixels A (Å)",
          ylabel="offset about the plane, pixels B (Å)")
    grid_y(a)
    # 3. one micrograph: offsets along its plane's gradient
    a = ax[0, 2]
    m = micrograph_example(d)
    k = d["movie"] == m
    xy = np.stack([d["x_a"][k], d["y_a"][k]], 1)
    pl = d["plane"][k]
    if k.sum() >= 3:
        A_ = np.c_[np.ones(k.sum()), xy - xy.mean(0)]
        coef = np.linalg.lstsq(A_, pl, rcond=None)[0]
        gnorm = float(np.hypot(*coef[1:]))
        u = (xy - xy.mean(0)) @ (coef[1:] / gnorm) / 1e4 if gnorm > 0 else (xy[:, 0] - xy[:, 0].mean()) / 1e4
        o = np.argsort(u)
        a.plot(u, d["delta"][k], "o", ms=3, color=T.series[0], alpha=0.35, label="raw best offset")
        a.plot(u, d["use"][k], "o", ms=3, color=T.series[1], alpha=0.8, label="applied (shrunk)")
        a.plot(u[o], pl[o], "-", color=T.ink2, lw=1.5, label=f"plane ({gnorm * 1e4:.0f} Å/µm)")
        a.legend(loc="best", fontsize=8)
    a.axhline(0, color=T.ink3, lw=1, ls="--")
    a.set(title=f"Micrograph {m} ({int(k.sum())} particles) along its plane", xlabel="position along the plane's slope (µm)",
          ylabel="defocus offset (Å)")
    grid_y(a)
    # 4-6. example landscapes
    ex = examples(d)
    names = dict(sharp="Sharp", flat="Flat", shrunk="Pulled to the plane")
    for col, key in enumerate(("sharp", "flat", "shrunk")):
        a = ax[1, col]
        for i in ex.get(key, []):
            s = d["scores"][i].astype(np.float32)
            # the top of the peak: the offsets differ by tens of A on a peak ~500 A wide (the whole grid hid them)
            marks = [float(d["delta"][i]), float(d["use"][i]), float(d["plane"][i])]
            half = max(250.0, 1.5 * (max(marks) - min(marks)))
            c = 0.5 * (max(marks) + min(marks))
            k = (grid >= c - half) & (grid <= c + half)
            if k.sum() < 4:
                k = np.ones_like(grid, bool)
            a.plot(grid[k], s[k] - s.max(), "o-", ms=3, color=T.series[0], lw=1.6, label="score (coarse grid)")
            a.axvline(d["delta"][i], color=T.series[0], lw=1, ls=":", label=f"raw best {d['delta'][i]:+.0f} Å")
            a.axvline(d["use"][i], color=T.series[1], lw=1.5, label=f"applied {d['use'][i]:+.0f} Å")
            a.axvline(d["plane"][i], color=T.ink3, lw=1, ls="--", label=f"plane {d['plane'][i]:+.0f} Å")
            nzs = "" if nz is None or not np.isfinite(nz[i]) else f" (noise {nz[i]:.0f} Å)"
            a.set(title=f"{names[key]}{nzs}", xlim=(c - half, c + half))
            note(a, f"uid …{int(d['uid'][i]) % 1_000_000:06d}, micrograph {int(d['movie'][i])}", "upper left")
        a.set(xlabel="defocus offset (Å)", ylabel="score − best")
        a.legend(loc="lower center", fontsize=8)
        grid_y(a)
    title(fig, "Defocus landscapes", f"{title_} · {j.get('verdict', '')}")
    fig.savefig(path)
    plt.close(fig)


def csv_text(d: dict, stems: dict | None = None) -> str:
    """One row per particle: uid, micrograph, position, raw / applied / plane offsets, noise, weight, at the search
    edge, then the score at every offset of the grid (columns score_<offset A>)."""
    import io
    buf = io.StringIO()
    grid = d["offsets"]
    head = ["uid", "micrograph", "x_a", "y_a", "offset_raw_a", "offset_applied_a", "plane_a", "noise_a", "weight",
            "at_search_edge"] + [f"score_{g:+.0f}" for g in grid]
    buf.write(",".join(head) + "\n")
    nz = d.get("noise_a", np.full(len(d["uid"]), np.nan))
    wt = d.get("weight", np.full(len(d["uid"]), np.nan))
    for i in range(len(d["uid"])):
        m = int(d["movie"][i])
        row = [str(int(d["uid"][i])), str((stems or {}).get(m, m)), f"{d['x_a'][i]:.1f}", f"{d['y_a'][i]:.1f}",
               f"{d['delta'][i]:.1f}", f"{d['use'][i]:.1f}", f"{d['plane'][i]:.1f}", f"{nz[i]:.1f}", f"{wt[i]:.3f}",
               str(int(bool(d["at_edge"][i])))]
        buf.write(",".join(row + [f"{v:.5f}" for v in d["scores"][i].astype(np.float32)]) + "\n")
    return buf.getvalue()


def stems_of(project) -> dict:
    """movie id -> movie stem (the micrograph's name in the CSV)."""
    try:
        mv = project.movies()
        return dict(zip(mv["id"].astype(int).tolist(), mv["stem"].astype(str).tolist()))
    except Exception:                          # noqa: BLE001 - ids then
        return {}


def write_csv(project, job, path: str | None = None) -> str:
    """The landscapes of a CtfRefine job as CSV (default: data/jNNN_defocus_landscapes.csv in the job)."""
    job = project.job(job)
    path = path or job.out("defocus_landscapes.csv")
    with open(path, "w", encoding="utf-8") as f:
        f.write(csv_text(load(job), stems_of(project)))
    return path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print(__doc__)
        return 2
    from .project import Project
    prj = Project(argv[0])
    j = prj.job(int(argv[1]) if argv[1].isdigit() else argv[1])
    print(write_csv(prj, j, argv[2] if len(argv) > 2 else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())

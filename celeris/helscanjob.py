# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""HelicalScan ("Helical symmetry scan"): candidate helical symmetries over a rise / twist / point-group range the user
gives, ranked by how well each predicts held-out parts of the filament's 2D class averages (helscan.py), with the
layer lines of the segments' summed power spectra (helindex.py) as a filter and as evidence beside each candidate.

Input: filament segments as a 2D classification (or a Select of its classes): its class averages, turned so the axis
is vertical, and the segments' sum of power spectra - the Class2D's stored spectra (helspectra; computed from the
particle images when it has none), written into this job's folder in helspectra's format, so the Layer lines viewer
works on it.

The job proposes; it never applies a symmetry. As with HelicalIndex, the user chooses one on its page
(helindexjob.choose: summary `chosen`); from then on it holds "helix" and a helical refinement takes it as its
`helix` input. The page also opens a helical Refine3D from a lattice start for any candidate, in either hand.

Outputs: data/jNNN_helscan_candidates.json (the ranked candidates with their notes, the scan's numbers),
data/jNNN_helscan_landscape.npz (every scored grid point per point group) and figures/helscan_landscape.png.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import helindex as hi
from . import helindexjob as hj
from . import helscan as hsc
from . import helspectra as hs
from .jobspec import params_of, settings_of
from .plotstyle import T, plt, themed, title, top
from .project import Job, Project, logged

CANDIDATES = "helscan_candidates.json"
LANDSCAPE = "helscan_landscape.npz"
SEGMENT_TYPES = ("Class2D", "Select")


@dataclass
class HelicalScanSettings:
    rise_min_a: float = 1.0         # rise range scanned (A per subunit)
    rise_max_a: float = 20.0        # ...
    twist_min_deg: float = 0.0      # twist range scanned (deg per subunit; a twist and its negative are the same
    twist_max_deg: float = 180.0    # candidate - the hand is not seen in projections - and under Cn a twist is defined
                                    # modulo 360 / n: every equivalent value inside the range counts)
    point_group: str = "C1"         # the point group about the axis, as you state it (C1, C2, ...): only its lattices
                                    # are scanned
    res_a: float = 0.0              # the scan's resolution (A): the class averages Fourier-cropped to Nyquist here;
                                    # 0: the class averages' own Nyquist
    radius_a: float = 0.0           # the filament's outer radius (A; bounds the Bessel orders); 0: half the picking's
                                    # filament width, else the class averages' edge
    max_classes: int = 16           # the largest this many classes are scored (each holding >= 1 % of the segments)
    n_keep: int = 20                # candidates listed (the best local maxima over all point groups)
    max_scored: int = 20000         # per point group: above this many grid points, only the ones whose lattices best
                                    # explain the observed layer lines are scored
    whiten: bool = True             # compare the class averages half-whitened (the subunits' weak lines weigh more
                                    # against the 1-start helix's strong ones); off: as they are


# --------------------------------------------------------------------------------------------- making the job
def helical_scan_job(project: Project, segments, s: HelicalScanSettings, label: str = "") -> Job:
    """A HelicalScan job on a filament 2D classification (or a Select of its classes)."""
    if segments in (None, "", 0):
        raise ValueError("HelicalScan: give the filament segments' 2D classification (or a selection of its classes)")
    if not 0 < s.rise_min_a < s.rise_max_a:
        raise ValueError("rise range: 0 < rise_min_a < rise_max_a")
    if not -180.0 <= s.twist_min_deg < s.twist_max_deg <= 360.0:
        raise ValueError("twist range: twist_min_deg < twist_max_deg, within -180 .. 360 deg")
    hi.point_groups(hi.IndexSettings(point_group=s.point_group))      # (refuses a wrong group)
    if not 1 <= int(s.max_classes) <= 64:
        raise ValueError("max_classes: 1 to 64")
    hsc.check_counts(s.n_keep, s.max_scored, s.radius_a)
    sj = project.job(segments)
    if sj.type not in SEGMENT_TYPES:
        raise ValueError(f"HelicalScan: segments must be a 2D classification (or a Select of its classes), not "
                         f"{sj.name}: the scan scores class averages")
    if sj.status == "finished" and not hs.is_filament(project, sj) and not hj._filaments(project, sj):
        raise ValueError(f"HelicalScan: {sj.name} holds no filament segments (no psi priors from a filament picking)")
    params = dict(params_of(s), segments=sj.id)
    return project.new_job("HelicalScan", params, [sj], label or f"scan_on{sj.id:03d}")


# --------------------------------------------------------------------------------------------- the figure
@themed
def landscape_figure(path: str, land: dict, cands: list[dict], title_: str = "Helical symmetry scan"):
    """Per point group the scored grid (rise vs |twist|, colour = score), the listed candidates marked (rank)."""
    groups = [g for g in land if len(land[g]["score"])]
    n = max(1, len(groups))
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    w = max(4.0 * cols + 0.6, 7.0)                   # (one point group: wide enough for the subtitle and the axis labels)
    fig, axs = plt.subplots(rows, cols, figsize=(w, 3.3 * rows + 1.0), squeeze=False)
    fig.subplots_adjust(left=0.8 / w, right=0.97, top=top(fig, 1.0), bottom=0.55 / fig.get_figheight(), wspace=0.28, hspace=0.42)
    allv = np.concatenate([np.asarray(land[g]["score"]) for g in groups]) if groups else np.zeros(1)
    lo, hi_ = float(np.quantile(allv, 0.05)), float(allv.max())
    for i, ax in enumerate(axs.ravel()):
        if i >= n or not groups:
            ax.axis("off")
            continue
        g = groups[i]
        L = land[g]
        o = np.argsort(L["score"])
        ax.scatter(np.asarray(L["twist"])[o], np.asarray(L["rise"])[o], c=np.asarray(L["score"])[o], s=4,
                   cmap=T.density, vmin=lo, vmax=hi_, linewidths=0)
        for c in cands:
            if c["sym"] != g:
                continue
            col = T.series[0] if c["rank"] == 1 else T.ink2
            ax.plot([c["twist_deg"]], [c["rise_a"]], "o", ms=8 if c["rank"] <= 3 else 5, mfc="none", mec=col, mew=1.3)
            if c["rank"] <= 8:
                ax.annotate(str(c["rank"]), (c["twist_deg"], c["rise_a"]), xytext=(5, 3), textcoords="offset points",
                            color=col, fontsize=8, fontweight="bold")
        ax.set_yscale("log")
        from matplotlib.ticker import FuncFormatter, LogLocator
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))          # plain numbers (2, 5, 10, 20 Å), not 10^0, 6x10^0
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_xlabel("|twist| (°)")
        ax.set_ylabel("rise (Å)")
        ax.set_title(g, fontsize=10, color=T.ink2)
    title(fig, title_, "leave-one-view-out score of the class averages at every scanned lattice (colour)")
    fig.text(0.012, 1 - 0.58 / fig.get_figheight(), "circles: the listed candidates, numbered by rank", fontsize=9, color=T.ink2,
             va="top")
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------------------------- the run
def key(s: dict) -> str:
    c = s.get("chosen")
    if isinstance(c, dict) and c.get("rise_a"):
        return f"chosen {c['rise_a']:.3f} Å · {c['twist_deg']:.2f}° · {c.get('sym', 'C1')}"
    b = (s.get("candidates") or [None])[0]
    if not b:
        return ""
    tie = f" · {s.get('ties', 0)} tied" if s.get("ties") else ""
    return f"best {b['rise_a']:.3f} Å · ±{abs(b['twist_in_range']):.2f}° · {b['sym']}{tie} · not chosen"


def _rows(cands: list[dict]) -> list[dict]:
    keep = ("rank", "rise_a", "twist_deg", "twist_in_range", "sym", "cn", "score", "se", "behind_best", "behind_se",
            "tie_with_best", "pitch_a", "subunits_per_turn", "lines_explained", "lines_missing", "multiple_of",
            "same_lines_as", "same_pitch_as", "notes")
    return [{k: c.get(k) for k in keep if k in c} for c in cands]


def scan_route(project: Project, job: Job, sj: Job, s: HelicalScanSettings, dev, log=print, spectra=None,
               spectra_file: str = hs.FILE) -> tuple[dict, list[dict]]:
    """The scan of a HelicalScan (and of a HelicalSymmetry): the segments' spectra at the classification's own grid
    (written as `spectra_file` with its figure), unless spectra = (d, info) gives them already read (log10, as stored)
    with where they came from; the scan; its files (CANDIDATES, LANDSCAPE, the landscape figure). Returns (the summary
    without the "nothing chosen" warning, the candidates)."""
    t0 = time.perf_counter()
    if spectra is None:
        res, info = hj.segment_spectra(project, sj, SimpleNamespace(res_a=0.0), dev, log)
        hs.save(job.out(spectra_file), res)
        if spectra_file == hs.FILE:
            try:
                hs.spectra_figure(job.out("helical_spectra.png"), res)
            except Exception as e:                        # noqa: BLE001 - a picture of the file, not the result
                log(f"[helscan] spectra figure not drawn: {e}")
        d = hs.load(job.find(spectra_file))                # (log10 power spectra, as every reader has them)
    else:
        d, info = spectra
    m = d["meta"]
    counts = np.asarray(m["counts"], np.float64)
    if len(counts) < 2:
        raise ValueError(f"{sj.name}: no class averages in its spectra (a 2D classification is needed)")
    apix, dk = float(m["apix"]), float(m["dk"])
    width = hs._width(project, sj)
    radius = float(s.radius_a) or (0.5 * width if width else 0.0)
    r_lines = radius or hi.filament_radius(d["avg"][0], apix)
    lines = hi.observed_lines(d["sum_ps"][0], dk, r_lines)
    log(f"[helscan] {len(lines)} layer lines in the sum of {int(counts[0]):,} segments' power spectra "
        f"(radius {r_lines:.0f} A)")
    res_a = max(float(s.res_a or 0), 2.0 * apix)
    prep = hsc.prepare(d["avg"][1:], counts[1:], apix, res_a=res_a, radius_a=radius, max_classes=int(s.max_classes),
                       whiten=bool(s.whiten))
    classes = [int(m["classes"][1 + i]) for i in prep["classes"]]
    ss = hsc.ScanSettings(rise_min_a=float(s.rise_min_a), rise_max_a=float(s.rise_max_a),
                          twist_min_deg=float(s.twist_min_deg), twist_max_deg=float(s.twist_max_deg),
                          point_group=str(s.point_group or "C1"),
                          max_scored=int(s.max_scored), n_keep=int(s.n_keep))
    out = hsc.scan(prep, ss, lines, dk, dev, log)
    cands = out["candidates"]
    warnings = list(out["warnings"])
    if prep["img"].shape[0] < 4:
        warnings.append(f"only {prep['img'].shape[0]} class average(s) scored: the errors rest on few classes")
    if not lines:
        warnings.append("no layer line found in the segments' sum of power spectra: every grid point was scored "
                        "without the layer-line filter, and no candidate's line share is given")
    land = {g: dict(rise=v["rise"], twist=v["twist"], score=v["score"]) for g, v in out["landscape"].items()}
    from .project import _atomic                     # (the landscape and the candidates whole: hj._write_json)
    _atomic(job.out(LANDSCAPE), lambda tmp: np.savez(tmp, **{f"{g}_{k}": np.asarray(v[k]) for g, v in land.items()
                                                              for k in v}))
    doc = dict(job=job.name, segments=sj.name, spectra=info, classes=classes, lines=[
        dict(spacing_a=l["spacing_a"], z=l["z"], meridional=l["meridional"], n_min=l["n_min"], n_max=l["n_max"])
        for l in lines[:16]], candidates=_rows(cands), groups=out["groups"], prep=out["prep"], warnings=warnings,
        settings=params_of(s))
    hj._write_json(job.out(CANDIDATES), hi._clean(doc))
    try:
        landscape_figure(job.out("helscan_landscape.png"), land, cands)
    except Exception as e:                                # noqa: BLE001 - a picture of the file, not the result
        log(f"[helscan] landscape figure not drawn: {e}")
    ties = sum(1 for c in cands if c.get("tie_with_best"))
    summ = dict(candidates=hi._clean(_rows(cands[:12])), warnings=warnings, ties=ties, groups=out["groups"],
                prep=out["prep"], classes=len(classes), segments=int(counts[0]), lines=len(lines),
                rise_range_a=[s.rise_min_a, s.rise_max_a], twist_range_deg=[s.twist_min_deg, s.twist_max_deg],
                spectra=dict(job=sj.name, reused=info.get("reused")), seconds=round(time.perf_counter() - t0, 1))
    return summ, cands


def log_scan(cands: list[dict], warnings: list, log=print):
    for c in cands[:5]:
        log(f"[helscan] #{c['rank']}: {c['rise_a']:.4f} A / +-{abs(c['twist_in_range']):.3f} deg {c['sym']}  score "
            f"{c['score']:.4f} +- {c['se']:.4f}" + (" (tied with #1)" if c.get("tie_with_best") else "")
            + (f"  [{'; '.join(c['notes'][:2])}]" if c.get("notes") else ""))
    for w in warnings:
        log(f"[helscan] warning: {w}")


@logged
def run_helical_scan(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, HelicalScanSettings)
    dev = hs._device("auto")
    sj = project.job(job.params["segments"])
    summ, cands = scan_route(project, job, sj, s, dev, log)
    if cands:
        summ["warnings"].append("nothing is chosen yet: choose a symmetry on this page for a helical refinement (the "
                                "job proposes, the choice is yours)")
    project.set_status(job, "finished", summ)
    log_scan(cands, summ["warnings"], log)
    return summ


def spec():
    """The HelicalScan entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("HelicalScan", "candidate helical symmetries scanned over a rise / twist / point-group range, ranked "
                   "by how well each predicts held-out parts of the filament's 2D class averages; the user chooses one "
                   "for helical refinement", HelicalScanSettings,
                   (Input("segments", SEGMENT_TYPES, kind="job",
                          doc="filament segments' 2D classification (or a Select of its classes)"),),
                   helical_scan_job, run_helical_scan, key=key, holds=("helix",),
                   figures=("helscan_landscape.png", "helical_spectra.png"))

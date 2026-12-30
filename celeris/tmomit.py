# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Omit composite map from template-matching poses (Reconstruct `omit_composite`).

A map reconstructed at the poses a template search found carries the template's bias inside the search band: noise
aligned to the template reproduces the template (reconstruct.template_bias_warning). The template's own content is
taken out region by region: the atomic model the template was made from (or one fitted into it) is cut into
segments of `omit_segment` residues; for each segment the template is made again without the density within
`omit_radius_a` of the segment's atoms (at every symmetry copy), the picks' poses are refined locally against that
template on the micrographs (tm2d.refine_known: the cascade's last stage at the known positions, from starts moved by
`omit_jitter_deg` so the poses are found again rather than kept), and the particles are reconstructed at those poses
(Reconstruct's back-projection, the same half sets). Each segment's region is cut from its own reconstruction with a
soft mask and the pieces are stitched with partition-of-unity weights (voltools.composite_weights) into
composite_omit.mrc (zero outside the regions) and its two half maps. A control arm refines the same starts against the
full template, so the comparison isolates what the template held.

Per segment (omit_segments.csv, summary `omit`):
    omega          (sum_M V_full - sum_M V_omit) / sum_M V_full in the segment's mask M: the bias metric of Lucas,
                   Himes & Grigorieff 2023 in the form Zhang, Grant & Grigorieff 2026 state it (Methods: "Omega =
                   (sum_mask V_full - sum_mask V_omit) / sum_mask V_full"; 0 = the omitted density recovered in
                   full, 1 = none of it), each map less its solvent level; V_full = the control arm's map
    density_ratio  1 - omega: the omitted region's density in its own omit map relative to the full-template map
    ratio_tm       the same against the map at the template-match poses themselves (Reconstruct's map.mrc)
    template_leak  the omit template's density in the region relative to the full template's (the low-pass carries
                   some of the neighbours' density into it)
    cc / cc_control / cc_corrected   correlation of the omit map with the full-template map in M; the same with the
                   omit map's phases randomised past the control shell (Chen et al. 2013); (cc - cc_control) /
                   (1 - cc_control) = the agreement the frequencies past that shell add
    pose_moved_deg / shift_moved_a   median change of the poses against the control arm's

The composite's FSC is inflated by its masks: the same composite assembled from half maps whose phases are
randomised past the control shell gives the FSC the masks alone make, and the mask-corrected FSC = (FSC - FSC_rand) /
(1 - FSC_rand) past it (omit_composite.json, omit_composite.png). It is a regional number (small masked regions,
both halves aligned against the same templates): the control removes the masks' own correlation, not what the shared
templates put into both halves, so it is not the structure's resolution (beta-gal: composite 2.49 A, mask-corrected
2.75 A, the whole map at the template-match poses 2.95 A).

What the test covers: the poses of the picks the full template found, refined locally against each omit template. It
shows bias of that local refinement; it does not show bias in detection or selection (which picks were found). The
omit template is not empty in the region: its low-pass carries the neighbours' density in (template_leak; beta-gal
0.18 - 0.28 of the full template's).

Differences from Zhang, Grant & Grigorieff 2026: they ran an independent global 2DTM search with each omit template
and reconstructed from its own detections; here the picks found with the full template are refined locally against
each omit template (no new search; the selection of particles is the full template's - a pick that only the omitted
region made detectable stays). Their mask: within 3 A of the omitted atoms without 2 A about the C-alpha of the
neighbouring residues, overlaps given to the nearest omitted atom, a 2-voxel cosine edge; here within
`omit_radius_a` of the omitted atoms with a 2 A cosine edge, overlaps (omit_overlap > 0) averaged.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch

from . import gpu  # noqa: F401
from .plotstyle import themed

CONTROL_SEED = 101          # phase randomisation of the control arm (the half maps: CONTROL_SEED and + 1)
EDGE_A = 2.0                # the soft edge of the omitted region (A)
CACHE_GB = 4.0              # whitened micrographs kept on the host between arms
FIT_MIN_CC = 0.6            # the model must sit in the template: correlation of its blurred atoms with the blurred
                            # template where the model is (fit_cc) at least this, else the job is refused. beta-gal
                            # (6CVM fitted into the aligned EMD-7770, D2): 0.81; chain A alone 0.75 - 0.79; the fitted
                            # model moved 5 A 0.54, 10 A 0.38, turned 10 deg 0.59, 30 deg 0.34; 6CVM unfitted -0.04
REGION_MIN = 0.25           # a segment's region with less template density than this x the median over the model's
                            # atoms is reported (the model or that part of it lies outside the template)
MAX_PICK_ARMS = 4_000_000   # picks x (segments + 1) above this: refused up front (beta-gal 7,903 x 10 = 79k took 62 s
                            # on an RTX PRO 4000; ~0.8 ms per pick and arm there)
MS_PER_PICK_ARM = 1.0       # the runtime estimate logged before the arms (GPU; a CPU is ~50x slower)


# ---------------------------------------------------------------------------------------------- the model
def model_path(project, spec: str, template_job=None) -> str:
    """The model of omit_model: a job holding one (FitModel, RefineModel, ModelMap's model), a PDB / AlphaFold id or a
    file; empty: the template job's own model (a ModelMap or a fitted model)."""
    from .modelval import model_file, model_source
    s = str(spec or "").strip()
    jb = None
    if not s:
        jb = template_job
    elif s.isdigit() or (len(s) > 3 and s[:3].isdigit() and s[3] == "_"):
        try:
            jb = project.job(int(s[:3]) if not s.isdigit() else int(s))
        except (KeyError, ValueError):
            jb = None
    if jb is not None:
        p = model_file(jb)
        if p:
            return p
        m = (jb.params or {}).get("model")
        if m:
            return model_source(project, str(m))
        for i in jb.inputs or ():
            try:
                p = model_file(project.job(i))
            except (KeyError, ValueError):
                p = None
            if p:
                return p
        raise ValueError(f"omit_composite: {jb.name} holds no atomic model; give omit_model (a fitted model job, a PDB "
                         f"id or a .pdb / .cif file in the template map's frame)")
    if not s:
        raise ValueError("omit_composite needs an atomic model in the template map's frame: omit_model (a FitModel / "
                         "RefineModel job, a PDB id or a file), or a ModelMap template")
    return model_source(project, s)


def _ranges(text: str) -> list[tuple[str, int, int]]:
    """'A:100-180, B' -> [(chain, first, last)] (a chain alone: every residue)."""
    out = []
    for part in str(text or "").replace(";", ",").split(","):
        p = part.strip()
        if not p:
            continue
        ch, _, rng = p.partition(":")
        if not rng:
            out.append((ch.strip(), -10 ** 9, 10 ** 9))
            continue
        a, _, b = rng.partition("-")
        out.append((ch.strip(), int(a), int(b or a)))
    return out


def _resnum(r) -> int:
    d = "".join(c for c in str(r) if c.isdigit() or c == "-")
    try:
        return int(d)
    except ValueError:
        return 0


def segments(model, chains: str = "", residues: str = "", size: int = 10, overlap: int = 0,
             max_segments: int = 0) -> list[dict]:
    """The model's polymer residues (atoms not HETATM, a CA or a P) cut per chain into runs of `size` consecutive
    residues, each starting size - overlap after the last; residues: ranges "A:100-180" to cut (empty: all), chains:
    only these chains. Returns [{name, chain, first, last, n_res, atoms (index array)}] in file order; max_segments > 0:
    the first that many (a log says so)."""
    size = max(1, int(size))
    step = max(1, size - max(0, int(overlap)))
    want_ch = {c.strip() for c in str(chains or "").replace(";", ",").split(",") if c.strip()}
    rngs = _ranges(residues)
    keys, order = {}, []
    for i in range(len(model.xyz)):
        if model.het[i]:
            continue
        k = (str(model.chain[i]), str(model.resseq[i]))
        if k not in keys:
            keys[k] = []
            order.append(k)
        keys[k].append(i)
    poly = [k for k in order if any(str(model.name[i]).strip() in ("CA", "P") for i in keys[k])]
    if want_ch:
        poly = [k for k in poly if k[0] in want_ch]
    if rngs:
        poly = [k for k in poly if any(k[0] == c and a <= _resnum(k[1]) <= b for c, a, b in rngs)]
    out = []
    by_chain: dict = {}
    for k in poly:
        by_chain.setdefault(k[0], []).append(k)
    for ch, ks in by_chain.items():
        for s0 in range(0, len(ks), step):
            run = ks[s0:s0 + size]
            if not run:
                break
            atoms = np.array([i for k in run for i in keys[k]], np.int64)
            out.append(dict(name=f"{ch}:{run[0][1]}-{run[-1][1]}", chain=ch, first=str(run[0][1]), last=str(run[-1][1]),
                            n_res=len(run), atoms=atoms))
            if s0 + size >= len(ks):
                break
    if max_segments and len(out) > max_segments:
        out = out[:int(max_segments)]
    return out


def atom_offsets(xyz: np.ndarray, map_path: str, map_apix: float, n: int) -> np.ndarray:
    """Atom positions (n, 3) x y z in A from the centre voxel n // 2 of the map in map_path (its header origin): the
    frame of the template box and of the reconstruction (jobs.map_to_box keeps that voxel the centre)."""
    from .maputil import mrc_origin
    o = np.asarray(mrc_origin(map_path, map_apix), np.float64)
    return np.asarray(xyz, np.float64) - o - (n // 2) * float(map_apix)


def atom_mask(b: int, apix: float, xyz: np.ndarray, radius: float, edge: float = EDGE_A, sym: str = "C1"):
    """Sparse soft mask of the atoms xyz (A from the box centre, x y z) and every symmetry copy (S @ c, as
    tm2d.omit_weight_sym): 1 within radius of an atom, a cosine edge to radius + edge. Returns (flat indices of the
    (z, y, x) b^3 grid, values float32)."""
    from scipy.spatial import cKDTree
    from .abinitio import symmetry_ops
    reach = radius + edge
    idx_all, val_all = [], []
    for S in symmetry_ops(sym).double().numpy():
        c = np.asarray(xyz, np.float64) @ S.T
        lo = np.floor((c.min(0) - reach) / apix).astype(int) + b // 2
        hi = np.ceil((c.max(0) + reach) / apix).astype(int) + b // 2
        lo, hi = np.clip(lo, 0, b - 1), np.clip(hi, 0, b - 1)
        if np.any(hi < lo):
            continue
        gx, gy, gz = (np.arange(lo[k], hi[k] + 1) for k in range(3))
        Z, Y, X = np.meshgrid(gz, gy, gx, indexing="ij")
        pts = np.stack([(X - b // 2) * apix, (Y - b // 2) * apix, (Z - b // 2) * apix], -1).reshape(-1, 3)
        d, _ = cKDTree(c).query(pts, distance_upper_bound=reach)
        dd = np.minimum(d, reach)                   # (no atom within reach: d is inf)
        v = np.where(d <= radius, 1.0, np.where(np.isfinite(d), 0.5 + 0.5 * np.cos(np.pi * (dd - radius) / edge), 0.0))
        keep = v > 1e-4
        flat = (Z.reshape(-1) * b + Y.reshape(-1)) * b + X.reshape(-1)
        idx_all.append(flat[keep])
        val_all.append(v[keep].astype(np.float32))
    if not idx_all:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    idx, val = np.concatenate(idx_all), np.concatenate(val_all)
    o = np.argsort(idx, kind="stable")
    idx, val = idx[o], val[o]
    u, start = np.unique(idx, return_index=True)
    return u, np.maximum.reduceat(val, start)       # (symmetry copies overlapping: the larger)


def dense(sp, b: int, dev=None) -> torch.Tensor:
    """A sparse mask (indices, values) as a (b, b, b) tensor."""
    out = torch.zeros(b ** 3, dtype=torch.float32)
    out[torch.as_tensor(sp[0])] = torch.as_tensor(sp[1])
    out = out.reshape(b, b, b)
    return out.to(dev) if dev is not None else out


def phase_randomised(v: torch.Tensor, shell: int, seed: int) -> torch.Tensor:
    """v with the phases of every shell >= shell (cycles / box) replaced by those of white noise (Hermitian, as
    abinitio.corrected_masked_fsc), amplitudes kept."""
    from .maputil import kgrid3
    n = v.shape[0]
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    F = torch.fft.rfftn(v.float())
    N = torch.fft.rfftn(torch.randn(v.shape, generator=g).to(v.device))
    ph = N / N.abs().clamp_min(1e-30)
    sel = torch.round(kgrid3(n, v.device)) >= shell
    F = torch.where(sel, F.abs() * ph, F)
    return torch.fft.irfftn(F, s=v.shape)


# ---------------------------------------------------------------------------------------------- numbers
def _level(v: torch.Tensor, solvent: torch.Tensor) -> float:
    """The map's solvent level: its mean where the solvent mask is (nearly) zero."""
    s = solvent < 0.01
    return float(v[s].mean()) if bool(s.any()) else 0.0


def _wcc(a: torch.Tensor, c: torch.Tensor, w: torch.Tensor) -> float:
    sw = w.sum().clamp_min(1e-20)
    a_, c_ = a - (a * w).sum() / sw, c - (c * w).sum() / sw
    return float((w * a_ * c_).sum() / (torch.sqrt((w * a_ * a_).sum()) * torch.sqrt((w * c_ * c_).sum())).clamp_min(1e-30))


def region_numbers(omit: torch.Tensor, full: torch.Tensor, tmmap: torch.Tensor, w: torch.Tensor, solvent: torch.Tensor,
                   shell: int, seed: int) -> dict:
    """omega, density_ratio, ratio_tm and the correlations of module docstring for one region w (soft mask)."""
    o, f, t = (x - _level(x, solvent) for x in (omit, full, tmmap))
    so, sf, st = float((w * o).sum()), float((w * f).sum()), float((w * t).sum())
    cc = _wcc(o, f, w)
    ccr = _wcc(phase_randomised(o, shell, seed), f, w)
    return dict(omega=round(1 - so / sf, 4) if abs(sf) > 1e-20 else None,
                density_ratio=round(so / sf, 4) if abs(sf) > 1e-20 else None,
                ratio_tm=round(so / st, 4) if abs(st) > 1e-20 else None,
                cc=round(cc, 4), cc_control=round(ccr, 4),
                cc_corrected=round((cc - ccr) / (1 - ccr), 4) if ccr < 0.999 else None)


def template_leak(t_omit: torch.Tensor, t_full: torch.Tensor, w: torch.Tensor) -> float | None:
    """The omit template's positive density in the region w over the full template's."""
    a, c = float((w * t_omit.clamp_min(0)).sum()), float((w * t_full.clamp_min(0)).sum())
    return round(a / c, 4) if c > 1e-20 else None


def _angle_deg(A: torch.Tensor, B: torch.Tensor) -> np.ndarray:
    tr = (A.double() @ B.double().transpose(1, 2)).diagonal(dim1=1, dim2=2).sum(-1)
    return np.degrees(np.arccos(np.clip(((tr - 1) / 2).numpy(), -1, 1)))


# ---------------------------------------------------------------------------------------------- checks first
def fit_cc(vol: np.ndarray, vapix: float, xyz: np.ndarray, sym: str = "C1", res_a: float = 6.0) -> tuple:
    """How well the model sits in the template: both put on a grid of ~res_a / 2 and blurred by a Gaussian of
    sigma res_a / 3 (the atoms at every symmetry copy), their correlation where the blurred model exceeds 0.1 of its
    maximum (a model of part of the template still fits); and each atom's template
    density there (for the per-segment check). Returns (cc, density at each atom (n,), float)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .abinitio import symmetry_ops
    from .jobs import map_to_box
    n = vol.shape[0]
    box_a = n * float(vapix)
    m = int(min(n, max(32, math.ceil(box_a / (res_a / 2)))))
    m += m % 2
    a2 = box_a / m
    v = map_to_box(np.asarray(vol, np.float32), float(vapix), m, a2).numpy().astype(np.float64)
    sig = res_a / 3 / a2
    vb = gaussian_filter(v, sig)
    mm = np.zeros((m, m, m))
    for S in symmetry_ops(sym).double().numpy():
        c = np.asarray(xyz, np.float64) @ S.T / a2 + m // 2
        ii = np.round(c).astype(int)
        ok = np.all((ii >= 0) & (ii < m), 1)
        np.add.at(mm, (ii[ok, 2], ii[ok, 1], ii[ok, 0]), 1.0)
    mb = gaussian_filter(mm, sig)
    sup = mb > 0.1 * mb.max() if mb.max() > 0 else np.ones(mb.shape, bool)
    a, c = vb[sup] - vb[sup].mean(), mb[sup] - mb[sup].mean()   # (where the model is: a model of part of the
    cc = float((a * c).sum() / max(np.sqrt((a * a).sum()) * np.sqrt((c * c).sum()), 1e-30))   # template still fits)
    q = np.asarray(xyz, np.float64) / a2 + m // 2
    dens = map_coordinates(vb, [q[:, 2], q[:, 1], q[:, 0]], order=1, mode="constant", cval=0.0)
    return cc, dens


def prepare(project, s, qj, sym: str, n_picks: int | None = None, log=None) -> dict:
    """Everything the omit composite needs from the model and the template, checked before any reconstruction:
    the model (omit_model, else the template job's own), its segments (none: refused), its fit in the template
    (fit_cc >= FIT_MIN_CC, else refused - fit it with FitModel first), the symmetry (Reconstruct's = the template
    search's: the template is omitted at the search's copies), the work (picks x arms <= MAX_PICK_ARMS). Segments
    whose region holds little template density are listed (`outside`). Raises ValueError with what to do."""
    from .jobspec import settings_of
    from .modelval import read_model
    from .tm2d import TemplateMatchSettings, load_template
    if qj.type != "TemplateMatch":
        raise ValueError(f"omit_composite: the poses must be a TemplateMatch job's ({qj.name} is a {qj.type})")
    st = settings_of(qj, TemplateMatchSettings)
    tsym = str(st.sym or "C1").upper()
    if str(sym or "C1").upper() != tsym:
        raise ValueError(f"omit_composite: the reconstruction's symmetry {sym} differs from the template search's "
                         f"({qj.name}: {tsym}); the template is omitted at the search's symmetry copies, so set "
                         f"sym {tsym}")
    vol, vapix, vpath = load_template(project, st)
    tj = None
    if not st.template_file and str(st.template or "").strip() not in ("", "0", "none"):
        try:
            tj = project.job(int(st.template) if str(st.template).isdigit() else st.template)
        except (KeyError, ValueError):
            tj = None
    try:
        mpath = model_path(project, s.omit_model, tj)
    except Exception as e:                           # noqa: BLE001 - said below
        mpath, why = None, str(e)
    else:
        why = ""
    if not mpath or not os.path.exists(str(mpath)):
        raise ValueError("omit_composite needs an atomic model in the template's frame (omit_model: a FitModel job, a "
                         "PDB id or a file" + (f"; {why}" if why else "") + "): fit one with FitModel into the "
                         "template map first")
    try:
        model = read_model(mpath)
    except Exception as e:                           # noqa: BLE001 - said
        raise ValueError(f"omit_composite: cannot read the model {os.path.basename(str(mpath))}: {e}") from e
    segs = segments(model, s.omit_chains, s.omit_residues, s.omit_segment, s.omit_overlap)
    n_found = len(segs)
    if not segs:
        raise ValueError(f"omit_composite: no polymer residues (with a CA or P atom) of {os.path.basename(mpath)} in "
                         f"chains {s.omit_chains or 'all'} / residues {s.omit_residues or 'all'}")
    if s.omit_max_segments and n_found > s.omit_max_segments:
        segs = segs[:int(s.omit_max_segments)]
    xyz = atom_offsets(model.xyz, vpath, vapix, vol.shape[0])
    cc, dens = fit_cc(vol, vapix, xyz, tsym, max(4.0, float(st.res_a) * 1.5))
    if not cc >= FIT_MIN_CC:
        raise ValueError(f"omit_composite: the model {os.path.basename(mpath)} does not sit in the template "
                         f"({os.path.basename(vpath)}): correlation of the blurred model with the blurred template "
                         f"{cc:.2f} < {FIT_MIN_CC} - fit it into the template map with FitModel and give that job as "
                         f"omit_model")
    ref = float(np.median(dens)) if len(dens) else 0.0
    outside = []
    for g in segs:
        d = float(np.mean(dens[g["atoms"]])) if len(g["atoms"]) else 0.0
        g["template_density"] = round(d / ref, 3) if ref > 0 else None
        if ref > 0 and d < REGION_MIN * ref:
            outside.append(g["name"])
    work = None
    if n_picks is not None:
        work = int(n_picks) * (len(segs) + 1)
        if work > MAX_PICK_ARMS:
            raise ValueError(f"omit_composite: {n_picks:,} picks x {len(segs) + 1} arms = {work:,} pick refinements, "
                             f"more than {MAX_PICK_ARMS:,} (each arm refines every pick on the micrographs): fewer "
                             f"segments (omit_residues, omit_segment, omit_max_segments) or fewer picks (min_fit)")
    if log:
        log(f"[omit] model {os.path.basename(mpath)}: {n_found} segments" +
            (f", the first {len(segs)} (omit_max_segments)" if len(segs) < n_found else "") +
            f"; fit in the template cc {cc:.2f} (>= {FIT_MIN_CC})" +
            (f"; little template density at {', '.join(outside)}" if outside else ""))
    return dict(st=st, vol=vol, vapix=vapix, vpath=vpath, mpath=mpath, segs=segs, n_found=n_found, xyz=xyz,
                fit_cc=round(cc, 3), outside=outside, work=work)


# ---------------------------------------------------------------------------------------------- the arms
class Micrographs:
    """The picks' micrographs whitened at the template's pixel size, kept on the host up to CACHE_GB (whitened again
    beyond)."""

    def __init__(self, project, mic_job, wa: float, dark: bool, dev, search=None, records: dict | None = None):
        self.project, self.mic_job, self.wa, self.dark, self.dev = project, mic_job, wa, dark, dev
        self.search = search                         # (tm2d.Search: each micrograph's template B-factor, bf - the
        self.records = records or {}                 # one the TemplateMatch job recorded by stem, else measured)
        self.bf: dict = {}
        self.cache: dict = {}
        self.bytes = 0
        self.ctf: dict = {}

    def get(self, m: int):
        from .pipeline import _load_mic
        from .tm2d import Whitened, whiten
        if m in self.cache:
            w, ctf = self.cache[m]
            return Whitened(w.image.to(self.dev), w.apix, w.dk, w.curve.to(self.dev), w.inside, w.apix_x), ctf
        img, apix, ctf = _load_mic(self.project, self.mic_job, m)
        wh = whiten(img.to(self.dev), apix, self.wa, self.dark)
        c = (float(ctf.defocus_u), float(ctf.defocus_v), float(ctf.angle),
             float(getattr(ctf, "phase_shift", 0.0) or 0.0))           # (refine_known: a phase plate's shift too)
        if self.search is not None and m not in self.bf:  # the B-factor the search used on this micrograph
            b = (self.records.get(self.project.movie(m).get("stem")) or {}).get("template_b") if self.records else None
            self.bf[m] = float(b) if b is not None else self.search.template_b(img, apix, *c)
        del img
        nb = wh.image.numel() * 4
        if self.bytes + nb <= CACHE_GB * 1e9:
            self.cache[m] = (Whitened(wh.image.cpu(), wh.apix, wh.dk, wh.curve.cpu(), wh.inside, wh.apix_x), c)
            self.bytes += nb
        return wh, c


def refine_arm(S, vol, mics: Micrographs, movie: np.ndarray, xy: np.ndarray, A: torch.Tensor, dz0: np.ndarray,
               jitter_deg: float, seed: int, log=None, scale: float = 1.0) -> dict:
    """Every pick's pose refined against the template Volume vol (tm2d.refine_known), micrograph by micrograph, each
    with the working budget measured then (tm2d.budget: engine.gpu_free) x scale. Returns xy_a, A, dz, cc in the
    picks' order."""
    from .tm2d import Templates, budget, refine_known
    s = S.s
    n = len(xy)
    out = dict(xy_a=np.array(xy, np.float64), A=A.clone(), dz=np.array(dz0, np.float64), cc=np.zeros(n))
    for m in np.unique(movie):
        sel = np.nonzero(movie == m)[0]
        wh, ctf = mics.get(int(m))
        tm = Templates(vol, wh.apix, s.res_a, S.optics, wh, mics.bf.get(int(m), max(0.0, float(s.bfactor))))
        r = refine_known(wh, tm, xy[sel], A[sel], dz0[sel], S.dz, ctf, s.angle_step, s.psi_step,
                         jitter_deg=jitter_deg, seed=seed + int(m),
                         work=max(int(5e7), int(budget(S.dev) * scale)))
        out["xy_a"][sel], out["A"][torch.as_tensor(sel)], out["dz"][sel], out["cc"][sel] = \
            r["xy_a"], r["A"].float(), r["dz"], r["cc"]
        del wh, tm
    return out


def template_volume(S, vol: np.ndarray, vapix: float, diam: float, sp_t=None):
    """The search's template Volume (S.b at S.wa, as tm2d.Search) without the region sp_t (a sparse mask on that grid):
    (Volume, its real map)."""
    from .abinitio import Volume
    from .tm2d import prepare_map
    s = S.s
    w = None if sp_t is None else (1.0 - dense(sp_t, S.b, S.dev))
    v, _, _ = prepare_map(vol, vapix, S.b, S.wa, s.res_a, diam, omit=tuple(s.omit_sphere), dev=S.dev, sym=s.sym, weight=w)
    V = Volume(S.b, S.dev, pad=2, grid_correct=True)
    V.set_real(v)
    return V, v


def run_omit(project, job, s, qj, clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, half: np.ndarray, sym: str,
             b: int, pad: int, gc: bool, ctf_rows, poses: dict, tm_halves: tuple, solvent: torch.Tensor, fsc_unmasked,
             log=print, prep: dict | None = None, weight=None, ewald: float = 0.0) -> dict:
    """The omit composite of Reconstruct (module docstring): arms against the full template and each segment's omit
    template, reconstructed at the refined poses; writes composite_omit.mrc + halves, omit_regions.mrc,
    omit_segments.csv, omit_composite.json and .png. tm_halves: the half maps at the template-match poses (this job's);
    solvent: its solvent mask; fsc_unmasked: their unmasked FSC (the control shell); prep: prepare()'s checks (made here
when None); weight / ewald: the main reconstruction's per-image weights and Ewald sign, used in every arm. Each arm
that runs out of GPU memory is made again once at a quarter of the budget and pad 1; a second failure raises
gpu.OutOfMemoryError (Reconstruct keeps its own map and reports the omit part failed). Returns the summary's `omit`."""
    from . import progress
    from .engine import release_cache
    from .maputil import resolution_from_fsc, write_mrc
    from .pipeline import optics_of
    from .reconstruct import backproject, solve_halves
    from .tm2d import Search, measure_diameter
    from dataclasses import replace
    t_all = time.perf_counter()
    if prep is None:
        prep = prepare(project, s, qj, sym, len(idx), log=log)
    st, vol, vapix, mpath = prep["st"], prep["vol"], prep["vapix"], prep["mpath"]
    segs, n_found, xyz = prep["segs"], prep["n_found"], prep["xyz"]
    dev, box_a = clf.dev, clf.box_a
    apix = box_a / b
    mic_job = project.job(qj.params["micrographs"])
    optics = optics_of(project, mic_job)
    mi = project.micrographs(mic_job).set_index("movie_id")
    row0 = mi.iloc[0]
    diam = st.diameter_a if st.diameter_a > 0 else (qj.params.get("diameter_a") or measure_diameter(vol, vapix, st.res_a))
    S = Search(vol, vapix, replace(st, mode="exhaustive", membrane="off"), (int(row0["ny"]), int(row0["nx"])),
               float(row0["apix"]), optics, float(diam), dev)
    jitter = float(s.omit_jitter_deg) if s.omit_jitter_deg > 0 else float(st.angle_step)
    radius = float(s.omit_radius_a)
    # the picks (this job's particles, in its order) on their micrographs
    if "movie" not in poses:
        raise ValueError("omit_composite: the poses carry no micrograph (movie) column")
    movie = np.asarray(poses["movie"], np.int64)
    xy0 = np.stack([np.asarray(poses["x_a"], np.float64), np.asarray(poses["y_a"], np.float64)], 1)
    if "shift_x_a" in poses:
        xy0 = xy0 + np.stack([np.asarray(poses["shift_x_a"], np.float64), np.asarray(poses["shift_y_a"], np.float64)], 1)
    du_m = np.array([0.5 * (float(mi.loc[m, "defocus_u"]) + float(mi.loc[m, "defocus_v"])) for m in movie])
    if "defocus_u" in poses:
        dz0 = 0.5 * (np.asarray(poses["defocus_u"], np.float64) + np.asarray(poses["defocus_v"], np.float64)) - du_m
        dz0 = np.where(np.isfinite(dz0), dz0, 0.0)
    else:
        dz0 = np.zeros(len(movie))
    base_ctf = (clf.ctf_p[idx].clone().float() if ctf_rows is None else ctf_rows.clone()).cpu()
    from .tm2d import mic_records
    mics = Micrographs(project, mic_job, S.wa, st.dark, dev, search=S, records=mic_records(qj))
    h_tm = (tm_halves[0].cpu(), tm_halves[1].cpu())
    sol = solvent.cpu()
    shell = int(round(box_a / s.omit_control_a)) if s.omit_control_a > 0 else None
    if shell is None:
        fu = torch.as_tensor(fsc_unmasked).cpu().numpy()
        below = np.nonzero(fu < 0.8)[0]
        shell = int(below[0]) if len(below) else len(fu) - 1
    shell = max(2, min(shell, b // 2))
    # masks: the template's grid (S.b at S.wa) and the reconstruction's (b at apix)
    sp_t = [atom_mask(S.b, S.wa, xyz[g["atoms"]], radius, EDGE_A, sym) for g in segs]
    sp_r = [atom_mask(b, apix, xyz[g["atoms"]], radius, EDGE_A, sym) for g in segs]
    tot = torch.zeros(b ** 3)
    for sp in sp_r:
        tot[torch.as_tensor(sp[0])] += torch.as_tensor(sp[1])
    norm = tot.clamp_min(1.0)
    log(f"[omit] {len(segs)} segments of {s.omit_segment} residues (overlap {s.omit_overlap}) of "
        f"{os.path.basename(mpath)}, chains {s.omit_chains or 'all'}; region = within {radius:g} A of the omitted atoms "
        f"(+ {EDGE_A:g} A edge) at every {sym} copy; starts moved {jitter:g} deg and up to 1 px; control shell {shell} "
        f"({box_a / shell:.2f} A)")
    comp = [torch.zeros(b ** 3), torch.zeros(b ** 3)]
    ctrl = [torch.zeros(b ** 3), torch.zeros(b ** 3)]
    halfs = torch.as_tensor(half)

    def reconstruct(r_, pad_=pad):
        tt = t + torch.as_tensor(r_["xy_a"] - xy0, dtype=torch.float32)
        cr = base_ctf.clone()
        if s.pose_defocus:
            cr[:, :2] += torch.as_tensor(r_["dz"] - dz0, dtype=torch.float32)[:, None]
        vols = backproject(clf, idx, r_["A"].float(), tt, halfs, sym, b, pad=pad_, grid_correct=pad_ == 1, ctf_p=cr,
                           weight=weight, ewald=ewald)
        solve_halves(vols, regulariser=s.regulariser)
        hs = (vols[0].real().cpu(), vols[1].real().cpu())
        for v in vols:
            v.free_acc()
        del vols
        release_cache()
        return hs, tt

    from .abinitio import _is_oom

    def arm(sp_t, name):
        """One arm: its template, every pick refined, the half maps; again once at a quarter of the budget and pad 1
        when out of GPU memory."""
        for scale, pad_ in ((1.0, pad), (0.25, 1)):
            V_ = T_ = r_ = None
            try:
                V_, T_ = template_volume(S, vol, vapix, float(diam), sp_t)
                r_ = refine_arm(S, V_, mics, movie, xy0, A, dz0, jitter, int(s.seed), log, scale=scale)
                V_ = None
                h_, _ = reconstruct(r_, pad_)
                return r_, T_.cpu(), h_
            except Exception as e_:                  # noqa: BLE001 - only out of GPU memory is tried again
                if not _is_oom(e_):
                    raise
                if scale < 1.0:
                    raise gpu.OutOfMemoryError(f"omit_composite: out of GPU memory in the arm {name} at a quarter "
                                               f"of the working budget and pad 1 ({e_})") from e_
                log(f"[omit] {name}: out of GPU memory; again at a quarter of the working budget and pad 1")
            V_ = T_ = r_ = None
            release_cache()

    n_arms = len(segs) + 1
    log(f"[omit] {len(idx):,} picks x {n_arms} arms (the full template and {len(segs)} omit templates): about "
        f"{len(idx) * n_arms * MS_PER_PICK_ARM / 60e3 * (1 if gpu.is_gpu(dev) else 50):.1f} min "
        f"({'GPU' if gpu.is_gpu(dev) else 'CPU'} estimate; measured after the first arm)")
    steps = progress.Steps(n_arms, "omit arms", log=log, tag="[omit]", what="arm")
    t1 = time.perf_counter()
    r_full, T_full, hf = arm(None, "full template")
    full = 0.5 * (hf[0] + hf[1])
    tmm = 0.5 * (h_tm[0] + h_tm[1])
    took = time.perf_counter() - t1
    steps(1)
    log(f"[omit] full-template arm: poses moved {np.median(_angle_deg(r_full['A'], A)):.2f} deg / "
        f"{np.median(np.linalg.norm(r_full['xy_a'] - xy0, axis=1)):.2f} A (median) from the template match's; "
        f"{took:.0f} s an arm: ~{took * len(segs) / 60:.1f} min for {len(segs)} segments")
    rows = []
    for k, (g, spt, spr) in enumerate(zip(segs, sp_t, sp_r)):
        r_o, T_o, ho = arm(spt, g["name"])
        w_r = dense(spr, b)
        w_t = dense(spt, S.b)
        om = 0.5 * (ho[0] + ho[1])
        nums = region_numbers(om, full, tmm, w_r, sol, shell, CONTROL_SEED + 7 * k)
        wk = (w_r.reshape(-1) / norm)
        for j in (0, 1):
            comp[j] += wk * ho[j].reshape(-1)
            ctrl[j] += wk * phase_randomised(ho[j], shell, CONTROL_SEED + 2 * k + j).reshape(-1)
        row = dict(segment=g["name"], chain=g["chain"], first=g["first"], last=g["last"], residues=g["n_res"],
                   atoms=int(len(g["atoms"])), region_a3=round(float(w_r.sum()) * apix ** 3, 0), **nums,
                   template_leak=template_leak(T_o, T_full, w_t), template_density=g.get("template_density"),
                   pose_moved_deg=round(float(np.median(_angle_deg(r_o["A"], r_full["A"]))), 3),
                   shift_moved_a=round(float(np.median(np.linalg.norm(r_o["xy_a"] - r_full["xy_a"], axis=1))), 3),
                   cc_score=round(float(np.median(r_o["cc"] - r_full["cc"])), 4))
        rows.append(row)
        log(f"[omit] {g['name']}: density {row['density_ratio']} of the full-template map (Omega {row['omega']}), "
            f"{row['ratio_tm']} of the template-match map; template kept {row['template_leak']} there; cc {row['cc']} "
            f"(control {row['cc_control']}); poses moved {row['pose_moved_deg']} deg" + steps.tail())
        del ho, om, w_r, w_t, T_o
        steps(k + 2)
    c1, c2 = comp[0].reshape(b, b, b), comp[1].reshape(b, b, b)
    r1, r2 = ctrl[0].reshape(b, b, b), ctrl[1].reshape(b, b, b)
    from .abinitio import fsc_maps
    f = fsc_maps(c1, c2).numpy()
    fr = fsc_maps(r1, r2).numpy()
    fc = f.copy()
    sl = np.arange(len(f)) >= shell + 1
    fc[sl] = (f[sl] - fr[sl]) / np.clip(1 - fr[sl], 1e-6, None)
    res = dict(composite_a=round(float(resolution_from_fsc(f, box_a)), 2),
               control_a=round(float(resolution_from_fsc(fr, box_a)), 2),
               mask_corrected_a=round(float(resolution_from_fsc(fc, box_a)), 2),
               note="regional composite; mask-corrected only (not for the templates both halves share)")
    write_mrc(job.out("composite_omit.mrc"), (0.5 * (c1 + c2)).numpy(), apix)
    write_mrc(job.out("composite_omit_half1.mrc"), c1.numpy(), apix)
    write_mrc(job.out("composite_omit_half2.mrc"), c2.numpy(), apix)
    lab = torch.zeros(b ** 3)
    best = torch.zeros(b ** 3)
    for k, sp in enumerate(sp_r):
        ii, vv = torch.as_tensor(sp[0]), torch.as_tensor(sp[1])
        up = vv > best[ii]
        best[ii[up]] = vv[up]
        lab[ii[up]] = k + 1
    write_mrc(job.out("omit_regions.mrc"), (lab * (best >= 0.5)).reshape(b, b, b).numpy(), apix)
    import csv
    with open(job.out("omit_segments.csv"), "w", newline="", encoding="utf-8") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader()
        wtr.writerows(rows)

    def med(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return round(float(np.median(v)), 4) if v else None
    out = dict(model=project.rel(mpath) if hasattr(project, "rel") else mpath, segments=len(rows), segments_found=n_found,
               segment_residues=int(s.omit_segment), overlap=int(s.omit_overlap), radius_a=radius, jitter_deg=jitter,
               control_shell_a=round(box_a / shell, 2), resolution=res, density_ratio_median=med("density_ratio"),
               omega_median=med("omega"), ratio_tm_median=med("ratio_tm"), template_leak_median=med("template_leak"),
               cc_median=med("cc"), cc_control_median=med("cc_control"),
               full_arm_moved_deg=round(float(np.median(_angle_deg(r_full["A"], A))), 3),
               fit_cc=prep.get("fit_cc"), outside=prep.get("outside") or [],
               scope="local refinement of the full template's picks (no new search: not detection bias)",
               fsc_note="regional: small masked regions, both halves aligned against the same templates; the control "
                        "removes the masks' correlation, not the shared templates' - not the structure's resolution",
               seconds=round(time.perf_counter() - t_all, 1), table=rows)
    with open(job.out("omit_composite.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(out, fsc=[round(float(x), 4) for x in f], fsc_control=[round(float(x), 4) for x in fr],
                       fsc_mask_corrected=[round(float(x), 4) for x in fc], box_a=box_a, apix=apix), fh, indent=1)
    try:
        omit_figure(job.out("omit_composite.png"), rows, f, fr, fc, box_a, apix, shell,
                    f"{job.name} · {len(rows)} segments omitted · poses of {qj.name}")
    except Exception as e:                           # noqa: BLE001 - a figure never fails the job
        log(f"[omit] figure: {e}")
    log(f"[omit] composite of {len(rows)} omitted regions: FSC 0.143 at {res['composite_a']} A, phase-randomised "
        f"control {res['control_a']} A, mask-corrected {res['mask_corrected_a']} A (regional; not corrected for the "
        f"templates both halves share: not the structure's resolution); density in the omitted regions "
        f"{out['density_ratio_median']} of the full-template map (median Omega {out['omega_median']}); "
        f"{out['seconds']:.0f} s")
    return out


@themed
def omit_figure(path, rows, f, fr, fc, box_a, apix, shell, title_):
    """Per segment the omitted region's density (omit map / full-template map, and what the omit template kept there);
    the composite's half-map FSC, its phase-randomised control and the corrected curve."""
    from .plotstyle import T, plt, title, top
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.0), gridspec_kw=dict(width_ratios=[1.4, 1]))
    fig.subplots_adjust(left=0.07, right=0.98, top=top(fig, 0.75), bottom=0.2, wspace=0.25)
    x = np.arange(len(rows))
    d = [r["density_ratio"] if r["density_ratio"] is not None else np.nan for r in rows]
    tl = [r["template_leak"] if r["template_leak"] is not None else np.nan for r in rows]
    a1.bar(x, d, color=T.series[0], label="omit map / full-template map")
    a1.plot(x, tl, "o", color=T.accent, ms=4, label="omit template / full template")
    a1.axhline(1.0, color=T.ink3, lw=0.8, ls="--")
    a1.axhline(0.0, color=T.axis, lw=0.8)
    a1.set_xticks(x[:: max(1, len(x) // 12)])
    a1.set_xticklabels([rows[i]["segment"] for i in x[:: max(1, len(x) // 12)]], rotation=45, ha="right", fontsize=7)
    a1.set_ylabel("density in the omitted region")
    a1.legend(fontsize=7, frameon=False)
    s_ = np.arange(len(f)) / box_a
    for c, lab, col in ((f, "composite halves", T.series[0]), (fr, f"phases randomised past {box_a / shell:.1f} A",
                                                               T.ink3), (fc, "mask-corrected (regional)", T.series[2])):
        a2.plot(s_[1:], c[1:], color=col, lw=1.4, label=lab)
    a2.axhline(0.143, color=T.axis, lw=0.8, ls=":")
    a2.set_xlabel("spatial frequency (1/A)")
    a2.set_ylabel("FSC")
    a2.set_ylim(-0.1, 1.02)
    a2.legend(fontsize=7, frameon=False)
    title(fig, title_, "omitted regions: density relative to the full-template map; the composite's regional FSC "
                       "(both halves aligned against the same templates) and its phase-randomised control")
    fig.savefig(path)

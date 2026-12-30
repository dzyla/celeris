# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's mask editor (web/maskedit.js; endpoints in maskedit_api.py): a Create mask job's settings chosen
with the mask drawn on the map, recomputed on every change, then saved as that job.

    ed = editor(project, "25")               # or "41:2" (class 2); opened once, kept while it is used
    ed.suggest()                             # the automatic mask's settings (as auto_mask / MaskCreate's defaults)
    out = ed.preview(settings, level)        # dict: the numbers; out["mask"]: uint8 on the viewer's grid
    save(project, "25", settings)            # the MaskCreate job, queued (a LIGHT job), with exactly these settings

The editor reads the map once: the map shown (gallery.volume_payload of the whole box at <= SHOW voxels: a mask
reaches beyond the particle's cube), and the average of the half maps (or the map) and their half difference as
Fourier spectra cropped to the largest working grid a mask needs (masking._grid: voxels of ~low-pass / 4; at most
SPEC_GRID unless the suggested low-pass or a 4 A one needs more, up to SPEC_MAX). A preview then costs what the mask itself costs on that small
grid: the low-pass of the cropped spectrum (cached per low-pass, with the noise level and the histogram), and
masking.mask_core + _soften (the same functions make_mask and the job use), the mask resampled to the viewer's grid
by separable trilinear weights in the working grid's frame (masking.regrid's: working voxel j at map voxel j x n / nb),
so the saved job's mask.mrc is this preview at full size (preview_full). Everything is on the CPU: the dashboard opens no GPU context, and the queue's jobs keep
the GPUs.

Settings are MaskCreateSettings' fields, plus thr_mode: "auto" (threshold 0: sigma_level noise standard deviations,
at least 3 % of the peak - the job's own rule), "sigma" (sigma_level x the noise, no floor) or "value" (threshold,
map units of the low-passed map). Regions, markers, strokes and erased spheres are the job's strings ("sphere x y z r",
"remove domain x y z r", "remove x y z r x y z r ...", "inside x y z r"), so a saved job makes this mask from its
settings alone. Erasing (the page's Erase density) zeroes the low-passed map on the working grid inside / outside a
sphere (masking.erase_map, as make_mask): after the threshold is set on the map as it is, before everything else.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict

import numpy as np
import torch
from scipy import ndimage

from . import masking as mk

SPEC_GRID = 256         # spectra kept to at least this grid (working grids up to it: low-pass >= 4 x box / 256) ...
LOWPASS_FLOOR_A = 4.0   # ... and to the grid a low-pass of 4 A needs (voxels of 1 A: masks low-passed down to 4 A) ...
SPEC_MAX = 512          # ... at most this grid (box > 512 A: the floor rises; 512^3 spectra are ~0.5 GB each)
SHOW = 160              # the viewer's grid for the whole box
HIST_BINS = 120
CACHE_MASKS = 10        # previews kept per map (a slider moved back and forth)
CACHE_EDITORS = 2       # maps kept open
FIELDS = ("lowpass_a", "threshold", "sigma_level", "extend_a", "soft_a", "keep_frac", "max_pieces", "fill_holes",
          "n_segments", "segments", "include", "exclude", "within", "invert", "markers", "strokes", "local_res_mask",
          "local_res_percent", "local_res_cut", "local_res_min_a3", "local_res_map", "erase")
LOCAL_FLOATS = ("local_res_percent", "local_res_cut", "local_res_min_a3")
REGION_KINDS = ("include", "exclude", "within")
EDIT_KINDS = ("markers", "strokes", "erase")    # "remove domain x y z r" ...; "remove x y z r x y z r ..."; "inside x y z r" (Å)


def _crop_spec(ft: torch.Tensor, n: int, m: int) -> torch.Tensor:
    """The rfftn spectrum of an n-cube -> the frequencies of an m-cube (m <= n; masking._resize's crop)."""
    if m == n:
        return ft
    h = m // 2
    keep = torch.cat([torch.arange(h), torch.arange(n - h, n)])
    return ft[keep][:, keep][:, :, :h + 1]


def _weights(src: np.ndarray, n_in: int) -> torch.Tensor:
    """Linear interpolation weights (len(src) x n_in) at source coordinates src (voxel units of the input grid),
    clamped at the edges as masking.regrid does."""
    s = np.clip(src, 0, None)
    i0 = np.minimum(np.floor(s).astype(int), n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    w = s - i0
    W = np.zeros((len(src), n_in), np.float32)
    r = np.arange(len(src))
    np.add.at(W, (r, i0), 1 - w)
    np.add.at(W, (r, i1), w)
    return torch.as_tensor(W)


def cell_centres(start: int, crop: int, shape: int) -> np.ndarray:
    """Map voxel coordinates of the payload's voxel centres along one axis: gallery.volume_payload averages a crop of
    `crop` voxels from `start` into `shape` cells by adaptive average pooling, cell i = voxels floor(i crop / shape) ..
    ceil((i + 1) crop / shape) - 1, so its value sits at their mean (the cells overlap by one voxel where crop / shape
    is not whole: (i + 0.5) crop / shape - 0.5 was up to half a voxel off there). web/erasegeom.js axes is the same."""
    i = np.arange(shape, dtype=np.int64)
    lo, hi = (i * crop) // shape, ((i + 1) * crop + shape - 1) // shape
    return start + 0.5 * (lo + hi - 1)


def _resample(v: torch.Tensor, Wz: torch.Tensor, Wy: torch.Tensor, Wx: torch.Tensor) -> torch.Tensor:
    """Separable trilinear resampling of a cube (z, y, x) with per-axis weight matrices."""
    out = torch.tensordot(Wz, v, dims=([1], [0]))                    # (Sz, y, x)
    out = torch.tensordot(out, Wy, dims=([1], [1])).permute(0, 2, 1)  # (Sz, Sy, x)
    return torch.tensordot(out, Wx, dims=([2], [1]))                 # (Sz, Sy, Sx)


def _f(x, nd=3):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def defaults() -> dict:
    """MaskCreateSettings' defaults as editor settings."""
    import dataclasses
    d = {f.name: f.default for f in dataclasses.fields(mk.MaskCreateSettings) if f.name in FIELDS}
    d.update({k: list(d[k]) for k in ("segments",) + REGION_KINDS + EDIT_KINDS}, thr_mode="auto", variability="")
    return d


def settings_of_params(params: dict) -> dict:
    """A MaskCreate job's parameters (or form values) -> editor settings (the round trip of save)."""
    s = defaults()
    for k in FIELDS:
        if k in (params or {}) and params[k] not in (None, ""):
            s[k] = params[k]
    for k in ("segments",) + REGION_KINDS + EDIT_KINDS:
        v = s[k]
        if isinstance(v, str):
            v = [x.strip() for x in v.replace(";", ",").split(",") if x.strip()] if k == "segments" else \
                [x.strip() for x in v.split(";") if x.strip()]
        s[k] = [int(x) for x in v] if k == "segments" else [str(x) for x in v]
    for m in s["markers"]:
        mk.parse_marker(m)
    for m in s["strokes"]:
        mk.parse_stroke(m)
    for m in s["erase"]:
        mk.parse_erase(m)
    for k in ("lowpass_a", "threshold", "sigma_level", "extend_a", "soft_a", "keep_frac") + LOCAL_FLOATS:
        s[k] = float(s[k])
    s["local_res_mask"] = str(s["local_res_mask"] or "off").strip().lower()
    if s["local_res_mask"] not in mk.LOCAL_PURPOSES:
        raise ValueError(f"local_res_mask {s['local_res_mask']!r}: one of {', '.join(mk.LOCAL_PURPOSES)}")
    s["local_res_map"] = str(s["local_res_map"] or "").strip()
    v = (params or {}).get("variability")              # the job's Modes3D input (the editor keeps it with the settings)
    s["variability"] = "" if v in (None, "", 0, "0") else str(v).strip()
    for k in ("max_pieces", "n_segments"):
        s[k] = int(float(s[k]))
    for k in ("fill_holes", "invert"):
        s[k] = s[k] if isinstance(s[k], bool) else str(s[k]).strip().lower() in ("1", "true", "yes", "on")
    s["thr_mode"] = (params or {}).get("thr_mode") or ("value" if s["threshold"] else "auto")
    if s["thr_mode"] not in ("auto", "sigma", "value"):
        raise ValueError(f"thr_mode {s['thr_mode']!r}: auto, sigma or value")
    return s


class _Grid:
    """One low-pass: the working grid, the low-passed map, its noise level, histogram, and the shown map there."""

    def __init__(self, ed: "Editor", lp_a: float):
        t0 = time.perf_counter()
        n, apix = ed.n, ed.apix
        self.lp_a = lp_a
        self.nb, self.vox = mk._grid(n, apix, lp_a)
        if self.nb > ed.n1:
            raise ValueError(f"a low-pass of {lp_a:g} Å needs a {self.nb}-voxel grid; this editor works to "
                             f"{ed.lp_min:.1f} Å (the job itself takes any)")
        nb, vox = self.nb, self.vox
        avg = ed.real(ed.s_avg, nb)
        self.lp = mk._lowpass(avg, vox, lp_a)
        dif = ed.real(ed.s_dif, nb) if ed.s_dif is not None else None
        self._level = mk.level_maps(avg, dif, vox)      # other low-passes ("whole"), as the job makes them
        self._levels: OrderedDict = OrderedDict()
        self.values: dict = {}                          # local-resolution / variance maps on this grid, by source
        if dif is not None:                             # masking.noise_sigma, from the cropped spectra
            self.mu, self.sd = 0.0, mk._noise_sd(mk._lowpass(dif, vox, lp_a), avg)
            self.noise = "half-map difference"
        else:
            self.mu, self.sd = mk.solvent_stats(self.lp, vox, None)
            self.noise = "solvent outside the particle"
        self.peak = float(self.lp.max())
        self.cuts: dict = {}                        # domain cuts solved here (a dragged marker solves only itself)
        self._erased: OrderedDict = OrderedDict()   # erase lists -> (erased voxels, the erased low-passed map)
        self.disp = (avg if ed.s_disp is ed.s_avg else ed.real(ed.s_disp, nb)).numpy()
        a = self.lp.numpy()
        sub = a[::3, ::3, ::3]
        lo = min(self.mu - 4 * max(self.sd, 1e-12), float(np.percentile(sub, 1)))
        # up to the strong density, not the single peak voxel: a threshold (a few % of the peak) gets the width
        hi = min(self.peak, max(float(np.percentile(sub, 99.5)), self.mu + 4 * (self.auto(5.0) - self.mu)))
        self.hist_lo, self.hist_hi = lo, hi
        self.hist = np.histogram(a, bins=HIST_BINS, range=(lo, hi))[0]
        # resampling to the viewer's grid (the payload's crop of the box, in the padded cube's frame)
        h = ed.head
        sh, cs, cz = h["shape"], h.get("crop_start", [0, 0, 0]), h.get("crop_size", h["shape"])
        Ws = []
        x_maps = [ed.offset[ax] + cell_centres(cs[ax], cz[ax], sh[ax]) for ax in range(3)]   # map voxel coordinates
        for x_map in x_maps:
            Ws.append(_weights(x_map * (nb / n), nb))             # working voxel j at map voxel j n / nb (_resize);
                                                                  # (nb / n) first: grid_coords' order, the job's ties
        self.W_show = Ws
        self.nearest = [mk.nearest_index(x_map, n, nb) for x_map in x_maps]     # regrid_nearest's own rounding
        self.seconds = time.perf_counter() - t0

    def density(self, level: float) -> np.ndarray:
        """The shown map at or above a level on this grid, its dust (pieces under 1 % of the largest) left out as
        the viewer hides it; the last few levels kept."""
        key = round(level, 9)
        if not hasattr(self, "_dens"):
            self._dens = OrderedDict()
        d = self._dens.get(key)
        if d is None:
            d = self.disp >= level
            lab, k = ndimage.label(d)
            if k > 1:
                sz = np.bincount(lab.ravel())[1:]
                d = np.isin(lab, np.flatnonzero(sz >= max(0.01 * sz.max(), 1)) + 1)
            self._dens[key] = d
            while len(self._dens) > 3:
                self._dens.popitem(last=False)
        return d

    def erased(self, erase, n: int, apix: float):
        """(the voxels an erase list zeroes, g.lp with them zeroed) on this grid; (None, g.lp) for none. The last few
        kept (an erase list changes only by a press)."""
        key = tuple(erase)
        if not key:
            return None, self.lp
        hit = self._erased.get(key)
        if hit is None:
            zero = mk.erased_voxels(self.nb, n, apix, key)
            hit = self._erased[key] = (zero, mk.erase_map(self.lp, zero))
            while len(self._erased) > 4:
                self._erased.popitem(last=False)
        self._erased.move_to_end(key)
        return hit

    def auto(self, k: float) -> float:
        return max(self.mu + k * self.sd, self.mu + 0.03 * (self.peak - self.mu))

    def level(self, L: float):
        """masking.level_maps' (low-passed map, mu, sd) at L A, the last few kept (a "whole" mask's ladder)."""
        key = round(float(L), 6)
        hit = self._levels.get(key)
        if hit is None:
            hit = self._levels[key] = self._level(L)
            while len(self._levels) > 12:
                self._levels.popitem(last=False)
        return hit

    def info(self) -> dict:
        return dict(lowpass_a=round(self.lp_a, 2), grid=self.nb, voxel_a=round(self.vox, 3), mu=self.mu, sd=self.sd,
                    peak=self.peak, noise=self.noise, hist=self.hist.tolist(), hist_lo=self.hist_lo,
                    hist_hi=self.hist_hi)


class Editor:
    """One map opened for editing masks on it (see the module's docstring)."""

    def __init__(self, project, ref):
        from . import gallery
        from .jobinputs import parse_ref
        from .voltools import job_maps
        t0 = time.perf_counter()
        jr, k = parse_ref(ref)
        jm = job_maps(project, ref)
        self.job, self.cls = jm["name"], int(jm["cls"] or 0)
        self.root = str(project.root)
        self._local: dict = {}                          # local-resolution / variance maps of the box, by source
        self.job_id = project.job(jr).id
        self.ref = str(self.job_id) + (f":{self.cls}" if self.cls else "")
        self.apix = float(jm["apix"])
        self.res = float(jm["resolution_a"] or 8.0)
        v = torch.as_tensor(jm["map"]).float()
        halves = jm["half1"] is not None
        avg = 0.5 * (torch.as_tensor(jm["half1"]) + torch.as_tensor(jm["half2"])) if halves else v
        self.n = n = avg.shape[0]
        lp_auto = mk.lowpass_for(self.res, n * self.apix)
        n1 = max(SPEC_GRID, mk._grid(n, self.apix, lp_auto)[0], min(SPEC_MAX, mk._grid(n, self.apix, LOWPASS_FLOOR_A)[0]))
        self.n1 = n if n <= n1 else n1 + (n1 % 2)
        self.lp_min = next((x / 10 for x in range(10, 400) if mk._grid(n, self.apix, x / 10)[0] <= self.n1), 40.0)
        self.s_avg = _crop_spec(torch.fft.rfftn(avg), n, self.n1)
        self.s_dif = _crop_spec(torch.fft.rfftn(0.5 * (torch.as_tensor(jm["half1"]) - torch.as_tensor(jm["half2"]))),
                                n, self.n1) if halves else None
        self.s_disp = _crop_spec(torch.fft.rfftn(v), n, self.n1) if halves else self.s_avg
        del v, avg
        self.halves = halves
        self.source = str(jm["source"])
        self.payload = gallery.volume_payload(self.source, size=SHOW, dust=True, crop=False)
        hl = int(np.frombuffer(self.payload[:4], "<u4")[0])
        self.head = json.loads(self.payload[4:4 + hl])
        import mrcfile
        from .maputil import mrc_axes, zyx_shape
        with mrcfile.mmap(self.source, "r", permissive=True) as f:
            # a non-cubic file sits in the middle of the cube (voltools._read), in (z, y, x) order (read_mrc)
            shp = zyx_shape(f.data.shape, mrc_axes(f.header))
        self.offset = [n // 2 - s // 2 for s in shp] if len(shp) == 3 else [0, 0, 0]
        self._grids: OrderedDict = OrderedDict()
        self._masks: OrderedDict = OrderedDict()
        self.lock = threading.Lock()
        self.used = time.time()
        self.open_seconds = time.perf_counter() - t0

    def local(self, s: dict, g: _Grid) -> dict | None:
        """masking.local_values of these settings on grid g (the map of the box read / computed once per source,
        kept; its values on the grid kept by the grid), with the purpose and cut settings - prepare_local's `local`."""
        if s["local_res_mask"] == "off":
            return None
        var = s["variability"] if s["local_res_mask"] in ("core", "variable") else ""
        key = (s["local_res_map"], var)
        lv = self._local.get(key)
        if lv is None:
            from .project import Project
            from .voltools import job_maps
            prj = Project(self.root)

            def halves():
                jm = job_maps(prj, self.ref)
                return (jm["half1"], jm["half2"]) if jm["half1"] is not None else None
            lv = mk.local_values(prj, prj.job(self.job_id), self.cls, s["local_res_mask"], s["local_res_map"],
                                 var or None, halves, self.apix, self.res, self.n)
            self._local[key] = lv
        vals = g.values.get(key)
        if vals is None:
            vals = g.values[key] = mk.values_on_grid(lv["values"], g.nb)
        return dict({k: v for k, v in lv.items() if k != "values"}, values=vals, purpose=s["local_res_mask"],
                    percent=s["local_res_percent"], cut=s["local_res_cut"], min_a3=s["local_res_min_a3"])

    def real(self, spec: torch.Tensor, nb: int) -> torch.Tensor:
        """The map of a kept spectrum on an nb grid (masking._resize from the full map, values kept)."""
        return torch.fft.irfftn(_crop_spec(spec, self.n1, nb), s=(nb, nb, nb)) * (nb / self.n) ** 3

    def grid(self, lp_a: float) -> _Grid:
        key = round(float(lp_a), 3)
        g = self._grids.get(key)
        if g is None:
            g = self._grids[key] = _Grid(self, key)
            while len(self._grids) > 4:
                self._grids.popitem(last=False)
        self._grids.move_to_end(key)
        return g

    def lowpass_of(self, s: dict) -> float:
        lp = float(s.get("lowpass_a") or 0) or mk.lowpass_for(self.res, self.n * self.apix)
        return max(lp, self.lp_min) if not s.get("lowpass_a") else lp

    def describe(self) -> dict:
        return dict(job=self.job, job_id=self.job_id, cls=self.cls, ref=self.ref, box=self.n, apix=self.apix,
                    resolution_a=self.res, halves=self.halves, source=self.source, lowpass_min_a=self.lp_min,
                    offset_xyz=self.offset[::-1], head=self.head, open_seconds=round(self.open_seconds, 2))

    # ------------------------------------------------------------------------------------------------ the mask
    def _core(self, s: dict, g: _Grid, thr: float, colour: bool) -> dict:
        regions = {k: [mk.parse_region(r) for r in s[k]] for k in REGION_KINDS}
        info: dict = {}
        segs = tuple(int(x) for x in s["segments"])
        if len(g.cuts) > 200:
            g.cuts.clear()
        loc = self.local(s, g)
        # erased density (s["erase"]) zeroed on the low-passed working map, as make_mask does; the threshold was set
        # on the map before erasing (compute: g.auto), as the job sets it
        zero, lp0 = g.erased(s["erase"], self.n, self.apix)
        level = g.level if zero is None else mk._erased_levels(g.level, zero)
        lp, sel = mk.prepare_local(lp0, g.vox, thr, g.lp_a, loc, g.mu, g.sd, level, s["keep_frac"],
                                   s["fill_holes"], info)
        core, labels = mk.mask_core(lp, g.vox, thr, s["keep_frac"], s["max_pieces"], s["fill_holes"], segs,
                                    s["n_segments"] if segs else 0, regions["include"], regions["exclude"],
                                    regions["within"], info=info, markers=s["markers"], strokes=s["strokes"],
                                    cache=g.cuts, local=sel, erased=zero)
        info["local"] = mk.local_numbers(info, core, g.vox, loc)
        seg_all = None
        if colour and s["n_segments"]:
            # every voxel's segment (nearest peak), from the core the segments are cut from (mask_core's), to colour
            pre, _ = mk.mask_core(lp, g.vox, thr, s["keep_frac"], s["max_pieces"], s["fill_holes"], local=sel,
                                  erased=zero)
            seg_all = mk.segment_map(None, g.vox, pre, g.vox, lp, n_max=s["n_segments"], everywhere=True)
            labels = np.where(pre, seg_all, 0)
        if zero is not None:
            info["erased_a3"] = float((g.lp.numpy()[zero] > thr).sum() * g.vox ** 3)
        return dict(core=core, labels=labels, seg_all=seg_all, info=info, zero=zero)

    def compute(self, settings: dict, colour: bool = False) -> dict:
        """The mask of these settings on the working grid (cached): soft (nb^3), the core and its numbers."""
        s = settings_of_params(settings)
        lp_a = self.lowpass_of(s)
        g = self.grid(lp_a)
        if s["thr_mode"] == "value":
            thr = float(s["threshold"])
        elif s["thr_mode"] == "sigma":
            thr = g.mu + float(s["sigma_level"]) * g.sd
        else:
            thr = g.auto(float(s["sigma_level"]))
        key = json.dumps(dict(s, lowpass_a=lp_a, threshold=thr, thr_mode="", colour=bool(colour and s["n_segments"])),
                         sort_keys=True)
        hit = self._masks.get(key)
        if hit is not None:
            self._masks.move_to_end(key)
            return hit
        t0 = time.perf_counter()
        c = self._core(s, g, thr, colour)
        t1 = time.perf_counter()
        soft, dcore = mk._soften(c["core"], g.vox, s["extend_a"], s["soft_a"], dist=True)
        # a coarse map's soft edge on the finer grid make_mask builds it on (masking.edge_grid): the saved mask's,
        # brought to the working grid for the view and the numbers
        core_e, vox_e = mk.edge_grid(c["core"], g.vox, self.n, self.apix, s["soft_a"])
        fine = None
        if core_e.shape[0] != c["core"].shape[0]:
            fine = mk._soften(core_e, vox_e, s["extend_a"], s["soft_a"])
            soft = mk.regrid(torch.as_tensor(fine, dtype=torch.float32), g.nb).clamp(0, 1).numpy()
        if s["invert"]:
            soft = 1.0 - soft
            fine = None if fine is None else 1.0 - fine
        t2 = time.perf_counter()
        out = dict(settings=s, lp_a=lp_a, grid=g, thr=thr, soft=soft, fine=fine, core=c["core"], labels=c["labels"],
                   zero=c["zero"],
                   dcore=dcore.astype(np.float16),
                   seg_all=c["seg_all"], info=c["info"], seconds=dict(core=t1 - t0, soften=t2 - t1))
        self._masks[key] = out
        while len(self._masks) > CACHE_MASKS:
            self._masks.popitem(last=False)
        return out

    def shown(self, r: dict) -> bytes:
        """The mask on the viewer's grid, 0..1 -> 0..255 (as gallery.volume_payload's mask)."""
        if "shown" not in r:
            g = r["grid"]
            m = _resample(torch.as_tensor(r["soft"]), *g.W_show).clamp(0, 1).numpy()
            r["shown"] = (m * 255).astype(np.uint8).tobytes(order="C")
            if r["seg_all"] is not None:
                k = max(int(r["seg_all"].max()), 1)
                iz, iy, ix = g.nearest
                lab = r["seg_all"][iz][:, iy][:, :, ix]
                r["shown_seg"] = np.round(255.0 * lab / k).astype(np.uint8).tobytes(order="C")
        return r["shown"]

    def full(self, settings: dict) -> torch.Tensor:
        """The mask at the map's own grid: what the MaskCreate job writes (make_mask's interpolation)."""
        r = self.compute(settings)
        v = r["fine"] if r.get("fine") is not None else r["soft"]       # (a coarse map: the edge's finer grid)
        nb = v.shape[0]
        W = _weights(mk.grid_coords(self.n, nb), nb)
        return _resample(torch.as_tensor(v, dtype=torch.float32), W, W, W).clamp(0, 1)

    def stats(self, r: dict, level: float | None) -> dict:
        """The numbers beside the mask: volume, pieces, the shown density inside / cut, its distance to the soft
        edge, warnings."""
        g, s, soft = r["grid"], r["settings"], r["soft"]
        v3 = g.vox ** 3
        box_a3 = (self.n * self.apix) ** 3
        out = dict(threshold=r["thr"], threshold_sigma=_f((r["thr"] - g.mu) / max(g.sd, 1e-12), 2),
                   threshold_of_peak=_f((r["thr"] - g.mu) / max(g.peak - g.mu, 1e-12), 4), lowpass_a=r["lp_a"],
                   volume_a3=float(soft.sum() * v3), box_share=float(soft.mean()), box_a3=box_a3,
                   full_volume_a3=float((soft > 0.99).sum() * v3), core_volume_a3=float(r["core"].sum() * v3),
                   pieces=int(r["info"].get("pieces", 0)), pieces_kept=int(r["info"].get("pieces_kept", 0)),
                   piece_a3=[float(x * v3) for x in r["info"].get("piece_voxels", [])],
                   extend_a=s["extend_a"], soft_a=s["soft_a"], invert=s["invert"], warnings=[],
                   auto_seeds=r["info"].get("auto_seeds", []),
                   removed_a3=float(r["info"].get("edit_removed_voxels", 0) * v3),
                   erased_a3=float(r["info"].get("erased_a3", 0.0)))
        w = out["warnings"]
        w += r["info"].get("edit_notes", []) + mk.erase_notes(s["erase"], r["thr"])
        lo = r["info"].get("local")
        if lo:
            out["local"] = mk.local_summary(lo)
            if lo["purpose"] in ("core", "variable") and not lo["volume_a3"]:
                w.append(f"the {lo['purpose']} part is empty: raise the share or lower the smallest piece")
            if lo.get("note"):
                w.append(lo["note"])
        if r["labels"] is not None:
            lab = r["labels"]
            c = np.arange(g.nb) * g.vox                 # working voxel j at j x vox (_resize's frame)
            segs = []
            for k in range(1, int(lab.max()) + 1):
                z, y, x = np.nonzero(lab == k)
                if len(z):
                    segs.append(dict(segment=k, volume_a3=round(float(len(z) * v3)),
                                     centre_a=[round(float(c[x].mean()), 1), round(float(c[y].mean()), 1),
                                               round(float(c[z].mean()), 1)]))
            out["segments"] = segs
            out["n_segment_colours"] = int(r["seg_all"].max()) if r["seg_all"] is not None else 0
        if not out["core_volume_a3"]:
            w.append("nothing above the threshold: lower it")
        if level is not None and not s["invert"]:
            dens = g.density(float(level))
            if r["zero"] is not None:                   # erased density is gone from the map: not "cut off"
                dens = dens & ~r["zero"]
            if dens.any():
                inside = float((soft[dens] >= 0.5).mean())
                cut = float((soft[dens] < 0.05).mean())
                # how far inside the mask's outer edge (where the cosine reaches 0) the shown density lies: the
                # distance still to go from each density voxel, extend + soft less its distance from the core
                d = (s["extend_a"] + s["soft_a"]) - r["dcore"][dens & (soft >= 0.05)].astype(np.float32)
                if not d.size:
                    d = np.zeros(1, np.float32)
                out.update(level=float(level), density_inside=inside, density_cut=cut,
                           edge_min_a=_f(d.min(), 1), edge_p1_a=_f(np.percentile(d, 1), 1),
                           edge_median_a=_f(np.median(d), 1))
                if cut > 0.01 and not (s["segments"] or s["exclude"] or s["within"] or s["max_pieces"] or s["markers"]
                                       or s["strokes"] or s["local_res_mask"] in ("core", "variable")):
                    w.append(f"the mask cuts the density: {100 * cut:.1f} % of what is shown lies outside it "
                             "(lower the threshold or grow the mask)")
                elif cut > 0.01 and not (s["markers"] or s["strokes"]):
                    w.append(f"{100 * cut:.1f} % of the shown density is outside the mask (left out on purpose?)")
                elif (out["edge_p1_a"] is not None and out["edge_p1_a"] < max(2.0, 0.5 * s["soft_a"])
                      and not (s["markers"] or s["strokes"])):      # a domain cut off touches the edge by design
                    w.append(f"the density comes within {out['edge_p1_a']:.1f} Å of the mask's outer edge: grow it "
                             "(Extend) for a margin of solvent")
        if not s["invert"]:
            faces = max(float(np.abs(f).max()) for f in (soft[0], soft[-1], soft[:, 0], soft[:, -1], soft[:, :, 0],
                                                         soft[:, :, -1]))
            if faces > 0.05:
                w.append("the mask reaches the box edge: FSC and sharpening need some solvent all round")
        px = s["soft_a"] / self.apix
        if not s["invert"] and (s["soft_a"] < 5.0 or px < 4):
            w.append(f"a soft edge of {s['soft_a']:g} Å ({px:.1f} px) is sharp: the mask alone can correlate half maps "
                     "and raise the FSC (6 Å / 6 px or more is safer)")
        if out["box_share"] > 0.6 and not s["invert"]:
            w.append(f"{100 * out['box_share']:.0f} % of the box: this barely masks anything")
        return out

    def explain(self, r: dict, auto_lp: bool = False) -> str:
        """In words: what the settings chose and why (the suggestion's text)."""
        g, s, st = r["grid"], r["settings"], self.stats(r, None)
        lp = (f"low-pass {r['lp_a']:.1f} Å (1.5 × the map's {self.res:.2f} Å, within 8–15 Å)" if auto_lp
              else f"low-pass {r['lp_a']:.1f} Å")
        if s["thr_mode"] == "auto" and abs(r["thr"] - (g.mu + s["sigma_level"] * g.sd)) > 1e-9 * max(abs(r["thr"]), 1):
            thr = (f"threshold {r['thr']:.4g} = 3 % of the peak ({st['threshold_sigma']} σ; {s['sigma_level']:g} σ of "
                   f"the noise would be lower)")
        else:
            thr = f"threshold {st['threshold_sigma']} σ of the noise ({g.noise}) = {r['thr']:.4g}"
        pieces = (f"{st['pieces_kept']} of {st['pieces']} pieces kept (under {100 * s['keep_frac']:g} % of the "
                  f"largest dropped)" if st["pieces"] > 1 else "one piece")
        return (f"{lp}; {thr}; {pieces}; +{s['extend_a']:g} Å, soft {s['soft_a']:g} Å; "
                f"{100 * st['box_share']:.0f} % of the box ({st['volume_a3'] / 1e6:.2f} M Å³)")

    def suggest(self) -> dict:
        """The automatic mask's settings (MaskCreate's defaults = the refinements' auto_mask: low-pass 1.5 x the
        resolution at least 8 A, at most a quarter of the box but never below 15 A: masking.lowpass_for, 5 noise sd, +3 A, soft 6 A, pieces >= 5 % of the largest) with its text."""
        s = defaults()
        r = self.compute(s)
        return dict(settings=dict(s, lowpass_a=round(r["lp_a"], 2)), threshold=r["thr"],
                    text=self.explain(dict(r, settings=dict(r["settings"], **s)), auto_lp=True))

    def preview(self, settings: dict, level: float | None = None, colour: bool = False) -> dict:
        t0 = time.perf_counter()
        with self.lock:
            self.used = time.time()
            n_before = len(self._masks)
            r = self.compute(settings, colour)
            cached = r.get("_used", False) and len(self._masks) == n_before
            r["_used"] = True
            t1 = time.perf_counter()
            mask = self.shown(r)
            t2 = time.perf_counter()
            out = self.stats(r, level)
            t3 = time.perf_counter()
            out.update(grid=r["grid"].info(), settings=dict(r["settings"], lowpass_a=round(r["lp_a"], 3)),
                       mask=mask, segment_colours=r.get("shown_seg"),
                       seconds=dict(total=round(t3 - t0, 3), mask=round(t1 - t0, 3), resample=round(t2 - t1, 3),
                                    stats=round(t3 - t2, 3), grid=round(r["grid"].seconds, 3), cached=bool(cached)))
        return out

    def job_settings(self, settings: dict) -> dict:
        """The MaskCreate settings that make exactly this preview: the low-pass and threshold resolved to numbers,
        the class, regions as the job's strings."""
        r = self.compute(settings)
        s = dict(r["settings"])
        thr = float(r["thr"])
        out = {k: s[k] for k in FIELDS}
        out.update(lowpass_a=round(r["lp_a"], 6), threshold=thr if thr != 0 else 1e-12, cls=self.cls,
                   sigma_level=round((thr - r["grid"].mu) / max(r["grid"].sd, 1e-12), 3),
                   segments=tuple(int(x) for x in s["segments"]),
                   **{k: tuple(s[k]) for k in REGION_KINDS + EDIT_KINDS})
        lo = r["info"].get("local") or {}
        if lo.get("cut") is not None and lo["purpose"] in ("core", "variable"):
            out["local_res_cut"] = float(lo["cut"])      # resolved, as the threshold: the job cuts exactly here
        return out


_editors: OrderedDict = OrderedDict()
_lock = threading.Lock()


def editor(project, ref) -> Editor:
    """The open editor of a map (a job reference, "job:class"), opened when new or when its files changed."""
    from .jobinputs import map_paths, parse_ref
    import os
    jr, k = parse_ref(ref)
    j = project.job(jr)
    m = map_paths(j, int(k or 0), project)
    stamp = tuple((p, os.path.getmtime(p)) for p in (m["map"], m["half1"], m["half2"]) if p and os.path.exists(p))
    key = (str(project.root), j.id, int(m["cls"] or 0), stamp)
    with _lock:
        ed = _editors.get(key)
        if ed is not None:
            _editors.move_to_end(key)
            return ed
    ed = Editor(project, f"{j.id}:{m['cls']}" if m["cls"] else j.id)
    with _lock:
        _editors[key] = ed
        while len(_editors) > CACHE_EDITORS:
            _editors.popitem(last=False)
    return ed


def save(project, ref, settings: dict, label: str = ""):
    """The MaskCreate job of these editor settings on this map, queued (it runs on the CPU beside any GPU job)."""
    from .scheduler import queue_job
    ed = editor(project, ref)
    s = ed.job_settings(settings)
    var = settings_of_params(settings)["variability"] if s["local_res_mask"] in ("core", "variable") else ""
    j = queue_job(project, "MaskCreate", {"map": ed.ref, **({"variability": var} if var else {})}, s, label or "")
    from . import audit
    audit.record(project, "mask.saved", j, map=str(ed.ref), settings=s)
    return j

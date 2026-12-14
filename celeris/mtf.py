# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Detector MTF curves for sharpening (SharpenSettings.mtf and the refinement jobs' mtf): which detector recorded a map's
movies, and where its curve is.

No curves are bundled. RELION's measured curves (relion/data/mtf_*.star: K2 300 kV, Falcon 2 / 3EC / 4EC at 200 and
300 kV, DE-20) are part of RELION and come under its GPL-2; Celeris has no licence that allows shipping them, so "auto"
looks for them in a RELION installation on this machine (RELION's data/ folder: $RELION_MTF_DIR, next to the
relion_refine program, ~/relion/data, /opt/relion*/data, /usr/local/share/relion/data) or next to the movies (a
dataset's own curve under RELION's file name, e.g. the RELION tutorial's mtf_k2_200kV.star) and uses no correction
when none is there. There is no K3 curve in RELION (Gatan publishes none in that form), and no curve is made up for it.

    mtf = ""        no correction
    mtf = "auto"    detector from the frame size of the map's movies (K2 3838 x 3710, K3 5760 x 4092, Falcon / EER
                    4096 x 4096, each also at 2 x for super-resolution / EER upsampling), voltage from the MotionCtf
                    job; RELION's curve for that detector and voltage if one is found (Falcon at 4096^2: an EER movie
                    is a Falcon 4 / 4i, an MRC / TIFF one Falcon 4 too unless the job's kV has only a Falcon 3 curve).
                    The MTF pixel is the detector's physical one (the motion job's pixel size x the super-resolution
                    factor), so binning later does not shift the curve
    mtf = "ideal"   an ideal counting detector's pixel MTF |sinc(pi f)| (f in cycles per physical pixel; 0.64 at
                    Nyquist; McMullan, Faruqi & Henderson, Methods Enzymol 579 (2016) 1-17). Real detectors are below it
                    (RELION's Falcon 4EC 300 kV 0.09, K2 0.39 at Nyquist): an upper bound that corrects only the pixel
                    aperture
    mtf = <path>    a RELION MTF .star (rlnResolutionInversePixel, rlnMtfValue)
"""
from __future__ import annotations

import glob
import os
import shutil

import numpy as np

# RELION's file per (detector, kV) - the names as RELION ships them
RELION_FILES = {("k2", 300): "mtf_k2_300kV.star", ("k2", 200): "mtf_k2_200kV.star", ("falcon4", 300): "mtf_falcon4EC_300kV.star",
                ("falcon4", 200): "mtf_falcon4EC_200kV.star", ("falcon3", 300): "mtf_falcon3EC_300kV.star",
                ("falcon3", 200): "mtf_falcon3EC_200kV.star", ("falcon2", 300): "mtf_falcon2_300kV.star",
                ("de20", 300): "mtf_de20_300kV.star"}
# physical frame size (nx, ny) -> detector
DETECTORS = {(3838, 3710): "k2", (3710, 3838): "k2", (5760, 4092): "k3", (4092, 5760): "k3", (4096, 4096): "falcon4",
             (5120, 3840): "de20", (3840, 5120): "de20"}


def relion_data_dirs() -> list[str]:
    """Folders that may hold RELION's MTF files, the existing ones in order of preference."""
    out = []
    if os.environ.get("RELION_MTF_DIR"):
        out.append(os.environ["RELION_MTF_DIR"])
    exe = shutil.which("relion_refine") or shutil.which("relion_postprocess")
    if exe:
        b = os.path.dirname(os.path.realpath(exe))
        out += [os.path.join(b, "..", "data"), os.path.join(b, "..", "..", "data"),
                os.path.join(b, "..", "share", "relion", "data")]
    home = os.path.expanduser("~")
    out += [os.path.join(home, "relion", "data"), os.path.join(home, "software", "relion", "data"),
            *sorted(glob.glob("/opt/relion*/data")), "/usr/local/share/relion/data", "/usr/share/relion/data"]
    seen, keep = set(), []
    for d in out:
        d = os.path.normpath(d)
        if d not in seen and os.path.isdir(d):
            seen.add(d)
            keep.append(d)
    return keep


def find_relion_mtf(detector: str, kv: float, dirs: list[str] | None = None) -> str:
    """The path of RELION's curve for this detector and voltage, '' if there is none on this machine."""
    name = RELION_FILES.get((detector, int(round(kv))))
    if not name:
        return ""
    for d in relion_data_dirs() if dirs is None else dirs:
        p = os.path.join(d, name)
        if os.path.exists(p):
            return p
    return ""


def frame_shape(path: str) -> tuple[int, int] | None:
    """(nx, ny) of a movie's frames as stored (EER: the detector's 4096^2, before upsampling), None if unreadable."""
    from . import pathmap
    path = pathmap.native(path)  # (recorded on WSL or Windows: pathmap)
    p = path.lower()
    try:
        if p.endswith((".tif", ".tiff", ".eer")):
            import tifffile
            with tifffile.TiffFile(path) as t:
                sh = t.series[0].shape
                return int(sh[-1]), int(sh[-2])
        import mrcfile
        with mrcfile.open(path, header_only=True, permissive=True) as m:
            return int(m.header.nx), int(m.header.ny)
    except Exception:                                 # noqa: BLE001 - unknown detector
        return None


def detector_of(shape: tuple[int, int] | None) -> tuple[str, int]:
    """(detector, super-resolution factor) from a frame size (nx, ny); ('', 1) if unknown."""
    if shape is None:
        return "", 1
    for f in (1, 2):
        d = DETECTORS.get((shape[0] // f, shape[1] // f)) if shape[0] % f == 0 and shape[1] % f == 0 else None
        if d:
            return d, f
    return "", 1


def ideal_counting(f_inv_pixel: np.ndarray) -> np.ndarray:
    """|sinc(pi f)| (np.sinc includes the pi), f in cycles per physical pixel: the pixel aperture of an ideal counting
    detector (McMullan, Faruqi & Henderson 2016)."""
    return np.abs(np.sinc(np.asarray(f_inv_pixel, float)))


def auto_mtf(project, job, log=print) -> tuple[str, float, str]:
    """For mtf="auto": (RELION curve path or '', physical detector pixel in A or 0, what was found) from the MotionCtf
    job (and its movies) that a map's particles descend from."""
    mc = project.ancestor(job, "MotionCtf")
    if mc is None:
        return "", 0.0, "no MotionCtf job upstream (imported particles): no MTF correction"
    imp = project.ancestor(mc, "Import")
    mv = project.movies(imp) if imp is not None else project.movies()
    if not len(mv):
        return "", 0.0, f"{mc.name}: no movies: no MTF correction"
    path = str(mv["path"].iloc[0])
    path = project.abs(path)
    eer = path.lower().endswith(".eer")
    det, sr = detector_of(frame_shape(path))
    kv = float(mc.params.get("kv", 300.0))
    if eer:
        det, sr = "falcon4", int(mc.params.get("eer_upsampling", 1) or 1)
    apix = float(mc.params.get("apix", 0.0)) * sr
    if not det:
        return "", 0.0, f"{os.path.basename(path)}: detector not known from its frame size: no MTF correction"
    # RELION's data folder, or the movies' folder and the one above it (a dataset that ships its curve with RELION's
    # file name: the RELION tutorial's mtf_k2_200kV.star)
    dirs = relion_data_dirs() + [os.path.dirname(path), os.path.dirname(os.path.dirname(path))]
    p = find_relion_mtf(det, kv, dirs)
    if not p and det == "falcon4" and not eer:
        p = find_relion_mtf("falcon3", kv, dirs)
        det = "falcon3" if p else det
    if not p:
        where = ", ".join(dirs)
        return "", apix, f"{det} at {kv:.0f} kV: no MTF curve ({where}): no MTF correction"
    return p, apix, f"{det} at {kv:.0f} kV: {p} at {apix:.4f} A/px (physical pixel)"

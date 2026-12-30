# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Class2D starting classes (`init_refs`, opt-in): some of a classification's classes start from given images - another
job's class averages or an .mrc / .mrcs file - instead of averages of random particles; the other classes start as
usual (engine Classifier2D.init_classes, Params.init_classes and init_hold_iter).

Spec: items separated by spaces or ";". An item is a job (number or name) with optional class numbers - "119" (all
its classes), "119:10", "119:10,9", "119:3-5" - or an .mrc / .mrcs path with optional image numbers counted from 1
("refs.mrcs:2,5"; a cryoSPARC class_averages file holds class c as image c + 1). A Class2D / ClassAverages job gives
its classes.mrcs (class numbers as in the job; a stopped Class2D the classes of its last kept iteration, lastiter.py),
a 2D Select its selected_classes.mrcs (the classification's numbers).

`prepare` puts each image on the particles' sampling: the background (mean of the outer ring) subtracted, Fourier
rescaled to the particles' pixel size, cut or padded about the centre (pixel b // 2, as the engine centres classes) to
the particles' box. The engine (Params.init_match) then low-passes them as the random starts and scales each to their
mean power, applies the class mask, and with Params.init_hold_iter holds them (Classifier2D._held_classes). Nothing
here runs unless init_refs is set.

Measured (a cryoSPARC-classified test set, 4,090 particles, a rare view and a look-alike; K 10 / 50, march_margin
0 / 10, two seeds): seeds from Celeris averages or from the reference program's own averages of the two views did not
separate them better (purity of the rare view's classes 0.60-0.66 vs 0.60-0.65 unseeded; look-alike share 22-27 % vs
25-26 %); held 5 iterations: the same. Held noise seeds emptied within 5 iterations.
"""
from __future__ import annotations

import os
import re

import numpy as np

from .maputil import read_mrc

MRC_EXT = (".mrc", ".mrcs", ".st", ".map")
_NUMS = re.compile(r"^\s*\d+(\s*-\s*\d+)?(\s*,\s*\d+(\s*-\s*\d+)?)*\s*$")


def _numbers(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        lo, hi = int(a), int(b or a)
        if lo < 1 or hi < lo:
            raise ValueError(f"init_refs: {part.strip()!r} - class / image numbers count from 1")
        out.extend(range(lo, hi + 1))
    return out


def parse(spec: str) -> list[tuple[str, list[int] | None]]:
    """[(source, numbers or None for all)] of an init_refs text; a source is a job reference or a file path."""
    items = []
    for tok in re.split(r"[;\s]+", str(spec or "").strip()):
        if not tok:
            continue
        src, sep, tail = tok.rpartition(":")
        if sep and src and _NUMS.match(tail) and not (len(src) == 1 and src.isalpha()):   # (not "C:\..." alone)
            items.append((src, _numbers(tail)))
        else:
            items.append((tok, None))
    return items


def is_file(source: str) -> bool:
    return source.lower().endswith(MRC_EXT) or os.sep in source or "/" in source


def _job_images(project, ref: str):
    """(images, pixel size, class numbers of the images, label) of a job's class averages."""
    from .picktemplates import _two_d
    j = project.job(ref)
    two = _two_d(project, j)
    if two is None:
        raise ValueError(f"init_refs: {j.name} ({j.type}) has no 2D class averages (a Class2D, ClassAverages or a 2D "
                         "Select of one)")
    _, ks, _ = two
    from . import lastiter                           # a stopped Class2D: the classes of its last kept iteration
    rec = lastiter.class2d_record(j)                 # (lastiter.py, as its gallery) - a new classification can start
    path = rec["paths"]["classes"] if rec is not None else \
        j.find("selected_classes.mrcs") if j.type == "Select" else j.find("classes.mrcs")
    if not path:
        raise ValueError(f"init_refs: {j.name} has no class averages yet")
    imgs, apix = read_mrc(path)
    imgs = imgs[None] if imgs.ndim == 2 else imgs
    nums = list(range(1, len(imgs) + 1)) if ks is None else list(ks[:len(imgs)])
    return imgs, apix, nums, j.name


def load(spec: str, project=None) -> list[dict]:
    """The images an init_refs text names, in its order: [dict(image (n, n) float32, apix, source, number)]. Refuses
    unknown jobs, missing files and numbers the source does not hold."""
    out = []
    for source, want in parse(spec):
        if is_file(source) or project is None:
            if not os.path.isfile(source):
                raise ValueError(f"init_refs: no file {source!r}")
            imgs, apix = read_mrc(source)
            imgs = imgs[None] if imgs.ndim == 2 else imgs
            if imgs.ndim != 3 or imgs.shape[-1] != imgs.shape[-2]:
                raise ValueError(f"init_refs: {os.path.basename(source)} is not a stack of square images "
                                 f"({imgs.shape})")
            nums, label = list(range(1, len(imgs) + 1)), os.path.basename(source)
            kind = "image"
        else:
            try:
                imgs, apix, nums, label = _job_images(project, source)
            except KeyError:
                raise ValueError(f"init_refs: no job {source!r}") from None
            kind = "class"
        if not apix > 0:
            raise ValueError(f"init_refs: {label} has no pixel size in its header")
        where = {k: i for i, k in enumerate(nums)}
        for k in (want if want is not None else nums):
            if k not in where:
                raise ValueError(f"init_refs: {label} has no {kind} {k} (it holds {kind}s "
                                 f"{nums[0]}-{nums[-1]})" if nums else f"init_refs: {label} holds no images")
            out.append(dict(image=np.asarray(imgs[where[k]], np.float32), apix=float(apix), source=label,
                            kind=kind, number=int(k)))
    if not out:
        raise ValueError("init_refs: no images named")
    return out


def _centre(a: np.ndarray, m: int) -> np.ndarray:
    """Cut or zero-pad a square array about its centre pixel (n // 2 -> m // 2)."""
    n = a.shape[-1]
    if n == m:
        return a
    out = np.zeros(a.shape[:-2] + (m, m), a.dtype)
    if m < n:
        s = n // 2 - m // 2
        out[...] = a[..., s:s + m, s:s + m]
    else:
        s = m // 2 - n // 2
        out[..., s:s + n, s:s + n] = a
    return out


def resample(img: np.ndarray, apix_in: float, box: int, apix: float) -> np.ndarray:
    """img (n, n) at apix_in -> (box, box) at apix: Fourier rescaled (values kept), cut / padded about the centre."""
    n = img.shape[-1]
    m = max(2, int(round(n * apix_in / apix)))
    if m != n:
        F = np.fft.fftshift(np.fft.fft2(img)) / (n * n)
        img = np.real(np.fft.ifft2(np.fft.ifftshift(_centre(F, m)))) * (m * m)
    return _centre(np.asarray(img, np.float32), box)


def background(img: np.ndarray) -> float:
    """Mean of the outer ring (0.42 - 0.5 of the box) of an image: the level outside a class mask."""
    n = img.shape[-1]
    r = np.hypot(*np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing="ij"))
    ring = (r >= 0.42 * n) & (r < 0.5 * n)
    return float(img[ring].mean()) if ring.any() else float(img.mean())


def contrast(img: np.ndarray, radius_px: float) -> float:
    """Skewness of the pixel values inside the mask: positive when the density stands out bright (white protein, the
    engine's convention), negative when it stands out dark."""
    n = img.shape[-1]
    r = np.hypot(*np.meshgrid(np.arange(n) - n // 2, np.arange(n) - n // 2, indexing="ij"))
    v = img[r < radius_px].astype(np.float64)
    if v.size < 3:
        return 0.0
    v = v - v.mean()
    return float((v ** 3).mean() / max((v ** 2).mean() ** 1.5, 1e-30))


def prepare(refs: list[dict], box: int, apix: float, diameter_a: float = 0.0, log=print) -> np.ndarray:
    """The images of `load` on the particles' sampling (box, pixel size apix): (n, box, box) float32. Logs each image's
    source and resampling, and warns when one looks dark on a light background (the engine's classes are white)."""
    out = []
    for r in refs:
        im = r["image"] - background(r["image"])
        im = resample(im, r["apix"], box, apix)
        out.append(im.astype(np.float32))
        r["resampled_from"] = f"{r['image'].shape[-1]} px at {r['apix']:.3f} A/px"
        c = contrast(im, 0.5 * diameter_a / apix if diameter_a > 0 else 0.3 * box)
        r["contrast"] = round(c, 3)
        if c < 0:
            log(f"[init] {r['source']} {r['kind']} {r['number']}: its density looks dark (skewness {c:.2f} inside the "
                "mask) - the classes here are white protein; an inverted image starts a class of the opposite "
                "contrast")
    return np.stack(out)


def describe(refs: list[dict], K: int, box: int, apix: float, hold: int = 0) -> str:
    """One log line: which classes start from what."""
    parts = [f"class {i + 1} <- {r['source']} {r['kind']} {r['number']} ({r['resampled_from']})"
             for i, r in enumerate(refs)]
    rest = f"classes {len(refs) + 1}-{K} from random particles" if K > len(refs) + 1 else (
        f"class {K} from random particles" if K == len(refs) + 1 else "no class from random particles")
    return (f"[init] starting classes on {box} px at {apix:.3f} A/px"
            + ": " + "; ".join(parts) + f"; {rest}"
            + (f"; held for the first {hold} iterations" if hold > 0 else ""))


def summary(refs: list[dict], hold: int) -> dict:
    """The job summary's record of its starting classes."""
    return dict(classes=[dict(cls=i + 1, source=r["source"], kind=r["kind"], number=r["number"],
                              resampled_from=r["resampled_from"]) for i, r in enumerate(refs)],
                hold_iter=int(hold))

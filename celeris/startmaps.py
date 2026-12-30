# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Starting maps that look like one structure: HeteroRefine's references and an InitialModel's K maps compared pair by
pair (aligned, hand checked; FSC mean over 20 - 8 A in the two maps' soft mask). A warning only, never a refusal."""
from __future__ import annotations

import numpy as np

# Threshold on the aligned FSC mean 20 - 8 A (record hetero-folds, records/benchmarks/hetero-folds.md, its threshold
# table; simulated 50,000-particle mixtures, maps at 3.275 A/px, box 128; this module's measure): two InitialModel maps
# of one protein in a fold mixture 0.91 - 0.975 (f95 0.954 - 0.975 on all seeds and arms, f3 0.947 / 0.910;
# HeteroRefine then lost the other protein on f95 seed 1 and on every f3 seed); different folds 0.014 - 0.036 (true
# 50S / spike / TRPV1 pairs) and 0.010 - 0.026 (InitialModel maps matched to different proteins); a map and its decoy
# -0.014 - 0.039; two states of one fold 0.29 - 0.93 (true pairs; 0.933 h95, one receptor-binding domain open in 5 %)
# and 0.71 - 0.89 (InitialModel maps matched to different states). f80's "50S-like" second map read 0.53 - 0.64
# against the 50S map and HeteroRefine found TRPV1 from it on every seed: not flagged (0 of 7). 0.9 flags all 12 pairs
# of two 50S maps (f95, f3), 18 of 21 start-map pairs of one state (s90 / a90 / t90), the true h95 pair, and no pair
# of different folds or decoy.
SIMILAR_FSC = 0.9
BAND_A = (20.0, 8.0)


def _soft_mask(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Both maps' protein (smoothed by 1 voxel, above a quarter of the 99.5th percentile), grown by 2 voxels, soft."""
    from scipy import ndimage

    def protein(v):
        s = ndimage.gaussian_filter(v, 1.0)
        return s > 0.25 * float(np.percentile(s, 99.5))
    m = ndimage.binary_dilation(protein(a) | protein(b), iterations=2).astype(np.float32)
    return np.clip(ndimage.gaussian_filter(m, 1.5), 0, 1)


def band_fsc(a: np.ndarray, b: np.ndarray, mask: np.ndarray, apix: float, band=BAND_A) -> float | None:
    """FSC of a against b in mask, mean over the shells of band (A; finest end at Nyquist at most); None when the
    band holds no shell."""
    import torch
    A = torch.fft.rfftn(torch.as_tensor(a * mask, dtype=torch.float64))
    B = torch.fft.rfftn(torch.as_tensor(b * mask, dtype=torch.float64))
    n = a.shape[0]
    f = torch.fft.fftfreq(n, d=1.0)
    fz = torch.fft.rfftfreq(n, d=1.0)
    sh = torch.round(torch.sqrt(f[:, None, None] ** 2 + f[None, :, None] ** 2 + fz[None, None, :] ** 2) * n).long()
    nsh = n // 2 + 1
    w = torch.ones(sh.shape, dtype=torch.float64)
    w[..., 0] = 0.5                     # (the kx = 0 column: half weight)
    sh, w = sh.flatten().clamp_max(nsh + 1), w.flatten()
    num = torch.zeros(nsh + 2, dtype=torch.float64).index_add_(0, sh, w * (A.conj() * B).real.flatten())
    pa = torch.zeros(nsh + 2, dtype=torch.float64).index_add_(0, sh, w * A.abs().flatten() ** 2)
    pb = torch.zeros(nsh + 2, dtype=torch.float64).index_add_(0, sh, w * B.abs().flatten() ** 2)
    fsc = (num / (pa.sqrt() * pb.sqrt()).clamp_min(1e-30))[:nsh].numpy()
    res = np.full(nsh, np.inf)
    res[1:] = n * apix / np.arange(1, nsh)
    sel = (res <= band[0]) & (res >= max(band[1], 2.0 * apix))
    return float(fsc[sel].mean()) if sel.any() else None


def map_similarity(a, b, apix: float) -> float | None:
    """Aligned FSC mean over BAND_A of map a against map b (a turned and shifted onto b, either hand)."""
    from .voltools import align_maps
    a = np.asarray(a.cpu() if hasattr(a, "cpu") else a, np.float32)
    b = np.asarray(b.cpu() if hasattr(b, "cpu") else b, np.float32)
    al = align_maps(a, b, apix, check_hand=True, log=lambda *x: None)
    mv = al["aligned"]
    mv = np.asarray(mv.cpu() if hasattr(mv, "cpu") else mv, np.float32)
    return band_fsc(mv, b, _soft_mask(mv, b), apix)


def similar_pairs(maps: dict, apix: float, log=print, on_cpu: bool = False) -> list:
    """(i, j, fsc) for each pair of maps ({label: map}, one grid) at or above SIMILAR_FSC. The alignment's global
    search runs on a GPU; without one nothing is compared (on_cpu: compared anyway - small maps, the tests)."""
    from . import gpu
    if not on_cpu and not gpu.available():
        log("[start maps] the starting maps were not compared: the comparison runs on a GPU")
        return []
    keys, out = list(maps), []
    for x in range(len(keys)):
        for y in range(x + 1, len(keys)):
            try:
                r = map_similarity(maps[keys[x]], maps[keys[y]], apix)
            except Exception as e:      # (a check: one pair that cannot be compared leaves the others)
                log(f"[start maps] {keys[x]} and {keys[y]} were not compared: {e}")
                continue
            if r is None:
                continue
            log(f"[start maps] {keys[x]} and {keys[y]}: aligned FSC {r:.2f} over {BAND_A[0]:g} - "
                f"{max(BAND_A[1], 2 * apix):g} A")
            if r >= SIMILAR_FSC:
                out.append((keys[x], keys[y], round(r, 3)))
    return out


def similar_warning(i, j, what: str = "Maps") -> str:
    """The warning for one pair of similar starting maps."""
    return (f"{what} {i} and {j} look like the same structure; HeteroRefine can only separate structures it has a "
            f"starting map for. Run InitialModel with one more class and give the K most different maps.")

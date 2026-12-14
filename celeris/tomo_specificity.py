# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Is a template match specific to the template? TomoPick `specificity` (template mode).

A template-matching score is high wherever the tomogram holds density the rotated template correlates with: the
particle, but also any dense object of about its size, membranes or a lattice. The null cut-off (a phase-randomised
copy of the tomogram) measures how high noise alone scores; it cannot tell a ribosome from another complex of its
size. This check scores control templates at the picks:

- scrambled (SPEC_DRAWS draws): the template's spherical average kept (its radial density profile: a blob of its size)
  plus the rest of it phase-randomised, each Fourier shell's power matched to the template's (`scrambled`): the same
  size, mass profile and power spectrum, no shape;
- mirrored: the template's mirror image (tomo_pick.mirror_reference);
- decoy (optional, `specificity_decoy`): another map of about the same size, given by the user.

Selection bias. The picks are the sites where the template scored highest, so at them the template's score is
inflated by whatever noise (and clutter) happened to favour it; a control scored there is not. On picks made in pure
noise the template then beats every control at 92-96 % of the sites (synthetic, scores in the search band: gap 2-4
times the controls' spread), which would read as specific. The check therefore separates finding from testing:

1. every template (the reference too) finds its own pose at each site in the SEARCH band - the best of a coarse
   rotation grid at the site's voxel (`site_search`: one matrix product per batch of rotations), then the local
   refinement of the cascade (tomo_tm.refine_sites: rotations within a coarse step, positions within a few voxels);
2. each template is scored at that pose, without any search, in the TEST band above the search's low-pass
   (`test_scores`): frequencies the search never saw, whose noise is independent of the selection. Under the null
   (the picks are not the template's object) the reference and the scrambled controls are then exchangeable.
   The band is split into SPEC_SUBBANDS sub-bands and each is turned by the sign of the reference's lead over the
   OTHER half of the picks (`oriented`): at 32-21 A in 5-7 um defocus lamellae (EMPIAR-13735 sllt0057 / 0059) the
   plain correlation of true ribosomes with the CTF-modulated template was negative (the transfer function's sign
   is wrong there), and a sign-blind score keeps them; the plain one is reported as `signed` / `anti_correlated`.

The test band reaches from the search's low-pass to just below the Nyquist frequency of the tomogram as reconstructed
(binned to at most a quarter of the low-pass). A search at the tomogram's own voxel with the default low-pass (2.5
voxels) leaves no band above it: the check then reports "not assessed".

Statistics (`summarise`), per tomogram and over all picks: r_i the reference's test score at pick i, c_ij the
scrambled draws', s = the pooled standard deviation between draws at a site (the controls' own spread), gap = mean_i
(r_i - mean_j c_ij), effect = gap / s, z = gap / its standard error, share = picks where the reference beats every
control. Verdict: not specific when z < SPEC_Z, weak when z >= SPEC_Z but effect < SPEC_EFFECT, specific otherwise
(the same against the decoy when one is given); not specific and weak are warnings, picks are never dropped. The mirror and the decoy are reported the same way against the same spread; a mirror that scores
significantly higher than the reference is a second warning (the hand: see also `hand_check`).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import gpu

SPEC_DRAWS = 4            # scrambled controls per check (their spread between draws is the controls' own spread)
SPEC_EFFECT = 1.0         # specific: the reference's mean test-band lead over the scrambled controls is at least this
                          # many times the controls' own spread ...
SPEC_Z = 3.0              # ... and at least this many standard errors
SPEC_MIN_PICKS = 10       # fewer picks in a tomogram: not assessed there
SPEC_TEST_APIX = 0.25     # the test band's tomogram: binned to at most this x the search's low-pass (Å)
SPEC_BAND_MIN = 1.25      # a test band narrower than this ratio of frequencies: not assessed
SPEC_SHIFT = 2            # the local refinement's positions: within this many matching voxels of the pick
SPEC_SUBBANDS = 4         # the test band in this many sub-bands (equal widths in k^2), each template's score = the
                          # sum of their squared correlations: blind to the CTF model's sign there
BAND_PAD = 1.5            # band_patches: each patch cut with this many periods of the band's low edge around it


# ------------------------------------------------------------------------------------------------ controls
def radial_average(vol: np.ndarray) -> np.ndarray:
    """The map's spherical average about its centre b // 2 (linear interpolation between unit shells)."""
    v = np.asarray(vol, np.float64)
    b = v.shape[0]
    r = np.arange(b) - b // 2
    R = np.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2)
    i0 = np.floor(R).astype(int)
    f = R - i0
    n = i0.max() + 2
    s = np.bincount(i0.ravel(), ((1 - f) * v).ravel(), n) + np.bincount(i0.ravel() + 1, (f * v).ravel(), n)
    w = np.bincount(i0.ravel(), (1 - f).ravel(), n) + np.bincount(i0.ravel() + 1, f.ravel(), n)
    prof = s / np.maximum(w, 1e-12)
    return ((1 - f) * prof[i0] + f * prof[i0 + 1]).astype(np.float32)


def _shell_index(shape) -> np.ndarray:
    k = np.sqrt(sum(f ** 2 for f in np.meshgrid(np.fft.fftfreq(shape[0]) * shape[0], np.fft.fftfreq(shape[1]) * shape[1],
                                                 np.fft.rfftfreq(shape[2]) * shape[2], indexing="ij")))
    return np.round(k).astype(int)


def shell_power_match(vol: np.ndarray, like: np.ndarray) -> np.ndarray:
    """vol with each Fourier shell's power scaled to `like`'s (the same radial power spectrum)."""
    F = np.fft.rfftn(np.asarray(vol, np.float64))
    G = np.fft.rfftn(np.asarray(like, np.float64))
    s = _shell_index(vol.shape)
    pf = np.bincount(s.ravel(), (np.abs(F) ** 2).ravel())
    pg = np.bincount(s.ravel(), (np.abs(G) ** 2).ravel())
    g = np.sqrt(pg / np.maximum(pf, 1e-30))
    g[pf <= 1e-30] = 0.0
    return np.fft.irfftn(F * g[s], s=vol.shape, axes=(0, 1, 2)).astype(np.float32)


def cn_order(symmetry: str) -> int:
    sym = str(symmetry or "C1").upper().strip()
    return int(sym[1:]) if sym.startswith("C") and sym[1:].isdigit() else 1


def symmetrise_cn(vol: np.ndarray, n: int) -> np.ndarray:
    """The map averaged over n turns about z (through b // 2): Cn-symmetric, as a Cn reference is searched."""
    if n <= 1:
        return np.asarray(vol, np.float32)
    from .tomo_pick import matrices, rotate
    M = matrices(np.c_[360.0 * np.arange(n) / n, np.zeros(n), np.zeros(n)])
    return rotate(torch.as_tensor(np.asarray(vol, np.float32)), torch.as_tensor(M, dtype=torch.float32)).mean(0).numpy()


def scrambled(ref: np.ndarray, seed: int, symmetry: str = "C1", keep_radial: bool = True) -> np.ndarray:
    """A control template: the reference's phases randomised, its power spectrum kept. keep_radial (the default):
    only what is not its spherical average is randomised - the radial density profile (a blob of the reference's
    size and mass) stays, so the control differs from the reference by its shape alone. Cn: the control averaged over
    the n turns (it is searched over the same reduced rotations as the reference). Each Fourier shell's power is then
    matched to the reference's."""
    from .tomo_pick import phase_random
    ref = np.asarray(ref, np.float32)
    if keep_radial:
        avg = radial_average(ref)
        out = avg + phase_random(ref - avg, seed)
    else:
        out = phase_random(ref, seed)
    out = symmetrise_cn(out, cn_order(symmetry))
    return shell_power_match(out, ref)


def fit_box(vol: np.ndarray, b: int) -> np.ndarray:
    """A cubic map cut or zero-padded to b^3, its centre voxel (n // 2) kept at b // 2."""
    v = np.asarray(vol, np.float32)
    n = v.shape[0]
    out = np.zeros((b, b, b), np.float32)
    lo_s, lo_d = max(0, n // 2 - b // 2), max(0, b // 2 - n // 2)
    k = min(n - lo_s, b - lo_d)
    out[lo_d:lo_d + k, lo_d:lo_d + k, lo_d:lo_d + k] = v[lo_s:lo_s + k, lo_s:lo_s + k, lo_s:lo_s + k]
    return out


def controls(ref: np.ndarray, symmetry: str, seed: int, decoy: np.ndarray | None = None,
             draws: int = SPEC_DRAWS) -> list:
    """[(name, map, symmetry)]: the reference first, then the scrambled draws, the mirror and the decoy (searched
    over all rotations: its symmetry is not known)."""
    from .tomo_pick import mirror_reference
    out = [("reference", np.asarray(ref, np.float32), symmetry)]
    out += [(f"scrambled{j + 1}", scrambled(ref, seed + 7919 * (j + 1), symmetry), symmetry) for j in range(draws)]
    out.append(("mirror", mirror_reference(np.asarray(ref, np.float32), 0), symmetry))
    if decoy is not None:
        out.append(("decoy", np.asarray(decoy, np.float32), "C1"))
    return out


# ------------------------------------------------------------------------------------------------ scoring
def site_search(v: torch.Tensor, inv: torch.Tensor, base: torch.Tensor, mask: torch.Tensor, centres: np.ndarray,
                coarse: np.ndarray, local: torch.Tensor, shift: int, transfer=None, batch: int = 0) -> dict:
    """One template's pose at each site in the search band: the best of `coarse` (R, 3, 3) at the site's voxel
    (centres (n, 3) integer z, y, x; the FLCF = the template's dot product with the patch there x inv), then
    tomo_tm.refine_sites around it (`local` rotations, positions within +-shift voxels). v: the band-passed
    tomogram, inv: its per-voxel score scale (tomo_tm.scale_map), base: the band-passed template. Returns
    refine_sites' dict (score, pos (n, 3) sub-voxel z, y, x, M) plus coarse (n,) the coarse stage's best."""
    from .tomo_tm import _cropped, _patches, make_templates, refine_sites
    dev = v.device
    cen = np.asarray(centres, np.int64).reshape(-1, 3)
    n = len(cen)
    if n == 0:
        return dict(score=np.zeros(0, np.float32), pos=np.zeros((0, 3)), M=np.zeros((0, 3, 3)), k=np.zeros(0, int),
                    coarse=np.zeros(0, np.float32))
    c = _cropped(mask)
    P = _patches(v, cen, c, c // 2).reshape(n, -1)                  # v at centre - h + x, x = 0 .. c - 1
    w = inv[cen[:, 0], cen[:, 1], cen[:, 2]]
    M = torch.as_tensor(np.asarray(coarse), dtype=torch.float32)
    B = batch or (64 if gpu.is_gpu(dev) else 16)
    best = torch.full((n,), -3.0e38, device=dev)
    arg = torch.zeros(n, dtype=torch.long, device=dev)
    for i0 in range(0, len(M), B):
        T = make_templates(base, mask, M[i0:i0 + B].to(dev), transfer).reshape(-1, c ** 3)
        S = (T @ P.T) * w[None]
        bm, bi = S.max(0)
        up = bm > best
        best = torch.where(up, bm, best)
        arg = torch.where(up, bi + i0, arg)
        del T, S
    del P
    M0 = np.asarray(coarse)[arg.cpu().numpy()]
    out = refine_sites(v, inv, base, mask, cen, M0, local, shift, transfer)
    out["coarse"] = best.cpu().numpy()
    return out


def band_weight(shape, apix, k_lo: float, k_hi: float, dev) -> torch.Tensor:
    """The test band on an rfftn grid: 0 below k_lo (1/Å), a cosine rise to 1 at 1.15 k_lo, a cosine fall from 0.8 k_hi
    to 0 at k_hi (tomo_pick.bandpass's low-pass). Nothing below k_lo: the search's band ends there."""
    from .tomo_pick import freq3
    kz, ky, kx = freq3(shape, apix, dev)
    k = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    up = 0.5 * (1 - torch.cos(math.pi * ((k - k_lo) / (0.15 * k_lo)).clamp(0, 1)))
    down = 0.5 * (1 + torch.cos(math.pi * ((k - 0.8 * k_hi) / (0.2 * k_hi)).clamp(0, 1)))
    return up * down


def test_band(v: torch.Tensor, apix, k_lo: float, k_hi: float) -> torch.Tensor:
    sh = tuple(v.shape)
    return torch.fft.irfftn(torch.fft.rfftn(v.float()) * band_weight(sh, apix, k_lo, k_hi, v.device), s=sh)


def sub_weights(shape, apix, k_lo: float, k_hi: float, nb: int, dev) -> torch.Tensor:
    """(nb, *rfftn grid) weights of nb sub-bands of the test band, equal widths in k^2 (the CTF's phase grows with
    k^2): overlapping cos^2 windows summing to band_weight."""
    from .tomo_pick import freq3
    kz, ky, kx = freq3(shape, apix, dev)
    k2 = kz ** 2 + ky ** 2 + kx ** 2
    u = ((k2 - k_lo ** 2) / (k_hi ** 2 - k_lo ** 2)).clamp(0, 1) * nb
    outer = band_weight(shape, apix, k_lo, k_hi, dev)
    out = []
    for i in range(nb):
        t = u - 0.5 - i
        if i == 0:
            t = t.clamp_min(0)
        if i == nb - 1:
            t = t.clamp_max(0)
        out.append(torch.where(t.abs() < 1, torch.cos(0.5 * math.pi * t) ** 2, torch.zeros_like(t)) * outer)
    return torch.stack(out)


def band_patches(v: torch.Tensor, centres: np.ndarray, c: int, apix: float, k_lo: float, k_hi: float, dev,
                 nb: int = 1, frac: np.ndarray | None = None) -> torch.Tensor:
    """Cubes (n, nb, c, c, c) of the raw tomogram v (any device) at centres (n, 3) (start centre - c // 2), each cut
    with a margin of BAND_PAD / k_lo, moved by frac (n, 3) voxels (a phase ramp: the pick's sub-voxel position on
    the centre voxel), band-passed into nb sub-bands (sub_weights) on dev and cropped: the test band at the picks
    without transforming the whole tomogram (the same values as test_band away from the tomogram's edges)."""
    from .tomo_tm import _patches
    p = int(math.ceil(BAND_PAD / (k_lo * apix)))
    q = c + 2 * p
    q += q % 2
    P = _patches(v, centres, q, c // 2 + p).to(dev, torch.float32)
    F = torch.fft.rfftn(P, dim=(1, 2, 3))
    del P
    if frac is not None:
        fz = torch.fft.fftfreq(q, device=dev)
        fx = torch.fft.rfftfreq(q, device=dev)
        d = torch.as_tensor(np.asarray(frac, np.float32), device=dev)
        ph = d[:, 0, None, None, None] * fz[None, :, None, None] + d[:, 1, None, None, None] * fz[None, None, :, None] \
            + d[:, 2, None, None, None] * fx[None, None, None, :]
        F = F * torch.polar(torch.ones_like(ph), 2 * math.pi * ph)
    W = sub_weights((q, q, q), apix, k_lo, k_hi, nb, dev)
    out = torch.fft.irfftn(F[:, None] * W[None], s=(q, q, q), dim=(-3, -2, -1))
    return out[..., p:p + c, p:p + c, p:p + c]


def test_scores(v: torch.Tensor, base: torch.Tensor, mask: torch.Tensor, centres: np.ndarray, M: np.ndarray,
                transfer=None, batch: int = 0, min_cover: float = 0.6, band=None, dev=None, frac=None) -> np.ndarray:
    """The FLCF of the template (b^3, test band) turned by M_i (n, 3, 3), each at its own site (integer voxels z, y, x
    of v), no search: the template zero-mean / unit variance under the mask (after the transfer function), the patch's
    mean and spread under the mask at that voxel (tomo_tm.prepare's local statistics; zeros beyond the tomogram's
    edges). v: the test-band tomogram, or with band = (apix, k_lo, k_hi, nb) the raw one, cut patch by patch on dev
    into nb sub-bands (band_patches, moved by frac), the template's sub-bands made the same way from its test band.
    Returns (n, nb) (nb 1 without band); NaN where less than min_cover of the mask lies inside the tomogram (the
    search's rule)."""
    from .tomo_pick import normalise_in_mask
    from .tomo_tm import _cropped, _patches, make_templates, support
    dev = dev or mask.device
    cen = np.asarray(centres, np.int64).reshape(-1, 3)
    n = len(cen)
    nb = 1 if band is None else int(band[3])
    out = np.full((n, nb), np.nan, np.float32)
    if n == 0:
        return out
    sl = support(mask)
    mk = mask[sl, sl, sl]
    m = mk.reshape(-1)
    c = _cropped(mask)
    n_w, n_2 = float(m.sum()), float((m * m).sum())
    B = batch or (32 if gpu.is_gpu(dev) else 8)
    Mt = torch.as_tensor(np.asarray(M), dtype=torch.float32)
    Wt = None
    if band is not None:                                   # the templates' sub-bands, on the same padded box
        p = int(math.ceil(BAND_PAD / (band[1] * band[0])))
        q = c + 2 * p
        q += q % 2
        Wt = sub_weights((q, q, q), band[0], band[1], band[2], nb, dev)
    for i0 in range(0, n, B):
        T = make_templates(base, mask, Mt[i0:i0 + B].to(dev), transfer)              # (B, c, c, c)
        if band is None:
            P = _patches(v, cen[i0:i0 + B], c, c // 2)[:, None]
            T = T[:, None]
        else:
            P = band_patches(v, cen[i0:i0 + B], c, band[0], band[1], band[2], dev, nb,
                             None if frac is None else np.asarray(frac)[i0:i0 + B])
            Tp = torch.zeros((len(T), q, q, q), device=dev)
            Tp[:, p:p + c, p:p + c, p:p + c] = T
            T = torch.fft.irfftn(torch.fft.rfftn(Tp, dim=(1, 2, 3))[:, None] * Wt[None], s=(q, q, q),
                                 dim=(-3, -2, -1))[..., p:p + c, p:p + c, p:p + c]
            T = normalise_in_mask(T.reshape(-1, c, c, c), mk).reshape(len(Tp), nb, c, c, c)
            del Tp
        P = P.reshape(len(P), nb, -1)
        T = T.reshape(len(T), nb, -1)
        mean = (P * m).sum(-1) / n_w
        sd = ((P * P * m).sum(-1) / n_w - mean * mean).clamp_min(1e-20).sqrt()
        out[i0:i0 + B] = ((T * P).sum(-1) / (n_2 * sd)).cpu().numpy()
        del P, T
    # the mask's share inside the tomogram (zeros beyond its edges, as the search): under min_cover, no score
    r = np.arange(c) - c // 2
    ok = [((cen[:, d, None] + r >= 0) & (cen[:, d, None] + r < v.shape[d])).astype(np.float64) for d in range(3)]
    cov = np.einsum("nz,ny,nx,zyx->n", ok[0], ok[1], ok[2], m.reshape(c, c, c).cpu().double().numpy()) / n_w
    out[cov < min_cover] = np.nan
    return out


# ------------------------------------------------------------------------------------------------ statistics
def oriented(bands: dict) -> dict:
    """{name: (n, nb) sub-band scores} -> {name: (n,) the sum over sub-bands, each turned by the sign of the
    reference's lead over the scrambled controls there}. The signs of a pick come from the OTHER half of the picks
    (even / odd order): under the null the reference's lead stays zero-mean (signs chosen on the same picks would
    make it positive), while a CTF model whose sign is wrong in a sub-band no longer cancels the template's match."""
    names = list(bands)
    if "reference" not in bands:
        return {k: np.nansum(v, 1) for k, v in bands.items()}
    R = np.asarray(bands["reference"], np.float64)
    scr = [np.asarray(bands[k], np.float64) for k in names if k.startswith("scrambled")]
    n, nb = R.shape
    lead = R - (np.mean(scr, 0) if scr else 0.0)
    fold = np.arange(n) % 2
    sig = np.ones((n, nb))
    for f in (0, 1):
        other = (fold != f) & np.isfinite(lead).all(1)
        if other.any():
            sg = np.sign(lead[other].mean(0))
            sig[fold == f] = np.where(sg == 0, 1.0, sg)
    return {k: (np.asarray(v, np.float64) * sig).sum(1).astype(np.float32) for k, v in bands.items()}


def summarise(scores: dict) -> dict:
    """scores: {name: (n,) test-band scores at the same picks} (reference, scrambled1.., mirror, decoy). The verdict
    and its numbers (module docstring); picks with a non-finite score in any template are left out."""
    names = list(scores)
    S = np.stack([np.asarray(scores[k], np.float64) for k in names], 1) if names else np.zeros((0, 0))
    ok = np.isfinite(S).all(1) if S.size else np.zeros(0, bool)
    S = S[ok]
    n = int(len(S))
    out = dict(picks=n)
    scr = [i for i, k in enumerate(names) if k.startswith("scrambled")]
    if n < SPEC_MIN_PICKS or len(scr) < 2:
        out["verdict"] = "not assessed"
        out["reason"] = f"{n} picks (fewer than {SPEC_MIN_PICKS})" if n < SPEC_MIN_PICKS else "fewer than 2 controls"
        return out
    r = S[:, names.index("reference")]
    C = S[:, scr]
    cbar = C.mean(1)
    s = float(np.sqrt(C.var(1, ddof=1).mean()))
    d = r - cbar
    gap = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n))
    others = [i for i, k in enumerate(names) if k != "reference"]
    out.update(reference=round(float(r.mean()), 5), scrambled=round(float(cbar.mean()), 5), spread=round(s, 5),
               gap=round(gap, 5), effect=round(gap / max(s, 1e-12), 2), z=round(gap / max(se, 1e-12), 1),
               share=round(float((r[:, None] > S[:, others]).all(1).mean()), 3),
               share_scrambled=round(float((r[:, None] > C).all(1).mean()), 3), chance=round(1.0 / len(names), 3),
               chance_scrambled=round(1.0 / (len(scr) + 1), 3))
    for k in ("mirror", "decoy"):
        if k in names:
            x = S[:, names.index(k)]
            dk = r - x
            sek = float(dk.std(ddof=1) / math.sqrt(n))
            out[k] = dict(score=round(float(x.mean()), 5), gap=round(float(dk.mean()), 5),
                          effect=round(float(dk.mean()) / max(s, 1e-12), 2), z=round(float(dk.mean()) / max(sek, 1e-12), 1),
                          share=round(float((dk > 0).mean()), 3))
    leads = [(out["effect"], out["z"])] + ([(out["decoy"]["effect"], out["decoy"]["z"])] if "decoy" in out else [])
    if any(z < SPEC_Z for _, z in leads):
        out["verdict"] = "not specific"
    elif any(e < SPEC_EFFECT for e, _ in leads):
        out["verdict"] = "weak"
    else:
        out["verdict"] = "specific"
    if "mirror" in out and out["mirror"]["z"] <= -SPEC_Z:
        out["mirror_better"] = True
    return out


# ------------------------------------------------------------------------------------------------ the check
def test_apix(apix_tomogram: float, lowpass_a: float) -> float:
    """The test band's voxel: the tomogram's own, binned to at most SPEC_TEST_APIX x the search's low-pass."""
    return max(float(apix_tomogram), SPEC_TEST_APIX * float(lowpass_a))


def band_of(lowpass_a: float, apix_t: float) -> tuple | None:
    """(k_lo, k_hi) 1/Å of the test band, or None when it is narrower than SPEC_BAND_MIN."""
    k_lo, k_hi = 1.0 / float(lowpass_a), 1.0 / (2.2 * float(apix_t))
    return (k_lo, k_hi) if k_hi >= SPEC_BAND_MIN * k_lo else None


def check(tomo_s, tomo_t, maps: list, apix_maps: float, diameter_a: float, band, idx: np.ndarray, step_deg: float,
          sieve_step: float = 0.0, transfer_of=None, log=None) -> dict:
    """The specificity of picks idx (n, 3) (voxels z, y, x of tomo_s, the tomogram the search ran on, at its voxel):
    maps = controls(...) at apix_maps (unfiltered), band = the search's (high-pass, low-pass) Å, tomo_t = the
    tomogram at test_apix (raw), transfer_of(box, apix, device) -> the template's transfer weight there (or None).
    The test band is cut pick by pick from tomo_t (band_patches) on the search's device. Returns
    dict(scores {name: (n,) test-band scores}, search {name: (n,) search-band scores}, summary, seconds)."""
    import time
    from .tomo_pick import _bandpassed, resample_map, rotation_grid, soft_ball
    from .tomo_tm import local_grid, scale_map, sieve_defaults, spread_floor
    t0 = time.perf_counter()
    dev = tomo_s.data.device
    a_s = float(np.mean(tomo_s.apix))
    a_t = float(np.mean(tomo_t.apix))
    kb = band_of(band[1], a_t)
    idx = np.asarray(idx).reshape(-1, 3)
    n = len(idx)
    out = dict(scores={}, search={}, bands={}, signed={}, seconds=0.0)
    if kb is None:
        out["summary"] = dict(picks=n, verdict="not assessed",
                              reason=f"no test band: the tomogram's voxel ({a_t:.2f} Å) holds nothing above the search's "
                                     f"low-pass ({band[1]:.1f} Å); lower lowpass_a or pick on a finer tomogram")
        return out
    if n == 0:
        out["summary"] = dict(picks=0, verdict="not assessed", reason="no picks")
        return out
    # the search band: each template's pose at each pick
    vb = _bandpassed(tomo_s.data, tomo_s.apix, band)
    rad_s = 0.5 * diameter_a / a_s
    sieve_step, _ = sieve_defaults(step_deg, sieve_step, a_s, a_s, diameter_a, band[1])
    local = local_grid(step_deg, sieve_step)
    cen = np.clip(np.round(idx).astype(np.int64), 0, np.asarray(tomo_s.shape) - 1)
    ms = None
    poses = {}
    for name, vol, sym in maps:
        v_s = resample_map(vol, apix_maps, a_s)
        if ms is None or ms.shape[-1] != v_s.shape[0]:
            ms = soft_ball(v_s.shape[0], min(rad_s, v_s.shape[0] / 2 - 2), 2.0, dev)
            floor = spread_floor(vb, ms)
            inv = scale_map(vb, ms, floor)
            W_s = transfer_of(v_s.shape[0], a_s, dev) if transfer_of is not None else None
        base = _bandpassed(torch.as_tensor(v_s, device=dev), a_s, band)
        r = site_search(vb, inv, base, ms, cen, rotation_grid(sieve_step, sym), local, SPEC_SHIFT, W_s)
        poses[name] = (r["pos"], r["M"])
        out["search"][name] = r["score"]
    del vb, inv
    t1 = time.perf_counter()
    # the test band: each at its own pose, no search
    vt = tomo_t.data                                                # (raw, on the host: cut patch by patch)
    rad_t = 0.5 * diameter_a / a_t
    mt = None
    for name, vol, sym in maps:
        v_t = resample_map(vol, apix_maps, a_t)
        if mt is None or mt.shape[-1] != v_t.shape[0]:
            mt = soft_ball(v_t.shape[0], min(rad_t, v_t.shape[0] / 2 - 2), 2.0, dev)
            W_t = transfer_of(v_t.shape[0], a_t, dev) if transfer_of is not None else None
        tb = test_band(torch.as_tensor(v_t, device=dev), a_t, *kb)
        pos, M = poses[name]
        xv = tomo_t.to_voxel(tomo_s.to_angstrom(pos))
        ct = np.round(xv).astype(np.int64)
        sb = test_scores(vt, tb, mt, ct, M, W_t, band=(a_t, kb[0], kb[1], SPEC_SUBBANDS), dev=dev, frac=xv - ct)
        out["bands"][name] = sb
        out["signed"][name] = sb.sum(1)
    out["scores"] = oriented(out["bands"])
    out["summary"] = summarise(out["scores"])
    sg = summarise(out["signed"])
    if "effect" in sg:                                   # the plain (signed) test-band correlation, for the record
        out["summary"]["signed"] = dict(gap=sg["gap"], effect=sg["effect"], z=sg["z"])
        if sg["z"] <= -SPEC_Z:
            out["summary"]["anti_correlated"] = True
    out["summary"].update(test_band_a=[round(1 / kb[0], 1), round(1 / kb[1], 1)], test_apix=round(a_t, 3))
    out["seconds"] = round(time.perf_counter() - t0, 1)
    out["summary"]["seconds"] = out["seconds"]
    out["summary"]["seconds_search_band"] = round(t1 - t0, 1)
    if log:
        sm = out["summary"]
        log(f"[tomo pick] specificity: {sm['verdict']} ({n} picks, test band {sm['test_band_a'][0]:g}-"
            f"{sm['test_band_a'][1]:g} Å; " + (f"gap {sm['gap']:.4f} = {sm['effect']:.2f} x the controls' spread, "
                                              f"z {sm['z']:.1f}, reference best at {sm['share']:.0%}"
                                              if "gap" in sm else sm.get("reason", "")) + f"; {out['seconds']:.0f} s)")
    return out


def warning_text(sm: dict) -> str:
    """The job's warning for a 'not specific' or 'weak' verdict (summarise's numbers)."""
    lead = (f"at {sm['picks']} picks the template leads scrambled copies of itself (same size, radial profile and "
            f"power spectrum) in the band above the search's low-pass by {sm.get('effect', 0):.2f} x their own spread "
            f"(z {sm.get('z', 0):.1f}) and scores best at {sm.get('share', 0):.0%} of the picks (chance "
            f"{sm.get('chance', 0):.0%})")
    d = sm.get("decoy")
    if d:
        lead += f"; it leads the decoy by {d['effect']:.2f} x (z {d['z']:.1f})"
    if sm.get("verdict") == "weak":
        return (f"The picks are only weakly specific to the template: {lead}. Specific needs >= {SPEC_EFFECT:g} x and "
                f"z >= {SPEC_Z:g}: part of the picks may be other objects of the template's size (or its signal above "
                "the low-pass is weak). Nothing was dropped.")
    return (f"The picks are not specific to the template: {lead} - no more than chance (z < {SPEC_Z:g}). The density "
            "at the picks is about the template's size but not its shape. Nothing was dropped.")

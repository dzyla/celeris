# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Scorers of the tomography panel (used by scripts/tomo_panel_run.py).

Frames. Every scorer works in Å about the centre of OUR tomogram (x, y, z; z = 0 at the tomogram's centre plus its
z_offset_a, as TomoPick's picks x_a / y_a / z_a), so the answer has to be brought into that frame:
- register_volumes: our tomogram and a deposited tomogram of the same series (any voxel size and box). Both are binned
  to a common voxel (`voxel_a`), band-passed, zero-padded to a common box; the 16 axis-aligned orientations of the
  deposited one (x / y / z flips x an x-y swap) and both contrasts are scored by FFT cross-correlation, then local
  shifts of 4 x 4 blocks give an affine correction in (y, x). Returns the map deposited voxel (x, y, z) -> our Å and
  the best scores of the proper and of the improper orientations (a mirrored tomogram is a hand difference).
- register_points: no deposited tomogram (or a different reconstruction frame): the deposited points and our picks
  as point sets (Å, centred). For each of the 16 orientations the translation is the peak of the histogram of all
  pair differences within `max_shift_a`, refined by least squares on the pairs within `radius_a` (a rigid move + a
  small linear part, at most `iters` rounds). The score is the share of deposited points matched; the next best
  orientation and the matches after mirroring our picks in x are the chance level. This registration uses the
  picks themselves, so its precision / recall are upper bounds on what a frame-free comparison would give (stated
  in every record: `registration: points`).
- pick_scores: one-to-one greedy matching within a radius (and 0.7 / 1.4 x it), recall / precision / F1 at the job's
  own cut-off, the best F1 over a ranking by score, and the chance matches of the x-mirrored answer.
- map_scores: a map against a deposited (EMDB) map: the EMDB map resampled onto our grid, ours aligned onto it in each
  hand (voltools.align_maps, check_hand off, once as it is and once hand-flipped), FSC in a soft sphere of the
  particle's diameter x 1.2: the 0.5 and 0.143 crossings per hand and which hand is better.
"""
from __future__ import annotations

import itertools

import numpy as np

# ------------------------------------------------------------------------------------------------ orientations
ORIENTATIONS = tuple((swap, f) for swap in (False, True) for f in itertools.product((1, -1), repeat=3))


def proper(swap: bool, f) -> bool:
    """A swap of x and y and an odd number of flips are each a mirror: the orientation keeps the hand when the
    parity of (swap, flips) is even."""
    return (int(np.prod(f)) * (-1 if swap else 1)) > 0


def orient(v: np.ndarray, swap: bool, f) -> np.ndarray:
    """Volume (z, y, x) re-oriented: optional x-y swap, then flips along (z, y, x)."""
    if swap:
        v = v.transpose(0, 2, 1)
    return v[::f[0], ::f[1], ::f[2]]


def orient_points(p: np.ndarray, shape, swap: bool, f) -> np.ndarray:
    """Voxel points (x, y, z) of a volume of shape (z, y, x) -> voxels of orient(volume, swap, f)."""
    x, y, z = (np.asarray(p, float)[:, k].copy() for k in range(3))
    nz, ny, nx = shape
    if swap:
        x, y = y, x
        ny, nx = nx, ny
    if f[0] < 0:
        z = nz - 1 - z
    if f[1] < 0:
        y = ny - 1 - y
    if f[2] < 0:
        x = nx - 1 - x
    return np.stack([x, y, z], 1)


def orient_vector(p: np.ndarray, swap: bool, f) -> np.ndarray:
    """Centred coordinates (x, y, z) under the same orientation (about the centre: flips are sign changes)."""
    p = np.asarray(p, float).copy()
    if swap:
        p[:, [0, 1]] = p[:, [1, 0]]
    p[:, 2] *= f[0]
    p[:, 1] *= f[1]
    p[:, 0] *= f[2]
    return p


# ------------------------------------------------------------------------------------------------ volumes
def binned(v: np.ndarray, b: int) -> np.ndarray:
    if b <= 1:
        return np.asarray(v, np.float32)
    nz, ny, nx = (s // b * b for s in v.shape)
    return v[:nz, :ny, :nx].reshape(nz // b, b, ny // b, b, nx // b, b).mean((1, 3, 5), dtype=np.float32)


def bandpass(v: np.ndarray, voxel_a: float, lo_a: float = 600.0, hi_a: float = 90.0) -> np.ndarray:
    from scipy import ndimage as ndi
    v = np.asarray(v, np.float32) - float(np.mean(v))
    a = ndi.gaussian_filter(v, hi_a / voxel_a / 2.355) - ndi.gaussian_filter(v, lo_a / voxel_a / 2.355)
    return (a - a.mean()) / (a.std() + 1e-9)


def to_voxel(v: np.ndarray, apix: float, voxel_a: float) -> np.ndarray:
    """v at exactly voxel_a: binned by the integer part of the factor, then resampled (linear, pixel edges aligned).
    Voxel i of v (centre) lies at j = (i + 0.5) apix / voxel_a - 0.5 of the result (vox_to / vox_from)."""
    b = max(1, int(np.floor(voxel_a / apix + 1e-6)))
    w = binned(np.asarray(v, np.float32), b)
    if abs(apix * b - voxel_a) > 1e-4 * voxel_a:
        from scipy import ndimage as ndi
        w = ndi.zoom(w, apix * b / voxel_a, order=1, grid_mode=True, mode="grid-constant")
    return w.astype(np.float32)


def vox_to(i, apix: float, voxel_a: float):
    """Index of a voxel centre i of a volume at apix in the same volume at voxel_a (to_voxel's relation)."""
    return (np.asarray(i, float) + 0.5) * apix / voxel_a - 0.5


def vox_from(j, apix: float, voxel_a: float):
    return (np.asarray(j, float) + 0.5) * voxel_a / apix - 0.5


def pad_to(v: np.ndarray, shape) -> np.ndarray:
    """Zero-padded (or centre-cropped) to shape, centres kept at n // 2."""
    out = np.zeros(shape, np.float32)
    src, dst = [], []
    for n, m in zip(v.shape, shape):
        if n <= m:
            o = m // 2 - n // 2
            src.append(slice(0, n))
            dst.append(slice(o, o + n))
        else:
            o = n // 2 - m // 2
            src.append(slice(o, o + m))
            dst.append(slice(0, m))
    out[tuple(dst)] = v[tuple(src)]
    return out


def xcorr(a: np.ndarray, b: np.ndarray, max_shift=None):
    """Shift s (z, y, x voxels) with b(r) ~ a(r - s) and the normalised correlation at the peak (both normalised,
    same shape). max_shift: only shifts within it per axis."""
    c = np.fft.irfftn(np.fft.rfftn(b.astype(np.float64)) * np.conj(np.fft.rfftn(a.astype(np.float64))), a.shape,
                       axes=(0, 1, 2))
    c /= a.size
    if max_shift is not None:
        for ax, (n, m) in enumerate(zip(c.shape, max_shift)):
            k = np.abs(np.fft.fftfreq(n) * n) > m
            idx = [slice(None)] * 3
            idx[ax] = k
            c[tuple(idx)] = -np.inf
    i = np.unravel_index(int(np.argmax(c)), c.shape)
    s = np.array([j if j <= n // 2 else j - n for j, n in zip(i, c.shape)], float)
    return s, float(c[i])


def register_volumes(ours: np.ndarray, ours_apix: float, dep: np.ndarray, dep_apix: float, voxel_a: float = 40.0,
                     blocks: int = 4) -> dict:
    """Deposited tomogram -> our tomogram (module docstring). Returns dict(cc, proper_cc, improper_cc, mirror,
    swap, flips_zyx, contrast, shift_vox, affine_resid_vox, voxel_a, ranking) and `to_ours(points_xyz_vox)` (deposited
    voxels x, y, z -> our tomogram's Å about its centre, x, y, z) under key `map`."""
    dep = np.where(np.isfinite(dep), dep, 0).astype(np.float32)
    lo, hi = np.percentile(dep[::4, ::4, ::4], [0.01, 99.99])
    dep = np.clip(dep, lo, hi)
    va = vd = float(voxel_a)
    A0 = to_voxel(ours, ours_apix, va)
    D0 = to_voxel(dep, dep_apix, vd)
    yx = max(A0.shape[1], A0.shape[2], D0.shape[1], D0.shape[2])     # a swapped orientation exchanges y and x:
    shape = (max(A0.shape[0], D0.shape[0]), yx, yx)                  # the common box holds either
    A = bandpass(pad_to(A0, shape), va) * (pad_to(np.ones_like(A0), shape) > 0)
    rows = []
    best = None
    for swap, f in ORIENTATIONS:
        Dor = np.ascontiguousarray(orient(D0, swap, f))
        D = bandpass(pad_to(Dor, shape), vd) * (pad_to(np.ones_like(Dor), shape) > 0)
        for sign in (1, -1):
            s, c = xcorr(sign * D, A)
            rows.append((c, swap, f, sign, s))
            if best is None or c > best[0]:
                best = (c, swap, f, sign, s, D, Dor.shape)
    rows.sort(key=lambda r: -r[0])
    pc = max(r[0] for r in rows if proper(r[1], r[2]))
    ic = max(r[0] for r in rows if not proper(r[1], r[2]))
    c, swap, f, sign, s, D, dshape = best
    from scipy import ndimage as ndi
    D = sign * D
    nz, ny, nx = shape
    Dsh = ndi.shift(D, s, order=1, mode="constant")                 # Dsh(r) = D(r - s)
    src, dst = [], []
    for iy in range(blocks):
        for ix in range(blocks):
            sl = (slice(None), slice(iy * ny // blocks, (iy + 1) * ny // blocks),
                  slice(ix * nx // blocks, (ix + 1) * nx // blocks))
            if np.abs(A[sl]).mean() < 1e-3 or np.abs(Dsh[sl]).mean() < 1e-3:
                continue
            w = (np.hanning(sl[1].stop - sl[1].start)[None, :, None] * np.hanning(sl[2].stop - sl[2].start)[None, None, :])
            a_, d_ = A[sl] * w, Dsh[sl] * w
            a_ = (a_ - a_.mean()) / (a_.std() + 1e-9)
            d_ = (d_ - d_.mean()) / (d_.std() + 1e-9)
            ds, _ = xcorr(d_, a_, max_shift=(4, 6, 6))             # A(r) ~ D(r - s - ds) in this block
            cen = np.array([nz / 2, (sl[1].start + sl[1].stop) / 2, (sl[2].start + sl[2].stop) / 2])
            src.append(cen - s - ds)                                 # the D position seen at cen of A
            dst.append(cen)
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    coef, resid = None, None
    if len(src) >= 6:
        G = np.c_[src[:, 1:], np.ones(len(src))]                     # block centres share z: affine in (y, x)
        coef, *_ = np.linalg.lstsq(G, dst - src, rcond=None)
        resid = float(np.sqrt(((G @ coef - (dst - src)) ** 2).sum(1).mean()))
    d0shape, a0shape, n_ours = D0.shape, A0.shape, np.array(ours.shape)

    def to_ours(p_xyz_vox: np.ndarray) -> np.ndarray:
        p = vox_to(np.asarray(p_xyz_vox, float).reshape(-1, 3), dep_apix, vd)      # deposited voxels at vd (x y z)
        g = orient_points(p, d0shape, swap, f)
        zyx = g[:, ::-1] - np.array(dshape) // 2 + np.array(shape) // 2           # into the common box (z, y, x)
        zyx = zyx + s if coef is None else zyx + np.c_[zyx[:, 1:], np.ones(len(zyx))] @ coef
        zyx = zyx - np.array(shape) // 2 + np.array(a0shape) // 2                 # our volume at va
        c_ = (vox_from(zyx, ours_apix, va) - n_ours // 2) * ours_apix            # our voxels -> Å about the centre
        return np.stack([c_[:, 2], c_[:, 1], c_[:, 0]], 1)
    return dict(cc=round(c, 4), proper_cc=round(pc, 4), improper_cc=round(ic, 4), mirror=not proper(swap, f),
                swap=bool(swap), flips_zyx=[int(x) for x in f], contrast=int(sign), shift_vox=[float(x) for x in s],
                affine_resid_vox=None if resid is None else round(resid, 2), voxel_a=round(va, 3),
                blocks_used=int(len(src)),
                ranking=[(round(r[0], 4), bool(r[1]), [int(x) for x in r[2]], int(r[3])) for r in rows[:6]],
                map=to_ours)


# ------------------------------------------------------------------------------------------------ points
def match(picks: np.ndarray, truth: np.ndarray, r: float) -> tuple[int, np.ndarray]:
    """One-to-one greedy matching by distance within r: (number of pairs, which picks matched)."""
    from scipy.spatial import cKDTree
    picks = np.asarray(picks, float).reshape(-1, 3)
    truth = np.asarray(truth, float).reshape(-1, 3)
    hit = np.zeros(len(picks), bool)
    if not len(picks) or not len(truth):
        return 0, hit
    d, j = cKDTree(truth).query(picks, k=min(8, len(truth)), distance_upper_bound=r)
    d, j = d.reshape(len(picks), -1), j.reshape(len(picks), -1)
    pairs = [(d[i, k], i, j[i, k]) for i in range(len(picks)) for k in range(d.shape[1]) if np.isfinite(d[i, k])]
    pairs.sort()
    used_t = set()
    n = 0
    for _, i, jj in pairs:
        if hit[i] or jj in used_t:
            continue
        hit[i] = True
        used_t.add(jj)
        n += 1
    return n, hit


def _shift_vote(a: np.ndarray, b: np.ndarray, max_shift_a: float, bin_a: float) -> np.ndarray:
    """The translation t (Å) maximising the pairs b ~ a + t: the peak of the 3D histogram of differences within
    max_shift_a (bins of bin_a, the peak refined by the mean of the differences in its bin and neighbours)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(b)
    diffs = []
    for i, nb in enumerate(tree.query_ball_point(a, max_shift_a)):
        if nb:
            diffs.append(b[nb] - a[i])
    if not diffs:
        return np.zeros(3)
    d = np.concatenate(diffs)
    k = np.floor(d / bin_a).astype(np.int64)
    key = (k[:, 0] * 100003 + k[:, 1]) * 100003 + k[:, 2]
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    top = cnt.argmax()
    kc = k[np.flatnonzero(inv == top)[0]]
    near = np.all(np.abs(k - kc) <= 1, axis=1)
    return d[near].mean(0)


def register_points(truth_a: np.ndarray, picks_a: np.ndarray, radius_a: float, max_shift_a: float = 1500.0,
                    iters: int = 6, orientations=ORIENTATIONS) -> dict:
    """Deposited points (Å, centred, x y z) -> our frame by an axis-aligned orientation, a translation and a small
    linear refinement (module docstring). Returns dict(map=callable, matched, share, orientation, mirror, linear,
    shift_a, second_share, chance_matched)."""
    T = np.asarray(truth_a, float).reshape(-1, 3)
    Pk = np.asarray(picks_a, float).reshape(-1, 3)
    res = []
    for swap, f in orientations:
        To = orient_vector(T, swap, f)
        t = _shift_vote(To, Pk, max_shift_a, radius_a / 2)
        M, c = np.eye(3), t
        for _ in range(iters):
            q = To @ M.T + c
            n, hit = match(q, Pk, radius_a)
            if n < 8:
                break
            from scipy.spatial import cKDTree
            dd, jj = cKDTree(Pk).query(q[hit])
            X = np.c_[To[hit], np.ones(int(hit.sum()))]
            sol, *_ = np.linalg.lstsq(X, Pk[jj], rcond=None)
            M2, c2 = sol[:3].T, sol[3]
            if np.abs(M2 - np.eye(3)).max() > 0.08:        # only small linear parts (gauge, scale): else rigid shift
                M2 = np.eye(3)
                c2 = (Pk[jj] - To[hit]).mean(0)
            M, c = M2, c2
        n, _ = match(To @ M.T + c, Pk, radius_a)
        res.append((n, swap, f, M, c))
    res.sort(key=lambda r: -r[0])
    n, swap, f, M, c = res[0]
    fn = lambda p: orient_vector(np.asarray(p, float).reshape(-1, 3), swap, f) @ M.T + c
    ctrl = Pk * np.array([-1.0, 1.0, 1.0])
    nc, _ = match(fn(T), ctrl, radius_a)
    return dict(map=fn, matched=int(n), share=round(n / max(len(T), 1), 3), swap=bool(swap), flips_zyx=[int(x) for x in f],
                mirror=not proper(swap, f), linear=np.round(M, 4).tolist(), shift_a=np.round(c, 1).tolist(),
                second_share=round(res[1][0] / max(len(T), 1), 3) if len(res) > 1 else None, chance_matched=int(nc))


def pick_scores(picks_a: np.ndarray, score: np.ndarray, keep: np.ndarray, truth_a: np.ndarray, radius_a: float) -> dict:
    """Recall / precision / F1 of the kept picks against the answer within radius_a (and 0.7 / 1.4 x), the best F1
    over the ranking by score, the chance matches of the x-mirrored answer."""
    P = np.asarray(picks_a, float).reshape(-1, 3)
    s = np.asarray(score, float)
    k = np.asarray(keep, bool)
    T = np.asarray(truth_a, float).reshape(-1, 3)
    out = dict(truth=int(len(T)), candidates=int(len(P)), kept=int(k.sum()))
    for r in (radius_a, 0.7 * radius_a, 1.4 * radius_a):
        n, _ = match(P[k], T, r)
        rec, pre = n / max(len(T), 1), n / max(int(k.sum()), 1)
        out[f"r{int(round(r))}"] = dict(matched=n, recall=round(rec, 3), precision=round(pre, 3),
                                        f1=round(2 * rec * pre / max(rec + pre, 1e-9), 3))
    order = np.argsort(-s)
    best = dict(f1=0.0)
    ks = sorted({int(x) for x in np.unique(np.round(np.geomspace(1, max(len(order), 1), 300)))} | {len(order)}) \
        if len(order) else []
    for kk in ks:
        n, _ = match(P[order[:kk]], T, radius_a)
        rec, pre = n / max(len(T), 1), n / kk
        f1 = 2 * rec * pre / max(rec + pre, 1e-9)
        if f1 > best["f1"]:
            best = dict(f1=round(f1, 3), n=int(kk), recall=round(rec, 3), precision=round(pre, 3),
                        threshold=round(float(s[order[kk - 1]]), 4))
    out["best_f1"] = best
    out["chance_matched_kept"] = match(P[k], T * np.array([-1.0, 1.0, 1.0]), radius_a)[0]
    return out


# ------------------------------------------------------------------------------------------------ maps
def soft_sphere(n: int, apix: float, radius_a: float, edge_a: float = 20.0) -> np.ndarray:
    g = (np.arange(n) - n // 2) * apix
    r = np.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    m = np.clip((radius_a + edge_a - r) / edge_a, 0, 1)
    return (0.5 - 0.5 * np.cos(np.pi * m)).astype(np.float32)


def fsc_curve(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> np.ndarray:
    n = a.shape[0]
    fa, fb = np.fft.fftn(a * mask), np.fft.fftn(b * mask)
    k = np.fft.fftfreq(n)
    kk = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + k[None, None, :] ** 2)
    sh = np.rint(kk * n).astype(int).ravel()
    num = np.bincount(sh, (fa * fb.conj()).real.ravel(), n)[: n // 2]
    den = np.sqrt(np.bincount(sh, (np.abs(fa) ** 2).ravel(), n)[: n // 2] *
                  np.bincount(sh, (np.abs(fb) ** 2).ravel(), n)[: n // 2])
    return num / np.maximum(den, 1e-30)


def crossing_a(c: np.ndarray, n: int, apix: float, th: float):
    """Resolution (Å) where the curve first falls below th (linear between shells, from shell 2); Nyquist if never; the
    box (shell 1) when the curve is below th already there (it had extrapolated to 5.6e11 Å on 13069)."""
    if len(c) > 1 and c[1] < th:
        return round(n * apix, 2)
    for i in range(2, len(c)):
        if c[i] < th:
            x = i - 1 + (c[i - 1] - th) / max(c[i - 1] - c[i], 1e-9)
            return round(n * apix / max(x, 1.0), 2)
    return round(2 * apix, 2)


def sphere_ncc(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> float:
    """Weighted normalised cross-correlation of two maps in a soft mask w."""
    sw = float(w.sum())
    am, bm = float((a * w).sum()) / sw, float((b * w).sum()) / sw
    da, db = (a - am) * w, (b - bm) * w
    return float((da * db).sum() / max(np.sqrt(float((da * da).sum()) * float((db * db).sum())), 1e-30))


def best_alignment(mov: np.ndarray, ref: np.ndarray, apix: float, sph: np.ndarray, align=None) -> dict:
    """mov aligned onto ref two ways - voltools.align_maps in the soft sphere sph (it puts mov's centre of mass on the
    sphere's centre, then searches orientations) and with no mask (a search for the part anywhere in the box) - and
    the one whose result correlates better with ref in sph kept (key `search`). The sphere search alone lost a
    10988 map whose density sits off the box centre over a background gradient: ncc 0.67, FSC 0.5 at 120 A, while the
    search without a mask found it (0.88, FSC 0.5 at the 13.5 A Nyquist of the test grid)."""
    import torch

    from celeris import voltools
    align = align or voltools.align_maps
    best = None
    for how, mk in (("sphere", sph), ("anywhere", None)):
        r = align(torch.as_tensor(np.ascontiguousarray(mov).copy()), torch.as_tensor(np.ascontiguousarray(ref).copy()),
                  apix, check_hand=False, mask=None if mk is None else torch.as_tensor(sph), log=lambda *a, **k: None)
        al = r["aligned"]
        al = al.cpu().numpy() if hasattr(al, "cpu") else np.asarray(al)
        c = sphere_ncc(np.asarray(al, np.float64), np.asarray(ref, np.float64), sph)
        if best is None or c > best["sphere_ncc"]:
            best = dict(r, aligned=al, sphere_ncc=c, search=how)
    return best


def answer_on_template(tmpl: np.ndarray, answer: np.ndarray, answer_apix: float, apix: float, diameter_a: float,
                       align=None) -> dict:
    """The answer map placed once onto the template's grid and frame (best_alignment in the soft sphere and anywhere,
    the answer as deposited and mirrored, the better kept): every arm's map is first put on the template, so this one
    placement serves them all, and a per-arm search that lands in a wrong optimum (10988: a template-arm map whose
    answer search stopped at 147 deg, ncc 0.52, FSC 0.5 at 72 A, while the same map scored 11.2 A from the other side)
    no longer decides the score. Returns best_alignment's dict with `map` (the placed answer) and `answer_flipped`."""
    from celeris.jobs import map_to_box
    n = tmpl.shape[0]
    r_ = map_to_box(np.asarray(answer, np.float32), answer_apix, n, apix)
    ref = r_.cpu().numpy() if hasattr(r_, "cpu") else np.asarray(r_, np.float32)
    sph = soft_sphere(n, apix, 0.6 * diameter_a)
    best = None
    for flip, mov in ((False, ref), (True, np.ascontiguousarray(ref[::-1]))):
        r = best_alignment(mov, np.asarray(tmpl, np.float32), apix, sph, align=align)
        if best is None or r["sphere_ncc"] > best["sphere_ncc"]:
            best = dict(r, map=np.asarray(r["aligned"], np.float32), answer_flipped=flip)
    return best


def scores_against_placed(ours: np.ndarray, placed: np.ndarray, apix: float, mask: np.ndarray, sph: np.ndarray) -> dict:
    """FSC 0.5 / 0.143 of a map against an answer already placed on its grid and frame, in mask, and the sphere ncc."""
    n = ours.shape[0]
    c = fsc_curve(np.asarray(ours, np.float64), np.asarray(placed, np.float64), mask)
    return dict(fsc05_a=crossing_a(c, n, apix, 0.5), fsc0143_a=crossing_a(c, n, apix, 0.143),
                ncc=round(float(sphere_ncc(np.asarray(ours, np.float64), np.asarray(placed, np.float64), sph)), 4))


def body_mask(v: np.ndarray, apix: float) -> np.ndarray:
    """The automatic mask of a map (masking.make_mask: 15 A low-pass, its automatic threshold, extended 3 A, soft 6 A),
    as an array on its grid."""
    import torch

    from celeris.masking import make_mask
    m = make_mask(torch.as_tensor(np.ascontiguousarray(v, np.float32)), apix, lowpass_a=15.0)[0]
    return np.clip(m.cpu().numpy() if hasattr(m, "cpu") else np.asarray(m), 0, 1).astype(np.float32)


def map_scores(ours: np.ndarray, apix: float, emdb: np.ndarray, emdb_apix: float, diameter_a: float, mask=None,
               mask_apix: float = 0.0, log=print, mask_on_ours: bool = False, answer_body: bool = False,
               align=None) -> dict:
    """Our map against a deposited map in each hand (module docstring). mask: a fixed mask in the deposited map's frame
    (e.g. RELION's mask_fsc.mrc), resampled with it; else a soft sphere of 0.6 x diameter_a. mask_on_ours: the mask is
    on our map's grid and frame (one mask for several maps of the same frame): the deposited map is moved onto ours
    instead, and the mask mirrored with our map for the other hand. answer_body: the FSC in the deposited map's own
    automatic mask (body_mask) instead, for a deposited map that holds only part of the particle (EMPIAR-13069's
    EMD-73070: the capsid shell, its DNA-filled interior flat; in a sphere the template EMD-8314 itself read FSC 0.5 at
    605 A against it)."""
    if answer_body:
        return _answer_body_scores(ours, apix, emdb, emdb_apix, diameter_a, align)
    from celeris.jobs import map_to_box

    def onto(v, a):
        r = map_to_box(np.asarray(v, np.float32), a, n, apix)
        return r.cpu().numpy() if hasattr(r, "cpu") else np.asarray(r, np.float32)
    n = ours.shape[0]
    ref = onto(emdb, emdb_apix)
    ours = np.asarray(ours, np.float32)
    sph = soft_sphere(n, apix, 0.6 * diameter_a)          # the alignment always in the sphere: a tight mask in the
    if mask is not None:                                    # other map's frame keeps a search from the right pose
        mk = np.clip(onto(mask, mask_apix or emdb_apix), 0, 1)
        what = "given mask (aligned in a soft sphere of 0.6 x the diameter)"
    else:
        mk = sph
        what = f"soft sphere r {0.6 * diameter_a:.0f} A"
    out = {}
    if mask_on_ours and mask is not None:
        mk0 = np.clip(np.asarray(mask, np.float32), 0, 1)
        for hand, fix, m_ in (("as_is", ours, mk0), ("flipped", np.ascontiguousarray(ours[::-1]),
                                                      np.ascontiguousarray(mk0[::-1]))):
            try:
                r = best_alignment(ref, fix, apix, sph)
                al = r["aligned"]
                c = fsc_curve(fix.astype(np.float64), al.astype(np.float64), m_)
                cs = fsc_curve(fix.astype(np.float64), al.astype(np.float64), sph)
                out[hand] = dict(ncc=round(float(r.get("score") or 0), 4), fsc05_a=crossing_a(c, n, apix, 0.5),
                                 fsc0143_a=crossing_a(c, n, apix, 0.143), sphere_fsc05_a=crossing_a(cs, n, apix, 0.5),
                                 angle_deg=round(float(r.get("angle_deg") or 0), 2), search=r["search"])
            except Exception as e:                                     # noqa: BLE001
                out[hand] = dict(error=f"{type(e).__name__}: {e}"[:300])
        ok = {h: v for h, v in out.items() if "fsc05_a" in v}
        if ok:
            out["better_hand"] = min(ok, key=lambda h: (ok[h]["fsc05_a"], -ok[h]["ncc"]))
        out["mask"] = "given mask on our map's grid (the deposited map aligned onto ours in a soft sphere)"
        return out
    for hand, mov in (("as_is", ours), ("flipped", np.ascontiguousarray(ours[::-1]))):
        try:
            r = best_alignment(mov, ref, apix, sph)
            al = r["aligned"]
            c = fsc_curve(al.astype(np.float64), ref.astype(np.float64), mk)
            out[hand] = dict(ncc=round(float(r.get("score") or 0), 4), fsc05_a=crossing_a(c, n, apix, 0.5),
                             fsc0143_a=crossing_a(c, n, apix, 0.143), angle_deg=round(float(r.get("angle_deg") or 0), 2),
                             search=r["search"])
            if mask is not None:
                cs = fsc_curve(al.astype(np.float64), ref.astype(np.float64), sph)
                out[hand].update(sphere_fsc05_a=crossing_a(cs, n, apix, 0.5))
        except Exception as e:                                         # noqa: BLE001
            out[hand] = dict(error=f"{type(e).__name__}: {e}"[:300])
    ok = {h: v for h, v in out.items() if "fsc05_a" in v}
    if ok:
        out["better_hand"] = min(ok, key=lambda h: (ok[h]["fsc05_a"], -ok[h]["ncc"]))
    out["mask"] = what
    return out


def _answer_body_scores(ours, apix, emdb, emdb_apix, diameter_a, align=None) -> dict:
    """map_scores with answer_body: aligned in the soft sphere as always, the FSC in body_mask of the deposited map."""
    from celeris.jobs import map_to_box
    n = ours.shape[0]
    r_ = map_to_box(np.asarray(emdb, np.float32), emdb_apix, n, apix)
    ref = r_.cpu().numpy() if hasattr(r_, "cpu") else np.asarray(r_, np.float32)
    sph = soft_sphere(n, apix, 0.6 * diameter_a)
    mk = body_mask(ref, apix)
    out = {}
    for hand, mov in (("as_is", np.asarray(ours, np.float32)), ("flipped", np.ascontiguousarray(np.asarray(ours)[::-1]))):
        try:
            r = best_alignment(mov, ref, apix, sph, align=align)
            al = r["aligned"].astype(np.float64)
            c = fsc_curve(al, ref.astype(np.float64), mk)
            cs = fsc_curve(al, ref.astype(np.float64), sph)
            out[hand] = dict(ncc=round(float(r.get("score") or 0), 4), fsc05_a=crossing_a(c, n, apix, 0.5),
                             fsc0143_a=crossing_a(c, n, apix, 0.143), sphere_fsc05_a=crossing_a(cs, n, apix, 0.5),
                             angle_deg=round(float(r.get("angle_deg") or 0), 2), search=r["search"])
        except Exception as e:                                         # noqa: BLE001
            out[hand] = dict(error=f"{type(e).__name__}: {e}"[:300])
    ok = {h: v for h, v in out.items() if "fsc05_a" in v}
    if ok:
        out["better_hand"] = min(ok, key=lambda h: (ok[h]["fsc05_a"], -ok[h]["ncc"]))
    out["mask"] = f"the deposited map's automatic mask ({float(mk.mean()):.3f} of the box; aligned in a soft sphere)"
    return out

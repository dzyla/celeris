# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Second stage of the helical symmetry search (helsearch.py): more candidates from the map's layer lines, and every
candidate scored by real-space models of the helix that are not fitted to the noise they are scored against.

    st = second_stage(aligned, apix, pool, n, halves=(h1, h2), outer_a=95, log=print)
    st["ranked"][0]          # dict(rise_a, twist_deg, cv_cc, cv_z, mock_cc, mock_z, model_z, ll_index, ...)

The first stage (helsearch.search_pass) ranks screws by the map's cylindrical autocorrelation C(phi, z). This stage
adds three things:

1. Fourier candidates (fourier_candidates). The aligned map's side views at 72 azimuths (helindexjob.map_spectra) give
   the cylindrical average of its 3D power spectrum; its layer lines (Z, R1) are indexed as Bessel orders n and line
   numbers m of the selection rule Z = n twist / (360 rise) + m / rise (helindex.index_spectra, Klug, Crick and Wyckoff
   1958). Each lattice the lines imply is proposed in both hands (a power spectrum has no hand), refined on C, and
   joins the pool. Every pooled screw also gets the indexing of the observed lines it explains (ll_index: Z, n, m).
2. Cross-validated symmetrisation (cv_scores; half maps only). Half map 1 is symmetrised with the screw
   (helical.symmetrize_helical, the search's z_percentage) and correlated with half map 2, and the reverse; the two
   are averaged. Both maps have their cylindrical average at each (z, r) removed (every screw keeps it, and at low
   resolution it dominates any correlation) and are compared in a cylinder between the search radii over the central
   z_fraction of the box. The halves' noise is independent, so a screw gains only by the signal its copies share: a
   wrong screw smears the subunits and loses, the true one averages the noise of half map 1 down. A true multiple k g
   of the generator g is a symmetry too and scores almost as well (it averages fewer copies): this score separates
   symmetries from non-symmetries, the families of the first stage separate a generator from its multiples.
3. The mock model (MockModel): a model of the helix built from the map's own subunit and the candidate's lattice,
   correlated with the map. The subunit is estimated from the map, not from any candidate: the radial profile of the
   density's non-cylindrical part splits the filament into MOCK_BANDS radial bands of equal energy (each with the
   map's own radial amplitude); the blob is a round Gaussian on the cylinder's surface as wide as the narrow axis of
   the lag-0 lobe of the map's (or the half maps' cross-) correlation on the cylinder (_lobe_cov: the lobe's long
   axis follows a groove when subunits touch along it, and a blob that long fitted the groove at any lattice). The
   maps are low-passed to MOCK_RES_A first (a blob is a subunit, not its atoms). Per band the model is (a) one blob at
   every lattice point and (b) the continuous line through those points (n helices of the candidate's pitch), the
   lattice's phase (phi0, z0) found by an exhaustive search over its unit cell (one FFT convolution, then sums over
   the lattice points) on the map with every helix of the candidate's pitch projected out (_ridge), the two
   amplitudes (>= 0) by least squares. Its correlation with the map's non-cylindrical part is the score (mock_cc;
   mock_line = the line alone). A multiple k g leaves k - 1 of every k subunits and lines empty, a finer lattice g / m
   puts blobs in the gaps, a screw along the groove shares the generator's line and puts its blobs between subunits:
   all fit worse than the generator. With half maps, phases and amplitudes are fitted on one half and scored on the
   other (both ways, averaged).

Rank (rank): the two scores fail in complementary ways. The cross-validated symmetrisation cannot tell a generator
from its multiples (each is a symmetry), and the mock model can prefer a non-symmetry that shares the generator's
line (TMV at 2.2 A: 2.5 g, mock cc 0.230 against the generator's 0.195; cv 0.469 against 0.658). With half maps the
candidates within one null sd of the best cv and of its point group (cv_tie) come first, ordered by the mock model's
z, then the rest by cv; without half maps, the mock model's z alone.

Nulls: NULL_SCREWS random screws per point group (rise log-uniform over the window, twist uniform over the Cn range,
seeded, away from every multiple of the best candidates), each refined locally on the map's correlation as the
layer-line candidates are, scored the same way: their mean and sd give each candidate's z (cv_z, mock_z) against its
own point group's null. The candidates are the best of the whole window, the null screws only of their neighbourhood:
z ranks the candidates against random screws, it is not a p-value; the identity (half map 1 against half map 2,
no symmetry) is the cross-validated score's reference (the true screw averages noise down and can score above it on a
noisy map; on a high signal-to-noise map interpolation keeps it below); model_z is the mock model's z. The
translation control (the best screw's rise at twist 0) flags maps that change little along the axis. The job never
imposes a symmetry with any of it: the table shows the ranking beside the first stage's, the user chooses.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from . import helical as hx

MOCK_BANDS = 3          # radial bands of the mock subunit (each its own phase and amplitude: a slewed subunit)
NULL_SCREWS = 24        # random screws of the null distribution
FOURIER_CANDIDATES = 6  # the index's best this many lattices (both hands) join the pool
MOCK_UP = 2             # the cylinder grid's oversampling about the axis (phase steps finer than a blob)
MOCK_RES_A = 6.0        # the mock model sees the maps low-passed to this (a blob per band is a subunit, not its atoms:
                        # TMV at 2.2 A, 0.91 A/px - helical refinement 092 - gave mock cc 0.07 for every screw unfiltered)
MOCK_APIX = 2.0         # ... and Fourier-cropped to this pixel size when finer (speed)


def mock_maps(maps: list[torch.Tensor], apix: float) -> tuple[list[torch.Tensor], float]:
    """The maps the mock model sees: Fourier-cropped to MOCK_APIX when finer (the field of view kept), low-passed to
    MOCK_RES_A. Returns (maps, pixel size)."""
    from . import voltools as vt
    n = maps[0].shape[-1]
    ap = float(apix)
    if apix < MOCK_APIX and all(m.shape == (n, n, n) for m in maps):
        k = int(round(n * apix / MOCK_APIX))
        k += k % 2
        if 16 <= k < n:
            maps = [vt.fourier_resize(m, k) for m in maps]
            ap = n * apix / k
    return [hx._lowpass(m, ap, MOCK_RES_A) for m in maps], ap


# --------------------------------------------------------------------------------------------- the cylinder
def _wrapn(a, n: int):
    p = 360.0 / n
    w = np.mod(np.asarray(a, np.float64) + 0.5 * p, p) - 0.5 * p
    w = np.where(w <= -0.5 * p + 1e-9, w + p, w)
    return float(w) if np.ndim(w) == 0 else w


def cylinder_samples(v: torch.Tensor, apix: float, r_in_a: float, r_out_a: float, z_fraction: float = 0.9,
                     nphi: int | None = None) -> dict:
    """A map (z, y, x; axis on z through b // 2) on a cylindrical grid (r: 1 px steps from r_in to r_out; phi: nphi
    steps; z: the central z_fraction, 1 px), with the cylindrical average of every (r, z) removed:
    dict(V (nr, nphi, nz), r_a (nr,), nphi, nz, nzh, apix)."""
    dev = v.device
    bz, by, bx = v.shape
    b = min(by, bx)
    r_out = min(r_out_a / apix if r_out_a else 0.45 * b, 0.5 * b - 1.5)
    r_in = max(r_in_a / apix, 1.0)
    r = torch.arange(r_in, r_out + 1e-6, 1.0, device=dev)
    nphi = int(nphi or hx._nice(int(math.ceil(MOCK_UP * 2 * math.pi * r_out / 1.0))))
    nzh = int(math.floor(0.5 * z_fraction * bz))
    z = torch.arange(-nzh, nzh + 1, device=dev, dtype=torch.float32)
    phi = torch.arange(nphi, device=dev, dtype=torch.float32) * (2 * math.pi / nphi)
    nz = len(z)
    gz = ((z + bz // 2 + 0.5) / bz * 2 - 1)[None, None, :].expand(-1, nphi, -1)
    out = torch.empty(len(r), nphi, nz, device=dev)
    cr = max(1, int(4e6 // (nphi * nz)))
    for i in range(0, len(r), cr):
        rr = r[i:i + cr]
        X, Y = rr[:, None] * phi.cos()[None], rr[:, None] * phi.sin()[None]
        g = torch.stack([((X + bx // 2 + 0.5) / bx * 2 - 1)[..., None].expand(-1, -1, nz),
                         ((Y + by // 2 + 0.5) / by * 2 - 1)[..., None].expand(-1, -1, nz),
                         gz.expand(len(rr), -1, -1)], -1)
        Vc = F.grid_sample(v[None, None].float(), g[None], mode="bilinear", align_corners=False)[0, 0]
        out[i:i + cr] = Vc - Vc.mean(1, keepdim=True)
    return dict(V=out, r_a=(r * apix), nphi=nphi, nz=nz, nzh=nzh, apix=float(apix))


def _decyl(v: torch.Tensor, apix: float) -> torch.Tensor:
    """A map minus its cylindrical average at every (z, r) (r in 1 px bins about the box centre)."""
    bz, by, bx = v.shape
    y = torch.arange(by, device=v.device, dtype=torch.float32) - by // 2
    x = torch.arange(bx, device=v.device, dtype=torch.float32) - bx // 2
    rb = torch.sqrt(y[:, None] ** 2 + x[None, :] ** 2).round().long().reshape(-1)
    nr = int(rb.max()) + 1
    flat = v.reshape(bz, -1)
    s = torch.zeros(bz, nr, device=v.device).index_add_(1, rb, flat)
    c = torch.zeros(nr, device=v.device).index_add_(0, rb, torch.ones_like(rb, dtype=torch.float32))
    return (flat - (s / c.clamp_min(1))[:, rb]).reshape(bz, by, bx)


# --------------------------------------------------------------------------------------------- the mock model
def _gauss2(nphi: int, Lz: int, cov, dev) -> torch.Tensor:
    """rfft2 of a 2D Gaussian on the (phi, z) grid of covariance cov = (pp, pz, zz) (grid steps^2; phi circular, z of
    length Lz): an ellipse at any angle on the cylinder's surface."""
    kp = torch.fft.fftfreq(nphi, device=dev)[:, None]
    kz = torch.fft.rfftfreq(Lz, device=dev)[None, :]
    pp, pz, zz = cov
    return torch.exp(-2 * math.pi ** 2 * (pp * kp ** 2 + 2 * pz * kp * kz + zz * kz ** 2))


def _lobe_cov(X: torch.Tensor, nz: int, hp: float, hz: float) -> tuple[float, float, float]:
    """The covariance (grid steps^2) of the Gaussian subunit whose autocorrelation has the lag-0 lobe of X (a circular
    2D correlation on the (phi, z) grid, lag 0 at [0, 0]): the lobe = the connected region above half the peak around
    the origin, its second moments = 0.3466 x the autocorrelation's covariance (a uniform ellipse cut at half height
    of a 2D Gaussian), half of that the subunit's. The lobe follows a ridge (subunits that touch along a groove)."""
    from scipy.ndimage import label
    nphi = X.shape[0]
    Wp = int(min(nphi // 2 - 1, math.ceil(4 * hp) + 2))
    Wz = int(min(nz // 2, math.ceil(4 * hz) + 2))
    ip = torch.arange(-Wp, Wp + 1, device=X.device) % nphi
    iz = torch.arange(-Wz, Wz + 1, device=X.device) % X.shape[1]
    A = (X[ip][:, iz] / X[0, 0].clamp_min(1e-30)).cpu().numpy()
    lab, _ = label(A > 0.5)
    reg = lab == lab[Wp, Wz]
    dp, dz = np.nonzero(reg)
    dp, dz = dp - Wp, dz - Wz
    if len(dp) < 3:
        return (max(0.5, hp / 1.665) ** 2, 0.0, max(0.5, hz / 1.665) ** 2)
    m = np.array([np.mean(dp * dp), np.mean(dp * dz), np.mean(dz * dz)]) + np.array([1 / 12, 0, 1 / 12])
    c = m / 0.3466 / 2.0
    lo = 0.5 ** 2                                                   # (at least half a grid step)
    pp, zz = max(lo, c[0]), max(lo, c[2])
    pz = float(np.clip(c[1], -0.95 * math.sqrt(pp * zz), 0.95 * math.sqrt(pp * zz)))
    return (float(pp), pz, float(zz))


def _both_ways(x: torch.Tensor, K: int) -> torch.Tensor:
    """Lags 0..K-1 of a circular correlation averaged with lags 0..-(K-1)."""
    K = max(2, int(K))
    return 0.5 * (x[:K] + torch.cat([x[:1], torch.flip(x[-(K - 1):], (0,))]))


def _hwhm(c: torch.Tensor) -> float:
    """First index where a 1D curve (value at 0 first) falls below half its value at 0 (linear interpolation)."""
    c = c.cpu().double().numpy()
    if c[0] <= 0:
        return 1.0
    below = np.flatnonzero(c < 0.5 * c[0])
    if not len(below):
        return float(len(c))
    i = int(below[0])
    a, b = c[i - 1], c[i]
    return float(i - 1 + (a - 0.5 * c[0]) / max(a - b, 1e-12))


class MockModel:
    """The map-derived subunit of the mock model (module docstring, 3): radial bands, their amplitudes and blob
    sizes; fit(rise, twist, n, ...) places a blob per band at every lattice point with the lattice's phase fitted.
    cyl: cylinder_samples of the map (halves: one per half; the band amplitudes and blob sizes then come from the
    halves' cross-products, so the noise does not set them)."""

    def __init__(self, cyls: list[dict], bands: int = MOCK_BANDS):
        dev = gpu.exact_device(cyls[0]["V"].device)      # (float64 lattice and phases: on the host for MPS)
        cyls = [{k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in c.items()} for c in cyls]
        self.cyls = cyls
        c0 = cyls[0]
        self.dev, self.apix, self.nphi, self.nz, self.nzh = dev, c0["apix"], c0["nphi"], c0["nz"], c0["nzh"]
        self.r_a = c0["r_a"]
        r = self.r_a / self.apix                                  # px (area element)
        if len(cyls) > 1:
            pw = (cyls[0]["V"] * cyls[1]["V"]).mean((1, 2)).clamp_min(0)      # signal power per radius
        else:
            pw = (c0["V"] ** 2).mean((1, 2))
        amp = pw.sqrt()
        e = (r * pw).to(gpu.wide(pw))
        cum = torch.cumsum(e, 0) / e.sum().clamp_min(1e-30)
        bands = max(1, int(bands))
        edges = [0] + [int(torch.searchsorted(cum, torch.tensor(q / bands, device=dev, dtype=cum.dtype)))
                       for q in range(1, bands)] + [len(r)]
        self.bands = []
        self.Lz = hx._nice(2 * self.nz)
        for a_, b_ in zip(edges[:-1], edges[1:]):
            if b_ <= a_:
                continue
            w = torch.zeros_like(amp)
            w[a_:b_] = amp[a_:b_]
            Ys = [(c["V"] * (r * w)[:, None, None]).sum(0) for c in cyls]            # (nphi, nz) per map
            wn = float((r * w * w).sum())
            # the blob's extent: the lag-0 peak of the (cross-) correlation of this band on the cylinder
            Fy = [torch.fft.rfft2(Y, s=(self.nphi, self.Lz)) for Y in Ys]
            X = torch.fft.irfft2(Fy[0] * Fy[-1].conj(), s=(self.nphi, self.Lz))
            hz = _hwhm(_both_ways(X[0], self.nz // 2))
            hp = _hwhm(_both_ways(X[:, 0], self.nphi // 2))
            rm = float((r[a_:b_] * w[a_:b_]).sum() / w[a_:b_].sum().clamp_min(1e-12))        # mean radius (px)
            # the subunit: a round Gaussian on the surface (px of arc and of z) as wide as the lobe's narrow axis (its
            # long axis follows a ridge along a groove when subunits touch: the ridge is the model's other term)
            cov = _lobe_cov(X, self.nz, hp, hz)
            arc = 2 * math.pi * rm / self.nphi                          # px of arc per phi step at the band's radius
            C = np.array([[cov[0] * arc * arc, cov[1] * arc], [cov[1] * arc, cov[2]]])
            ev = np.linalg.eigvalsh(C)
            sd = math.sqrt(max(0.25, float(ev[0])))
            s_p, s_z = sd / arc, sd
            G = _gauss2(self.nphi, self.Lz, (s_p * s_p, 0.0, s_z * s_z), dev)
            self.bands.append(dict(lo=a_, hi=b_, Ys=Ys, wn=wn, s_z=s_z, s_phi=s_p, r_px=rm, cov=cov, G=G,
                                   elong=round(math.sqrt(max(float(ev[1]), 1e-9) / max(float(ev[0]), 1e-9)), 2)))
        self.E = [float(((c["V"] ** 2).sum((1, 2)) * r).sum()) for c in cyls]        # the maps' energies

    def info(self) -> dict:
        """The subunit as estimated: per band the radii (A), the blob's sd along z (A) and about the axis (deg, and A
        of arc at the band's mean radius)."""
        dphi = 360.0 / self.nphi
        return dict(bands=[dict(r_a=[round(float(self.r_a[b["lo"]]), 1), round(float(self.r_a[b["hi"] - 1]), 1)],
                                sigma_z_a=round(b["s_z"] * self.apix, 2), sigma_phi_deg=round(b["s_phi"] * dphi, 2),
                                sigma_arc_a=round(math.radians(b["s_phi"] * dphi) * b["r_px"] * self.apix, 2),
                                lobe_elongation=b["elong"])
                           for b in self.bands])

    def _points(self, rise: float, twist: float, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Lattice points (phi deg, z A) of a screw through the origin, covering the z grid plus 4 blob sds."""
        zr = (self.nzh + 4 * max(b["s_z"] for b in self.bands)) * self.apix
        k = torch.arange(math.floor(-zr / rise) - 1, math.ceil(zr / rise) + 2, device=self.dev, dtype=torch.float64)
        m = torch.arange(n, device=self.dev, dtype=torch.float64)
        ph = (k[:, None] * twist + 360.0 * m[None] / n).reshape(-1)
        z = (k[:, None] * rise + 0 * m[None]).reshape(-1)
        return ph, z

    def _lookup(self, Yg: torch.Tensor, ph: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Bilinear values of a (nphi, nz) grid at (phi deg, z A) (phi circular, 0 outside the z range)."""
        fp = torch.remainder(ph / 360.0 * self.nphi, self.nphi)
        fz = z / self.apix + self.nzh
        p0, z0 = fp.floor(), fz.floor()
        wp, wz = (fp - p0).float(), (fz - z0).float()
        p0 = p0.long() % self.nphi
        p1 = (p0 + 1) % self.nphi
        z0l = z0.long()
        ok0 = (z0l >= 0) & (z0l < self.nz)
        ok1 = (z0l + 1 >= 0) & (z0l + 1 < self.nz)
        za, zb = z0l.clamp(0, self.nz - 1), (z0l + 1).clamp(0, self.nz - 1)
        v0 = ((1 - wp) * Yg[p0, za] + wp * Yg[p1, za]) * ok0
        v1 = ((1 - wp) * Yg[p0, zb] + wp * Yg[p1, zb]) * ok1
        return (1 - wz) * v0 + wz * v1

    def _model(self, band: dict, ph: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """The band's model on the cylinder grid: unit blobs at (phi, z), its cylindrical average removed."""
        fp = torch.remainder(ph / 360.0 * self.nphi, self.nphi)
        fz = z / self.apix + self.nzh
        D = torch.zeros(self.nphi, self.Lz, device=self.dev)
        p0, z0 = fp.floor(), fz.floor()
        wp, wz = (fp - p0).float(), (fz - z0).float()
        p0 = p0.long() % self.nphi
        z0 = z0.long()
        for dp, dz, w in ((0, 0, (1 - wp) * (1 - wz)), (1, 0, wp * (1 - wz)), (0, 1, (1 - wp) * wz), (1, 1, wp * wz)):
            zz = (z0 + dz) % self.Lz                                   # (the padding past nz takes what falls out)
            D.index_put_(((p0 + dp) % self.nphi, zz), w, accumulate=True)
        M = torch.fft.irfft2(torch.fft.rfft2(D) * band["G"], s=(self.nphi, self.Lz))[:, :self.nz]
        return M - M.mean(0, keepdim=True)

    def _ridge(self, Y: torch.Tensor, rise: float, twist: float) -> torch.Tensor:
        """The part of Y (nphi, nz) that is constant along the screw's continuous helix phi = (twist / rise) z (its
        projection: per order n about the axis the component exp(i n (phi - 2 pi z / P)), P = 360 rise / twist the
        pitch; a twist of 0: constant along z)."""
        Fp = torch.fft.fft(Y, dim=0)
        nn = torch.fft.fftfreq(self.nphi, d=1.0 / self.nphi, device=self.dev).double()
        zz = (torch.arange(self.nz, device=self.dev, dtype=torch.float64) - self.nzh) * self.apix
        E = torch.exp(1j * 2 * math.pi * nn[:, None] * zz[None] * (twist / (360.0 * rise))).to(Fp.dtype)
        c = (Fp * E).mean(1, keepdim=True)
        return torch.fft.ifft(c * E.conj(), dim=0).real

    def _line(self, band: dict, rise: float, twist: float, n: int, c: float) -> torch.Tensor:
        """The band's continuous line through a lattice's points: n helices phi = c + 360 m / n + (twist / rise) z on
        the cylinder grid, each a Gaussian across (the blob's sd, measured perpendicular to the line on the surface),
        the cylindrical average removed."""
        dphi = 360.0 / self.nphi
        arc = 2 * math.pi * band["r_px"] / self.nphi                    # px of arc per phi step
        ph = torch.arange(self.nphi, device=self.dev, dtype=torch.float64) * dphi
        zz = (torch.arange(self.nz, device=self.dev, dtype=torch.float64) - self.nzh) * self.apix
        p = 360.0 / n
        d = torch.remainder(ph[:, None] - c - (twist / rise) * zz[None] + 0.5 * p, p) - 0.5 * p   # deg, horizontal
        slope = (twist / rise) * self.apix / dphi * arc                 # px of arc per px of z
        perp = d / dphi * arc / math.sqrt(1.0 + slope * slope)
        L = torch.exp(-0.5 * (perp / max(band["s_z"], 0.5)) ** 2).float()
        return L - L.mean(0, keepdim=True)

    def fit(self, rise: float, twist: float, n: int = 1, fit_on: int = 0, score_on: int | None = None,
            max_phases: int = 20000, line: bool = True) -> dict:
        """The mock model of a screw, per band: blobs at the lattice points plus the continuous line through them (n
        helices of the screw's pitch through its points: subunits that touch along the 1-start helix). The lattice's
        phase (phi0 in [0, 360 / n), z0 in [0, rise)) is found on map fit_on with every helix of the screw's pitch
        projected out (_ridge: what any screw of that pitch would fit; the blobs place the lattice on the rest), then
        the two amplitudes (>= 0) are fitted to map fit_on by least squares, and the model's correlation with map
        score_on (default: the same) in the non-cylindrical part is the score, all bands together:
        dict(cc, cc_line (the line alone), phases, amplitudes). A multiple k g has one line of the k its lattice
        leaves out, a finer lattice g / m puts blobs between subunits, a screw along the groove shares the line and
        loses on the blobs."""
        score_on = fit_on if score_on is None else score_on
        ph, z = self._points(rise, twist, n)
        dphi = 360.0 / self.nphi
        num, den, phases, amps = 0.0, 0.0, [], []
        num_r, den_r = 0.0, 0.0
        for b in self.bands:
            Yf, Ysc, wn = b["Ys"][fit_on], b["Ys"][score_on], b["wn"]
            Yres = Yf - self._ridge(Yf, rise, twist) if line else Yf
            Yg = torch.fft.irfft2(torch.fft.rfft2(Yres, s=(self.nphi, self.Lz)) * b["G"],
                                  s=(self.nphi, self.Lz))[:, :self.nz]
            sp = max(dphi, b["s_phi"] * dphi / 2.0)                    # phase steps: half a blob sd (deg, A)
            sz = max(0.25 * self.apix, b["s_z"] * self.apix / 2.0)
            np_, nz_ = max(1, int(math.ceil(360.0 / n / sp))), max(1, int(math.ceil(rise / sz)))
            while np_ * nz_ > max_phases:
                np_, nz_ = max(1, int(np_ * 0.8)), max(1, int(nz_ * 0.8))
            P0 = torch.arange(np_, device=self.dev, dtype=torch.float64) * (360.0 / n / np_)
            Z0 = torch.arange(nz_, device=self.dev, dtype=torch.float64) * (rise / nz_)
            PP, ZZ = (a.reshape(-1) for a in torch.meshgrid(P0, Z0, indexing="ij"))
            S = torch.zeros(len(PP), device=self.dev)
            ch = max(1, int(4e6 // max(1, len(ph))))
            for i in range(0, len(PP), ch):
                S[i:i + ch] = self._lookup(Yg, PP[i:i + ch, None] + ph[None], ZZ[i:i + ch, None] + z[None]).sum(1)
            j = int(torch.argmax(S))
            p0, z0 = float(PP[j]), float(ZZ[j])
            M = self._model(b, ph + p0, z + z0)
            L = self._line(b, rise, twist, n, p0 - (twist / rise) * z0) if line else None
            # least squares (>= 0) for the blobs' and the line's amplitudes (units: density x w(r); wn = sum r w^2)
            mm, ym = wn * float((M * M).sum()), float((M * Yf).sum())
            a, l_ = max(ym, 0.0) / max(mm, 1e-30), 0.0
            if L is not None:
                ll, ml, yl = wn * float((L * L).sum()), wn * float((M * L).sum()), float((L * Yf).sum())
                det = mm * ll - ml * ml
                a2, l2 = ((ll * ym - ml * yl) / det, (mm * yl - ml * ym) / det) if det > 1e-12 * mm * ll else (-1, -1)
                if a2 >= 0 and l2 >= 0:
                    a, l_ = a2, l2
                elif max(yl, 0.0) ** 2 / max(ll, 1e-30) > max(ym, 0.0) ** 2 / max(mm, 1e-30):
                    a, l_ = 0.0, max(yl, 0.0) / max(ll, 1e-30)
                bl = max(yl, 0.0) / max(ll, 1e-30)                       # the line alone
                num_r += bl * float((L * Ysc).sum())
                den_r += bl * bl * ll
            f = a * M + (l_ * L if L is not None else 0.0)
            num += float((f * Ysc).sum())
            den += wn * float((f * f).sum())
            phases.append((round(p0, 2), round(z0, 3)))
            amps.append((float(a), float(l_)))
        nrm = math.sqrt(max(self.E[score_on], 1e-30))
        cc = num / (math.sqrt(den) * nrm) if den > 0 else 0.0
        cc_r = num_r / (math.sqrt(den_r) * nrm) if den_r > 0 else 0.0
        return dict(cc=float(cc), cc_line=float(cc_r), phases=phases, amplitudes=amps)

    def scores(self, rise: float, twist: float, n: int = 1) -> dict:
        """dict(cc, line): cross-validated with two maps (fit on each, score on the other, mean), else fit and score on
        the map; line = the continuous line through the lattice's points alone."""
        f = [self.fit(rise, twist, n, 0, 1), self.fit(rise, twist, n, 1, 0)] if len(self.cyls) > 1 else \
            [self.fit(rise, twist, n, 0, 0)]
        return dict(cc=float(np.mean([x["cc"] for x in f])), line=float(np.mean([x["cc_line"] for x in f])))

    def score(self, rise: float, twist: float, n: int = 1) -> float:
        return self.scores(rise, twist, n)["cc"]


# --------------------------------------------------------------------------------------------- cross-validated symmetry
class CVSymmetry:
    """Cross-validated symmetrisation (module docstring, 2): halves cropped about the axis to the cylinder, their
    cylindrical averages removed after the symmetrisation; score(rise, twist, n) = the mean of cc(sym(h1), h2) and
    cc(sym(h2), h1) in the cylinder (r_in..r_out) over the central z_fraction."""

    def __init__(self, h1: torch.Tensor, h2: torch.Tensor, apix: float, r_in_a: float, r_out_a: float,
                 z_percentage: float = 0.3, z_fraction: float = 0.9):
        bz, by, bx = h1.shape
        half = int(min(by, bx) // 2)
        c = int(min(half, math.ceil(r_out_a / apix + 6)))       # in-plane crop to the cylinder (+ a margin)
        sl = (slice(None), slice(by // 2 - c, by // 2 + c), slice(bx // 2 - c, bx // 2 + c))
        self.h = [h1[sl].contiguous().float(), h2[sl].contiguous().float()]
        self.apix, self.zp = float(apix), float(z_percentage)
        shp = self.h[0].shape
        m = hx.cylinder_mask(shp, apix, r_out_a, r_in_a, soft_a=2 * apix, dev=h1.device).clone()
        nzh = int(math.floor(0.5 * z_fraction * bz))
        zc = torch.arange(bz, device=h1.device) - bz // 2
        m[(zc.abs() > nzh)] = 0
        self.m = m
        self.rows = (bz // 2 - nzh, bz // 2 + nzh + 1)             # the rows scored (symmetrize_helical rows=)
        self.ref = [self._prep(h) for h in self.h]               # the targets: decylindered, masked

    def _prep(self, v: torch.Tensor) -> torch.Tensor:
        x = _decyl(v, self.apix) * self.m
        return x / (x * x).sum().sqrt().clamp_min(1e-20)

    def identity(self) -> float:
        return float((self.ref[0] * self.ref[1]).sum())

    def score(self, rise: float, twist: float, n: int = 1) -> float:
        out = []
        for i in (0, 1):
            try:
                s = hx.symmetrize_helical(self.h[i], self.apix, rise, twist, f"C{n}", self.zp, rows=self.rows)
            except ValueError:                                       # (a rise longer than the box allows)
                return float("nan")
            out.append(float((self._prep(s) * self.ref[1 - i]).sum()))
        return 0.5 * (out[0] + out[1])


# --------------------------------------------------------------------------------------------- layer lines
def _log10_result(res: dict) -> dict:
    """helspectra's stored form (log10 spectra) of a linear map_spectra result, as helspectra.load gives it."""
    def lg(a):
        a = np.asarray(a, np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(a > 0, np.log10(np.where(a > 0, a, 1.0)), np.nan).astype(np.float32)
    return dict(sum_ps=lg(res["sum_ps"]), ps_sum=lg(res["ps_sum"]), avg=np.asarray(res["avg"], np.float32),
                meta=dict(res["meta"]))


def map_lines(aligned: torch.Tensor, apix: float, outer_a: float, rise_range, n: int, dev=None,
              log=None) -> dict:
    """The layer lines of a map whose axis is z (helindexjob.map_spectra: 72 side views, their summed power
    spectra), indexed for Cn lattices in the rise window (helindex.index_spectra): its result dict (lines, families,
    dk, radius_a, ...)."""
    from . import helindex as hi
    from .helindexjob import HelicalIndexSettings, map_spectra
    s = HelicalIndexSettings(rise_min_a=float(rise_range[0]), rise_max_a=float(rise_range[1]), point_group=f"C{n}",
                             radius_a=float(outer_a), axis="z")
    res, _, _ = map_spectra(aligned, apix, s, dev or aligned.device, log=log or (lambda *a: None))
    d = _log10_result(res)
    return hi.index_spectra(d, 0, hi.IndexSettings(rise_min_a=float(rise_range[0]), rise_max_a=float(rise_range[1]),
                                                   point_group=f"C{n}", radius_a=float(outer_a)))


def line_indexing(ix: dict, rise: float, twist: float, n: int = 1) -> dict:
    """The observed layer lines a screw explains: dict(explained (weight share), lines [dict(Z, n, m)]) with the
    selection rule Z = n twist / (360 rise) + m / rise (n signed with the twist's hand; the power spectrum gives |n|)."""
    from . import helindex as hi
    lines = ix.get("lines") or []
    if not lines or not ix.get("dk"):
        return dict(explained=None, lines=[])
    q = hi.score_lattices(lines, float(ix["dk"]), [rise], [abs(twist)], n)
    out = []
    a, bb = abs(twist) / (360.0 * rise), 1.0 / rise
    for l, o, ok in zip(lines, q["orders"][:, 0], q["matched"][:, 0]):
        if o < 0 or not ok:
            continue
        Z = float(l["Z"])
        # the sign of n: the one whose m lands on Z (n = 0: either)
        best = None
        for sg in ((1,) if o == 0 else (1, -1)):
            m = round((Z - sg * o * a) / bb)
            d = abs(Z - sg * o * a - m * bb)
            if best is None or d < best[0]:
                best = (d, sg * int(o) * (1 if twist >= 0 else -1), int(m))
        out.append(dict(Z=round(Z, 5), n=best[1], m=best[2]))
    return dict(explained=round(float(q["explained"][0]), 3), lines=out)


def fourier_candidates(ix: dict, rise_range, twist_range, n: int, k: int = FOURIER_CANDIDATES) -> list[dict]:
    """The index's best k lattices as screws, both hands, wrapped to the Cn range and kept within the windows."""
    from . import helindex as hi
    out = []
    for c in hi.candidate_list(ix, k):
        t = _wrapn(c["twist_deg"], n)
        if rise_range[0] <= c["rise_a"] <= rise_range[1] and twist_range[0] <= t <= twist_range[1]:
            out.append(dict(rise_a=float(c["rise_a"]), twist_deg=float(t), source="layer lines",
                            seed=f"layer-line index #{c['rank']}", ll_rank=int(c["rank"])))
    return out


# --------------------------------------------------------------------------------------------- the stage
def _same(a: dict, b: dict, n: int, tol_z: float, tol_phi: float) -> bool:
    return (abs(a["rise_a"] - b["rise_a"]) <= max(0.003 * b["rise_a"], 0.2 * min(tol_z, b["rise_a"]))
            and abs(_wrapn(a["twist_deg"] - b["twist_deg"], n)) <= max(0.3, 0.5 * tol_phi))


def null_screws(rise_range, n: int, k: int = NULL_SCREWS, avoid=(), tol=(0.5, 2.0), seed: int = 0) -> list[dict]:
    """k random screws: rise log-uniform over the window, twist uniform over (-180 / n, 180 / n], none within tol
    (A, deg) of a screw in avoid (or of any multiple of one inside the window: k g is a symmetry too). When the window
    is too small for k such screws at that tolerance (a coarse map's wide peaks in a narrow Cn window), the tolerance
    is halved until there are k."""
    rng = np.random.default_rng(seed)
    lo, hi = float(rise_range[0]), float(rise_range[1])
    tz, tp = float(tol[0]), float(tol[1])
    out = []
    for _ in range(8):
        out, tries = [], 0
        while len(out) < k and tries < 50 * k:
            tries += 1
            r = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
            t = float(rng.uniform(-180.0 / n, 180.0 / n))
            if not any(abs(r - q * a["rise_a"]) <= tz and abs(_wrapn(t - q * a["twist_deg"], n)) <= tp
                       for a in avoid for q in range(1, min(200, int(hi / max(a["rise_a"], 1e-6))) + 1)):
                out.append(dict(rise_a=r, twist_deg=t))
        if len(out) >= k:
            break
        tz, tp = 0.5 * tz, 0.5 * tp
    return out


def _finite(x) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating)) and math.isfinite(float(x))


def rank(cands: list[dict], null: dict, null_by: dict | None = None) -> list[dict]:
    """The second stage's order (module docstring, Rank): with half maps, the candidates whose cross-validated
    symmetrisation is within one null sd of the best and of its point group (cv_tie: symmetries of the map, a
    generator and its multiples alike) first, by the mock model's z, then the rest by cv; without half maps, by the
    mock model's z. null_by:
    {n: null} per point group (beside a detected Cn): the sd is that of the best screw's point group."""
    def mz(c):
        return c["mock_z"] if c.get("mock_z") is not None else -1e9
    cvs = [c for c in cands if _finite(c.get("cv_cc"))]
    if not cvs or not null.get("cv"):
        return sorted(cands, key=lambda c: -mz(c))
    top = max(cvs, key=lambda c: c["cv_cc"])
    st = ((null_by or {}).get(top.get("n")) or null).get("cv") or null["cv"]
    cut = top["cv_cc"] - max(float(st["sd"]), 1e-6)
    # the tie is one point group's (the best cv's): its z values are against one null; a screw of another point group
    # follows by cv (per-group mock z are not comparable: a C4 helix's C1 screws had higher mock z than its C4 screw)
    for c in cands:
        c["cv_tie"] = bool(_finite(c.get("cv_cc")) and c["cv_cc"] >= cut and c.get("n") == top.get("n"))
    return sorted(cands, key=lambda c: (not c["cv_tie"], -mz(c) if c["cv_tie"] else
                                        -(c["cv_cc"] if c.get("cv_cc") is not None and np.isfinite(c["cv_cc"])
                                          else -1e9)))


def second_stage(aligned, apix: float, pool: list[dict], n: int, cc=None, halves=None, outer_a: float = 0.0,
                 inner_a: float = 0.0, z_percentage: float = 0.3, z_fraction: float = 0.9, rise_range=(1.0, 30.0),
                 twist_range=(-180.0, 180.0), n_null: int = NULL_SCREWS, n_fourier: int = FOURIER_CANDIDATES,
                 lowpass_a: float = 0.0, log=print, dev=None) -> dict:
    """The stage of the module docstring on a map whose axis is z (aligned), its halves moved the same way (or None)
    and the first stage's candidates (pool: dicts rise_a, twist_deg, ...). cc: the first stage's
    CylindricalCorrelation (Fourier candidates are refined on it). Returns dict(ranked (every screw scored, best
    model_z first), null (cv / mock: mean, sd, p95, n), identity (the halves' cc without symmetry), mock (the
    subunit estimated), lines (the observed layer lines), fourier (the index's candidates), seconds, notes)."""
    log = log or (lambda *a: None)
    t0 = time.time()
    dev = dev or (aligned.device if torch.is_tensor(aligned) else gpu.default())
    v = torch.as_tensor(np.asarray(aligned) if not torch.is_tensor(aligned) else aligned, dtype=torch.float32).to(dev)
    hs = None
    if halves is not None:
        hs = [torch.as_tensor(np.asarray(h) if not torch.is_tensor(h) else h, dtype=torch.float32).to(dev)
              for h in halves]
    if lowpass_a:
        v = hx._lowpass(v, apix, lowpass_a)
        hs = [hx._lowpass(h, apix, lowpass_a) for h in hs] if hs else None
    lo = max(float(rise_range[0]), 0.5 * apix)
    hi = float(rise_range[1]) if cc is None else min(float(rise_range[1]), cc.max_lag_a)
    p = 360.0 / n
    tw_rng = (max(float(twist_range[0]), -0.5 * p), min(float(twist_range[1]), 0.5 * p))
    tol_z, tol_phi = (cc.width_z_a, cc.width_phi_deg) if cc is not None else (2 * apix, 2.0)
    notes = []
    # 1. layer lines: more candidates and every candidate's indexing
    ix, fc = None, []
    try:
        ix = map_lines(v, apix, outer_a or 0.45 * v.shape[-1] * apix, (lo, hi), n, dev)
        fc = fourier_candidates(ix, (lo, hi), tw_rng, n, n_fourier)
    except (ValueError, RuntimeError, IndexError) as e:                 # an extra source: the stage goes on
        notes.append(f"layer lines not indexed: {e}")
    t_ll = time.time() - t0
    cands = []
    for c in pool:                       # the given seeds (the index's) can repeat a family's screw: scored once
        # (the same screw to its refinement's precision, not within a correlation peak: on a 5 A/px map the peak is
        # +-1.4 A, +-17 deg wide and took a screw's mirror image in as a "duplicate"); a screw of another point
        # group (c["n"]: the C1 pass beside a Cn search) is another candidate
        c = dict(c, n=int(c.get("n") or n))
        hit = next((o for o in cands if o["n"] == c["n"] and abs(o["rise_a"] - c["rise_a"]) <= 0.003 * c["rise_a"]
                    and abs(_wrapn(o["twist_deg"] - c["twist_deg"], c["n"])) <= 0.1), None)
        if hit is None:
            cands.append(dict(c))
        elif c.get("seed") and not hit.get("seed"):
            hit["seed"] = c["seed"]
    for c in fc:
        if cc is not None:                                               # the index's Fourier-pixel precision: refined
            r = hx.refine_symmetry(None, apix, c["rise_a"], c["twist_deg"], f"C{n}", cc=cc, rise_frac=0.01,
                                   twist_range_deg=0.5)
            c = dict(c, rise_a=float(r["rise_a"]), twist_deg=float(_wrapn(r["twist_deg"], n)))
        if not lo <= c["rise_a"] <= hi:
            continue
        c = dict(c, n=n)
        hit = next((o for o in cands if o["n"] == n and _same(o, c, n, tol_z, tol_phi)), None)
        if hit is not None:
            hit["ll_rank"] = c["ll_rank"]
            continue
        cands.append(c)
    # 2-3. the real-space scores
    r_out = outer_a or 0.45 * v.shape[-1] * apix
    mm_maps, ap_m = mock_maps(hs if hs else [v], apix)
    cyl = [cylinder_samples(h, ap_m, inner_a, r_out, z_fraction) for h in mm_maps]
    mock = MockModel(cyl)
    cvs = CVSymmetry(hs[0], hs[1], apix, inner_a, r_out, z_percentage, z_fraction) if hs else None
    if not hs:
        notes.append("no half maps: only the mock model's score (fitted and scored on the map itself), no "
                     "cross-validated symmetrisation")
    t1 = time.time()
    for c in cands:
        cn = c["n"]
        c["sym"] = f"C{cn}"
        ms = mock.scores(c["rise_a"], c["twist_deg"], cn)
        c["mock_cc"], c["mock_line"] = ms["cc"], round(ms["line"], 4)
        if cvs is not None:
            c["cv_cc"] = cvs.score(c["rise_a"], c["twist_deg"], cn)
        if ix is not None and cn == n:
            li = line_indexing(ix, c["rise_a"], c["twist_deg"], cn)
            c["ll_explained"], c["ll_index"] = li["explained"], li["lines"][:12]
    t_c = (time.time() - t1) / max(1, len(cands))
    # random screws of every point group in the pool, n_null each (one null per point group: a C1 screw's z is
    # against random C1 screws, a Cn's against random Cn ones), each refined on the map's correlation as the layer-line
    # candidates are (rise +- 1 %, twist +- 0.5 deg): the candidates are maxima of that correlation, so unrefined
    # random points would set the bar too low. Still not a p-value: the candidates are the best of the whole window.
    ns = sorted({c["n"] for c in cands}) or [n]
    nulls = []
    for cn in ns:
        for c in null_screws((lo, hi), cn, n_null, avoid=[c for c in cands if c["n"] == cn][:6],
                             tol=(max(tol_z, 0.02 * lo), max(tol_phi, 1.0)), seed=0 if len(ns) == 1 else cn):
            if cc is not None:
                r = hx.refine_symmetry(None, apix, c["rise_a"], c["twist_deg"], f"C{cn}", cc=cc, rise_frac=0.01,
                                       twist_range_deg=0.5)
                c = dict(rise_a=float(r["rise_a"]), twist_deg=float(_wrapn(r["twist_deg"], cn)))
            c["n"] = cn
            nulls.append(c)
    for c in nulls:
        c["mock_cc"] = mock.score(c["rise_a"], c["twist_deg"], c["n"])
        if cvs is not None:
            c["cv_cc"] = cvs.score(c["rise_a"], c["twist_deg"], c["n"])

    def stats(key, cn):
        x = np.array([c[key] for c in nulls if c["n"] == cn and key in c and np.isfinite(c[key])])
        if len(x) < 3:
            return None
        return dict(mean=round(float(x.mean()), 4), sd=round(float(x.std(ddof=1)), 4),
                    p95=round(float(np.quantile(x, 0.95)), 4), max=round(float(x.max()), 4), n=int(len(x)))
    null_by = {cn: dict(mock=stats("mock_cc", cn), cv=stats("cv_cc", cn) if cvs is not None else None) for cn in ns}
    null = null_by.get(n) or null_by[ns[0]]                           # the search's point group's
    for c in cands:
        for key, zk in (("cv_cc", "cv_z"), ("mock_cc", "mock_z")):
            st = null_by[c["n"]][key.split("_")[0]]
            if st and key in c and _finite(c[key]):
                c[zk] = round((c[key] - st["mean"]) / max(st["sd"], 1e-6), 2)
            if key in c:
                c[key] = round(float(c[key]), 4) if _finite(c[key]) else None
        c["model_z"] = c.get("mock_z")
    ranked = rank(cands, null, null_by)
    for i, c in enumerate(ranked):
        c["model_rank"] = i + 1
    ident = round(cvs.identity(), 4) if cvs is not None else None
    # the translation control: the best screw's rise without its twist (copies stacked along the axis). A screw that
    # does no better than it shows only that the map changes little along z (subunits not resolved about the axis,
    # or stacked rings: twist 0)
    control = None
    if ranked:
        b = ranked[0]
        ms = mock.scores(b["rise_a"], 0.0, b["n"])
        control = dict(rise_a=round(float(b["rise_a"]), 4), twist_deg=0.0, mock_cc=round(ms["cc"], 4))
        if cvs is not None:
            control["cv_cc"] = round(cvs.score(b["rise_a"], 0.0, b["n"]), 4)
        # how far the best screw stands above it, in null sds: by the cross-validated symmetrisation when there are
        # half maps (a translation that symmetrises the halves as well shows no twist), else by the mock model
        key = "cv_cc" if _finite(control.get("cv_cc")) and _finite(b.get("cv_cc")) else "mock_cc"
        sd = (null_by.get(b["n"], null)[key.split("_")[0]] or {}).get("sd") or 0.0
        control["above"] = round((b[key] - control[key]) / max(sd, 1e-6), 2)
        control["by"] = key
        if control["above"] < 1.0:
            notes.append(f"the best screw scores no better than its rise without twist ({b['rise_a']:.3f} A / 0 deg: "
                         f"{key.replace('_cc', '')} cc {control[key]:.3f} vs {b[key]:.3f}): the map changes little "
                         f"along its axis, so its subunits are not resolved about the axis (or it is a stack of rings)")
    # screws of one pitch that the halves cannot tell apart: the helices are resolved, the subunits along them not
    tie = [c for c in ranked if c.get("cv_tie") and abs(c["twist_deg"]) > 1e-3 and ranked and c["n"] == ranked[0]["n"]]
    if len(tie) >= 3:
        pitch = np.array([360.0 * c["rise_a"] / abs(c["twist_deg"]) for c in tie])
        rises = np.array([c["rise_a"] for c in tie])
        same = np.abs(pitch / np.median(pitch) - 1) < 0.03
        # a generator's multiples k g share its pitch and are symmetries too: only rises that are no multiple of a
        # smaller one count (TMV 092: g and 2g - 7g tie, 1 independent rise; a set unresolved along its helices: 6)
        indep = []
        for r_ in sorted(rises[same]):
            if not any(abs(r_ / q - round(r_ / q)) < 0.02 for q in indep):
                indep.append(r_)
        if len(indep) >= 3:
            notes.append(f"{len(indep)} screws of one pitch ({np.median(pitch[same]):.0f} A, C{ranked[0]['n']}) with rises "
                         f"{min(indep):.2f}-{max(indep):.2f} A, none a multiple of another, symmetrise the halves "
                         f"equally well: the helices are resolved, the subunits along them are not - the rise is not "
                         f"determined")
    sec = time.time() - t0
    if ranked:
        b = ranked[0]
        log(f"[helsearch] model scores: {len(ranked)} candidates ({len(fc)} from {len(ix['lines']) if ix else 0} layer "
            f"lines), best {b['rise_a']:.4f} A / {b['twist_deg']:.4f} deg (mock cc {b['mock_cc']:.3f}, z {b.get('mock_z')}"
            + (f"; cross-validated cc {b['cv_cc']:.3f}, z {b.get('cv_z')}, identity {ident:.3f}" if cvs else "")
            + f"), {t_c:.2f} s per candidate, {sec:.0f} s")
    return dict(ranked=ranked, null=null, null_by_group={f"C{k}": v_ for k, v_ in null_by.items()}, identity=ident,
                control=control, mock=mock.info(), fourier=fc,
                lines=[dict(Z=round(float(l["Z"]), 5), z=round(float(l["z"]), 2), r1=round(float(l.get("r1", 0)), 5))
                       for l in (ix or {}).get("lines") or []][:20],
                seconds=round(sec, 1), seconds_lines=round(t_ll, 1), seconds_per_candidate=round(t_c, 3),
                null_screws=[dict(rise_a=round(c["rise_a"], 4), twist_deg=round(c["twist_deg"], 3), sym=f"C{c['n']}",
                                  mock_cc=round(c["mock_cc"], 4),
                                  **({"cv_cc": round(c["cv_cc"], 4)} if "cv_cc" in c else {})) for c in nulls],
                notes=notes)

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Global optics refinement (RELION CtfRefine's "beam tilt / odd aberrations", "even aberrations" and "anisotropic
magnification"; Zivanov et al. 2018, 2020) against a refinement, in separate stages.

Every particle is compared with the projection of its own half map (gold standard) at its pose. The model of a
particle's spectrum at detector frequency k (cycles / box) is

    m(k) = env(k) sin(chi(k) + phi_even(k)) . exp(i phi_odd(k)) . V(A^T (M k)) . exp(-2 pi i k.t / box)

chi: the micrograph's CTF phase (its defocus was fitted on the detector's power spectrum, so the CTF stays at k), M
the 2x2 magnification (identity + anisotropy: the projection is sampled at M k), the aberrations phases at
u = s / s_max (s = |k| / box_a in 1/A, s_max the band's highest frequency) and the angle theta of k:
    odd  = o0 u cos + o1 u sin                (a shift: absorbs a mean offset, not applied)
         + o2 u^3 cos + o3 u^3 sin            (axial coma: beam tilt)
         + o4 u^3 cos 3 + o5 u^3 sin 3        (trefoil)
    even = e0 u^2 + e1 u^2 cos 2 + e2 u^2 sin 2   (defocus, astigmatism: per-particle defocus's business, not applied)
         + e3 u^4                             (spherical aberration error)
         + e4 u^4 cos 2 + e5 u^4 sin 2        (4th-order astigmatism)
         + e6 u^4 cos 4 + e7 u^4 sin 4        (tetrafoil)
The stages read sufficient statistics, one pass over the particles each, so none starves another (a joint L-BFGS over
magnification and aberrations moved only the magnification):
  odd   per detector pixel z(k) = sum_i w x_i conj(m_i) (complex): the odd phase is arg z; Newton on
        sum_k Re(z e^(-i phi_odd)) (closed-form steps, 6 x 6).
  even  per pixel the 2 x 2 normal equations of x ~ a sin(chi) + b cos(chi) (times the projection): the even phase is
        atan2(b, a); L-BFGS on the summed fit with u = (cos, sin) phi_even and an amplitude per shell.
  mag   Gauss-Newton on the 4 entries of M (projection derivatives by central differences), a few passes.
Odd terms are fitted per exposure group (beam tilt changes with the beam-image shift of AFIS / SerialEM multi-shot
collection), even terms and magnification per data set. Beam tilt in mrad follows from the coma terms as RELION
defines it: phase = 2 pi Cs lambda^2 s^2 (s . tau).

The odd phase and the magnification are corrected in the images (correct_images: multiply by exp(-i phi_odd), resample
at M^-1 k exactly - Taylor series of the spectrum in moments of the image), with the defocus taken to the corrected
frame (transform_defocus): written into a CtfRefine's own stacks, or (optics_images on_the_fly) as every job loads the
images (export.job_source -> the engine's loader, composed along the particle chain by compose). Even aberrations change
the CTF, not the image: on the fly their u^4 terms go into the CTF's phase (engine.Optics.even_u4), with the stacks
they are reported only.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import gpu
from .clock import since
from .engine import TWO_PI, Optics

if TYPE_CHECKING:
    from .abinitio import Volume

ODD = ("shift_x", "shift_y", "coma_x", "coma_y", "trefoil_x", "trefoil_y")
EVEN = ("defocus", "astig_x", "astig_y", "spherical", "astig4_x", "astig4_y", "tetrafoil_x", "tetrafoil_y")
ODD_APPLIED = (2, 3, 4, 5)          # the shift terms are a nuisance (refinement shifts)
EVEN_PHYSICAL = (3, 4, 5, 6, 7)     # the defocus / astigmatism terms are the per-particle CTF's
# Higher orders (RELION's odd / even Zernike maximum order, CtfRefine odd_zernike / even_zernike): the basis goes on in
# the same pattern - radial order n, angular orders m = n mod 2 .. n, cos then sin - so a lower order's coefficients
# are a prefix of a higher one's: odd n <= 3 has the 6 terms above, n <= 5 12 (+ u^5 cos / sin of m = 1, 3, 5); even
# n <= 4 the 8 above, n <= 6 15 (+ u^6, u^6 cos / sin 2, 4, 6). Each term belongs to a family of what it is: odd m = 1
# (n >= 3) "tilt" (axial coma), m >= 3 "trefoil" (with pentafoil); even m = 0 (n >= 4) "spherical", m = 2 "astig4",
# m >= 4 "tetrafoil" (with hexafoil); n = 1 / n = 2 are the nuisance shift and defocus terms.
ODD_FAMILIES = ("tilt", "trefoil")
EVEN_FAMILIES = ("spherical", "astig4", "tetrafoil")
FAMILIES = ODD_FAMILIES + EVEN_FAMILIES + ("mag",)


def _index(n_max: int, odd: bool) -> list:
    """(n, m, 0 = cos / 1 = sin) of each term of the odd / even basis up to radial order n_max, in coefficient order."""
    out = []
    for n in range(1 if odd else 2, n_max + 1, 2):
        for m in range(1 if odd else 0, n + 1, 2):
            out += [(n, m, 0)] if m == 0 else [(n, m, 0), (n, m, 1)]
    return out


def odd_order(n_coef: int) -> int:
    """The radial order of an odd coefficient vector of this length (6: 3, 12: 5, 20: 7)."""
    n, k = 1, 2
    while k < n_coef:
        n += 2
        k += n + 1
    return n


def even_order(n_coef: int) -> int:
    """The radial order of an even coefficient vector of this length (8: 4, 15: 6)."""
    n, k = 2, 3
    while k < n_coef:
        n += 2
        k += n + 1
    return n


def n_odd(order: int) -> int:
    return len(_index(order, True))


def n_even(order: int) -> int:
    return len(_index(order, False))


def family_of(n: int, m: int, odd: bool) -> str:
    if odd:
        return "shift" if n == 1 else "tilt" if m == 1 else "trefoil"
    return "defocus" if n == 2 else "spherical" if m == 0 else "astig4" if m == 2 else "tetrafoil"


def family_mask(n_coef: int, odd: bool, families) -> np.ndarray:
    """Which coefficients of an odd / even vector of this length belong to the given families (ODD_FAMILIES /
    EVEN_FAMILIES names; "shift" / "defocus" for the nuisance terms)."""
    fam = set(families)
    return np.array([family_of(n, m, odd) in fam for n, m, _ in _index(odd_order(n_coef) if odd else even_order(n_coef),
                                                                         odd)])


def odd_terms(u: torch.Tensor, th: torch.Tensor, n_max: int = 3) -> torch.Tensor:
    """The odd basis (n_odd(n_max), ...): u^n cos / sin (m th), n = 1, 3, ..., n_max."""
    return torch.stack([u ** n * (torch.cos(m * th) if t == 0 else torch.sin(m * th)) for n, m, t in _index(n_max, True)])


def even_terms(u: torch.Tensor, th: torch.Tensor, n_max: int = 4) -> torch.Tensor:
    """The even basis (n_even(n_max), ...): u^n cos / sin (m th), n = 2, 4, ..., n_max (m = 0: u^n alone)."""
    return torch.stack([u ** n * (torch.ones_like(th) if m == 0 else torch.cos(m * th) if t == 0 else torch.sin(m * th))
                        for n, m, t in _index(n_max, False)])


def pad_coef(c, n_coef: int) -> list:
    """A coefficient vector padded with zeros to n_coef (a lower order's are a prefix of a higher one's)."""
    c = [float(v) for v in c]
    return c + [0.0] * max(0, n_coef - len(c))


def reset_terms(params: dict) -> frozenset:
    """The corrections a CtfRefine's settings reset (reset_tilt, reset_trefoil, reset_spherical, reset_astig4,
    reset_tetrafoil, reset_mag): the FAMILIES names whose earlier values the job drops - for its own images and for every
    job downstream of it (polish.pending_optics / chain_even / optics_chain stop composing that term there)."""
    return frozenset(f for f in FAMILIES if params.get(f"reset_{f}"))


def masked(fit: "OpticsFit", cut) -> "OpticsFit":
    """fit with the families in cut dropped: their odd / even coefficients 0, the magnification the identity ("mag")."""
    cut = set(cut or ())
    if not cut:
        return fit
    d = fit.to_json()
    if cut & set(ODD_FAMILIES):
        d["odd"] = [list(np.where(family_mask(len(o), True, cut), 0.0, np.asarray(o, np.float64)).tolist())
                    for o in fit.odd]
    if cut & set(EVEN_FAMILIES) and fit.even:
        d["even"] = np.where(family_mask(len(fit.even), False, cut), 0.0, np.asarray(fit.even, np.float64)).tolist()
    if "mag" in cut:
        d["mag"] = np.eye(2).tolist()
    return OpticsFit(**d)


def masked_u4(u4, cut) -> list:
    """An Optics.even_u4 vector (the even terms of order >= 4: EVEN[3:] and on) with the families in cut set to 0."""
    u4 = [float(v) for v in u4]
    if not cut or not u4:
        return u4
    m = family_mask(3 + len(u4), False, cut)[3:]
    return [0.0 if k else v for v, k in zip(u4, m)]


def ctf_phase(p: torch.Tensor, optics: Optics, kx: torch.Tensor, ky: torch.Tensor, box_a: float):
    """CTF phase chi (n, F) and envelope (n, F) at frequencies (kx, ky) (F,) in cycles / box, RELION convention as
    engine.ctf_2d (CTF = env sin chi). p: (n, 6) = defocus U, V (A), angle (deg), phase shift (deg), B-factor, scale."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    k3 = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2))
    sx, sy = kx / box_a, ky / box_a
    s2 = sx * sx + sy * sy
    ang = torch.atan2(sy, sx)
    du, dv, da, ph, bf, sc = (p[:, i, None] for i in range(6))
    df = 0.5 * (du + dv) + 0.5 * (du - dv) * torch.cos(2 * (ang - torch.deg2rad(da)))
    if optics.even_u4 or optics.ctf_mag:        # (images corrected on the fly: engine.quartic_phase)
        from .engine import quartic_phase
        chi = math.pi * lam * df * s2 + quartic_phase(optics, sx, sy) + k3 + torch.deg2rad(ph)
    else:
        chi = math.pi * lam * df * s2 - 0.5 * math.pi * cs * lam ** 3 * s2 * s2 + k3 + torch.deg2rad(ph)
    return chi, sc * torch.exp(-bf * s2 / 4)


def ctf_points(p: torch.Tensor, optics: Optics, kx: torch.Tensor, ky: torch.Tensor, box_a: float,
               odd_c: torch.Tensor | None = None, even_c: torch.Tensor | None = None, s_max: float = 1.0):
    """CTF (n, F) at frequencies (kx, ky) in cycles / box (any points, e.g. magnified), with aberration phases:
    even_c (8,) added to chi, odd_c (6,) as a complex factor exp(i phi) (complex then). The older layouts - 4 odd
    terms (coma, trefoil) and 5 even ones (the u^4 terms) - are accepted."""
    chi, env = ctf_phase(p, optics, kx, ky, box_a)
    odd = None
    if odd_c is not None or even_c is not None:
        s = torch.sqrt(kx * kx + ky * ky) / box_a
        u, th = s / s_max, torch.atan2(ky, kx)
        if even_c is not None:
            e = _even8(even_c)
            chi = chi + torch.tensordot(e, even_terms(u, th, even_order(len(e))), dims=1)
        if odd_c is not None:
            o = _odd6(odd_c)
            odd = torch.tensordot(o, odd_terms(u, th, odd_order(len(o))), dims=1)
    out = env * torch.sin(chi)
    if odd is not None:
        out = out * torch.exp(1j * odd)
    return out


def _odd6(c):
    c = torch.as_tensor(c, dtype=torch.float32)
    return torch.cat([c.new_zeros(2), c]) if c.shape[-1] == 4 else c


def _odd_np(c) -> np.ndarray:
    """_odd6 in float64 numpy (the compositions' exact arithmetic)."""
    c = np.asarray(c, np.float64)
    return np.concatenate([np.zeros(2), c]) if len(c) == 4 else c


def _even8(c):
    c = torch.as_tensor(c, dtype=torch.float32)
    return torch.cat([c.new_zeros(3), c]) if c.shape[-1] == 5 else c


# --------------------------------------------------------------------------------------------- results
@dataclass
class OpticsFit:
    mag: list                       # 2x2: the projection is sampled at mag @ k
    odd: list                       # per exposure group, 6 coefficients (ODD; rad at s_max)
    even: list                      # 8 coefficients (EVEN; rad at s_max), one set for the data set
    s_max: float                    # 1/A
    groups: list = field(default_factory=lambda: [0])   # the exposure group ids, in the order of odd
    beam_tilt_mrad: list = field(default_factory=list)  # per group (x, y)
    trefoil_rad: list = field(default_factory=list)     # per group: amplitude at s_max
    cs_delta_mm: float = 0.0        # spherical aberration error from the u^4 term
    anisotropy_pct: float = 0.0
    anisotropy_axis_deg: float = 0.0
    scale_pct: float = 0.0          # isotropic magnification change
    score: dict = field(default_factory=dict)            # per stage: mean normalised correlation^2 before -> after
    n_particles: int = 0

    def odd_phase(self, u, th, g: int = 0, applied: bool = True) -> torch.Tensor:
        c = torch.as_tensor(self.odd[g], dtype=torch.float32, device=u.device)
        if applied:                                     # (the shift terms, n = 1, are not applied)
            c = torch.cat([c.new_zeros(2), c[2:]])
        return torch.tensordot(c, odd_terms(u, th, odd_order(len(c))), dims=1)

    def even_phase(self, u, th, physical: bool = True) -> torch.Tensor:
        c = torch.as_tensor(self.even, dtype=torch.float32, device=u.device)
        if physical:                                    # (the defocus / astigmatism terms, n = 2: the particles' CTF)
            c = torch.cat([c.new_zeros(3), c[3:]])
        return torch.tensordot(c, even_terms(u, th, even_order(len(c))), dims=1)

    @property
    def odd_n(self) -> int:
        return odd_order(max((len(o) for o in self.odd), default=6))

    @property
    def even_n(self) -> int:
        return even_order(len(self.even) or 8)

    def to_json(self) -> dict:
        return asdict(self)


def describe(fit: OpticsFit, optics: Optics) -> OpticsFit:
    """Fill in the physical numbers: beam tilt (mrad) from the coma terms, trefoil amplitude, Cs error, anisotropy."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    s3 = fit.s_max ** 3
    # a beam tilt's coma is 2 pi Cs lambda^2 s^3 tau: at Cs = 0 none, so the coma terms (still fitted and applied as
    # phases) say nothing about the tilt in mrad - left empty, the reports say "not measurable"
    fit.beam_tilt_mrad = [] if cs == 0 else [[float(o[2]) / (TWO_PI * cs * lam ** 2 * s3) * 1e3,
                                              float(o[3]) / (TWO_PI * cs * lam ** 2 * s3) * 1e3] for o in fit.odd]
    fit.trefoil_rad = [float(math.hypot(o[4], o[5])) for o in fit.odd]
    # chi has -pi/2 Cs lambda^3 s^4: an extra e3 u^4 is a Cs change of -e3 / (pi/2 lambda^3 s_max^4)
    fit.cs_delta_mm = float(-fit.even[3] / (0.5 * math.pi * lam ** 3 * fit.s_max ** 4) / 1e7)
    M = np.asarray(fit.mag, np.float64)
    S = 0.5 * (M + M.T)
    ev, vec = np.linalg.eigh(S)
    fit.anisotropy_pct = float((ev[1] - ev[0]) / ev.mean() * 100)
    fit.anisotropy_axis_deg = float(np.degrees(np.arctan2(vec[1, 1], vec[0, 1])) % 180)
    fit.scale_pct = float((np.sqrt(abs(np.linalg.det(M))) - 1) * 100)
    return fit


def _vector(v) -> list:
    """A RELION list value ("[a,b,...]" in a .star, or a list) as floats; [] for none."""
    if v is None:
        return []
    if isinstance(v, str):
        v = [x for x in v.strip().strip("[]").split(",") if x.strip()]
    try:
        return [float(x) for x in v]
    except (TypeError, ValueError):
        return []


def zernike(n: int, m: int, rho, phi):
    """The Zernike polynomial Z(n, m) of RELION's aberration columns (Zivanov et al. 2020; rho = |s| in 1/A, not on a
    unit disc): R_n^|m|(rho) times cos(m phi) for m >= 0, sin(-m phi) for m < 0."""
    a = abs(m)
    R = sum((-1) ** k * math.factorial(n - k) / (math.factorial(k) * math.factorial((n + a) // 2 - k)
                                                  * math.factorial((n - a) // 2 - k)) * rho ** (n - 2 * k)
            for k in range((n - a) // 2 + 1))
    return R * (np.cos(m * phi) if m >= 0 else np.sin(-m * phi))


def zernike_index(n_max: int, odd: bool) -> list:
    """(n, m) of RELION's rlnOddZernike / rlnEvenZernike entries up to order n_max (n ascending, m = -n .. n step 2)."""
    return [(n, m) for n in range(1 if odd else 0, n_max + 1, 2) for m in range(-n, n + 1, 2)]


def _polar(s_max: float, n_r: int = 14, n_a: int = 48):
    r = np.linspace(0.05, 1.0, n_r)[:, None] * float(s_max)
    a = np.linspace(0, 2 * np.pi, n_a, endpoint=False)[None]
    return (r * np.cos(a)).ravel(), (r * np.sin(a)).ravel()


def basis_np(x, y, sm: float, n_max: int, odd: bool) -> np.ndarray:
    """odd_terms / even_terms at u = s / sm of the points (x, y) (1/A), as numpy: (P, n_odd / n_even)."""
    u, t = np.hypot(x, y) / sm, np.arctan2(y, x)
    return np.stack([u ** n * (np.ones_like(t) if m == 0 else np.cos(m * t) if c == 0 else np.sin(m * t))
                     for n, m, c in _index(n_max, odd)], 1)


def odd_from_zernike(z, s_max: float) -> list:
    """Our odd coefficients (rad at s_max, order of the Zernike list's) of the phase sum z_j Z_j (a RELION
    rlnOddZernike vector of 6, 12, ... values: our odd phase is the Zernike sum as it is) - least squares on a polar
    grid, exact (the Zernike polynomials of order <= n span the same odd polynomials as our basis)."""
    z = [float(v) for v in z]
    N = 1
    while len(zernike_index(N, True)) < len(z):
        N += 2
    x, y = _polar(s_max)
    ph = sum(c * zernike(n, m, np.hypot(x, y), np.arctan2(y, x)) for c, (n, m) in zip(z, zernike_index(N, True)))
    return np.linalg.lstsq(basis_np(x, y, s_max, N, True), ph, rcond=None)[0].tolist()


def zernike_from_odd(c, s_max: float) -> list:
    """The inverse: a RELION rlnOddZernike vector (its order: our vector's) of our odd phase c (rad at s_max)."""
    N = odd_order(len(c))
    x, y = _polar(s_max)
    ph = basis_np(x, y, s_max, N, True) @ np.asarray(c, np.float64)
    Z = np.stack([zernike(n, m, np.hypot(x, y), np.arctan2(y, x)) for n, m in zernike_index(N, True)], 1)
    return np.linalg.lstsq(Z, ph, rcond=None)[0].tolist()


def odd_from_relion(values: dict, optics: Optics, s_max: float) -> list | None:
    """Our 6 odd coefficients (ODD, rad at s_max) of a RELION optics group's fitted odd phase (values: rlnBeamTiltX / Y
    in mrad, rlnOddZernike [Z(1,-1), Z(1,1), Z(3,-3), Z(3,-1), Z(3,1), Z(3,3)] on frequencies in 1/A), or None when it
    gives none. The inverse of export.relion_odd_values at magnification 1 (signs checked there against
    relion_reconstruct: the beam tilt's phase has the opposite sign, Zernike phases are ours as they are); Z(3,+-1) =
    (3 s^3 - 2 s) cos / sin is coma plus a shift, Z(1,+-1) a shift (the shift terms are a nuisance, not applied)."""
    if not values:
        return None
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    f = TWO_PI * cs * lam ** 2 * s_max ** 3
    c = [0.0] * 6
    tx, ty = values.get("rlnBeamTiltX"), values.get("rlnBeamTiltY")
    got = False
    if tx is not None or ty is not None:
        c[2] -= float(tx or 0.0) * 1e-3 * f
        c[3] -= float(ty or 0.0) * 1e-3 * f
        got = True
    z = _vector(values.get("rlnOddZernike"))
    if len(z) > 6:                                  # 5th order and above (RELION --odd_aberr_max_n 5): numerically
        hi = odd_from_zernike(z, s_max)
        c = [a + b for a, b in zip(pad_coef(c, len(hi)), hi)]
        return c
    if len(z) >= 6:
        s3 = s_max ** 3
        c[0] += z[1] * s_max - 2 * z[4] * s_max
        c[1] += z[0] * s_max - 2 * z[3] * s_max
        c[2] += 3 * z[4] * s3
        c[3] += 3 * z[3] * s3
        c[4] += z[5] * s3
        c[5] += z[2] * s3
        got = True
    return c if got else None


def even_from_relion(z) -> tuple:
    """A RELION optics group's rlnEvenZernike (Z(0,0) Z(2,-2) Z(2,0) Z(2,2) Z(4,-4) Z(4,-2) Z(4,0) Z(4,2) Z(4,4); s in
    1/A) as additions to our CTF phase chi = -gamma (RELION's CTF phase gamma, Zivanov et al. 2018), in three parts: u4
    = (a, b, c, d, e), the phase s^4 (a + b cos 2t + c sin 2t + d cos 4t + e sin 4t) (per (1/A)^4: engine's even_u4 at
    even_s_max S is u4 x S^4); s2 = (p0, p1, p2), the phase s^2 (p0 + p1 cos 2t + p2 sin 2t) - a defocus / astigmatism
    change (add_defocus); c, a constant phase (rad). The inverse of export.relion_even_zernike (which writes u^4 terms
    with their s^2 and constant parts cancelled), RELION's fitted sets carry all three."""
    if len(z) > 9:                                  # 6th order (RELION --even_aberr_max_n 6): numerically, u4 then
        return _even_from_relion_hi(z)              # carries the 5 s^4 terms and the 7 s^6 terms
    z = (list(z) + [0.0] * 9)[:9]
    z0, z1, z2, z3, z4, z5, z6, z7, z8 = (float(v) for v in z)
    u4 = [-6 * z6, -4 * z7, -4 * z5, -z8, -z4]
    s2 = [-(2 * z2 - 6 * z6), -(z3 - 3 * z7), -(z1 - 3 * z5)]
    return u4, s2, -(z0 - z2 + z6)


def _even_from_relion_hi(z) -> tuple:
    """even_from_relion of an rlnEvenZernike of order 6 (16 values): u4 = the 5 s^4 then the 7 s^6 coefficients (per
    (1/A)^4, (1/A)^6), s2 and the constant as there - least squares on a polar grid (exact)."""
    z = [float(v) for v in z]
    N = 0
    while len(zernike_index(N, False)) < len(z):
        N += 2
    x, y = _polar(0.5)
    rho, t = np.hypot(x, y), np.arctan2(y, x)
    ph = -sum(c * zernike(n, m, rho, t) for c, (n, m) in zip(z, zernike_index(N, False)))   # chi = -gamma
    B = np.concatenate([np.ones((len(x), 1)), basis_np(x, y, 1.0, N, False)], 1)           # u = s: per (1/A)^n
    c = np.linalg.lstsq(B, ph, rcond=None)[0]
    return c[4:].tolist(), c[1:4].tolist(), float(c[0])


def u4_scale(u4, s_from: float, s_to: float) -> list:
    """Optics.even_u4 coefficients (the even terms of order >= 4, EVEN[3:] on: rad at u = s / s_from = 1) at another
    reference frequency s_to: a u^n term scales as (s_to / s_from)^n."""
    orders = [n for n, _, _ in _index(even_order(3 + len(u4)), False)][3:]
    r = float(s_to) / float(s_from)
    return [float(c) * r ** n for c, n in zip(u4, orders)]


def add_defocus(du, dv, ang_deg, s2, optics: Optics):
    """Defocus U, V (A), angle (deg) with a phase s^2 (p0 + p1 cos 2t + p2 sin 2t) added to chi (even_from_relion's s2):
    chi's defocus term is pi lambda df(t) s^2, df(t) = m + h cos 2(t - a), so m += p0 / (pi lambda) and the astigmatism
    vector (h cos 2a, h sin 2a) += (p1, p2) / (pi lambda); U stays along the direction nearest the old angle."""
    du, dv, a = (np.asarray(v, np.float64) for v in (du, dv, np.radians(ang_deg)))
    k = 1.0 / (math.pi * optics.wavelength)
    dm, dc, ds = (float(p) * k for p in s2)
    m, h = 0.5 * (du + dv), 0.5 * (du - dv)
    D = np.stack([np.stack([m + dm + h * np.cos(2 * a) + dc, h * np.sin(2 * a) + ds], -1),
                  np.stack([h * np.sin(2 * a) + ds, m + dm - h * np.cos(2 * a) - dc], -1)], -2)
    return _from_form(D, du, dv, a)


def relion_import(rows: dict, optics: Optics, s_max: float, counts: dict | None = None) -> dict | None:
    """The optics a RELION star's optics groups carry, in our terms (ImportParticles relion_optics apply), or None when no
    group has any. rows: {index from 0 into the odd list: the group's optics-table row}. RELION's model is
    X(k) = CTF(q) exp(i phi_R(q)) V(A^T q) at q = M k, M = rlnMagMat (defocus, Cs and Zernike phases at q); ours
    m(k) = CTF(k) exp(i phi(k)) V(A^T M k) with the images corrected as read (correct_images: the odd phase out, resampled
    to q). So: phi(k) = phi_R(M k) per group (odd_from_relion's coefficients at q - signs checked against
    relion_reconstruct - refitted at k: homogeneous cubics stay cubic, exact); mag = M when every group has the same one
    (else no magnification: noted, the phases still at M_g k); the even phase's u^4 part one set for the data set (Optics
    even_u4: the particle-weighted mean over groups, counts {index: particles}; at q, as RELION, since ctf_mag leaves it
    there), its s^2 and constant parts per group into each particle's defocus / phase shift (defocus_rows). Returns
    dict(fit (OpticsFit: odd per index, mag, s_max), mag_applied, even_u4 (5, at even_s_max), even_s_max, groups
    {index: dict(s2, phase, M)}, notes)."""
    if not rows:
        return None
    G = max(rows) + 1
    sm = float(s_max)
    r = np.linspace(0.05, 1.0, 12)[:, None] * sm
    a = np.linspace(0, 2 * np.pi, 36, endpoint=False)[None]
    sx, sy = (r * np.cos(a)).ravel(), (r * np.sin(a)).ravel()
    Ms, odd, per, u4s, got = {}, [None] * G, {}, {}, False
    for g, row in rows.items():
        row = row or {}
        M = np.eye(2)
        if row.get("rlnMagMat00") is not None:
            M = np.array([[float(row.get("rlnMagMat00", 1.0)), float(row.get("rlnMagMat01", 0.0))],
                          [float(row.get("rlnMagMat10", 0.0)), float(row.get("rlnMagMat11", 1.0))]])
        Ms[g] = M
        cq = odd_from_relion(row, optics, sm)
        if cq is not None:
            q = M @ np.stack([sx, sy])
            N = odd_order(len(cq))
            odd[g] = np.linalg.lstsq(basis_np(sx, sy, sm, N, True), basis_np(q[0], q[1], sm, N, True)
                                     @ np.asarray(cq, np.float64), rcond=None)[0].tolist()
        u4, s2, c = even_from_relion(_vector(row.get("rlnEvenZernike")))
        u4s[g] = u4
        per[g] = dict(s2=s2, phase=c, M=M.tolist())
        got = got or cq is not None or np.abs(M - np.eye(2)).max() > 1e-9 or any(abs(v) > 0 for v in u4 + s2 + [c])
    if not got:
        return None
    n_o = max([len(o) for o in odd if o is not None] + [6])
    odd = [pad_coef(o if o is not None else [], n_o) for o in odd]
    n_u = max(len(v) for v in u4s.values())
    u4s = {g: pad_coef(v, n_u) for g, v in u4s.items()}
    notes = []
    Mlist = list(Ms.values())
    same = all(np.abs(M - Mlist[0]).max() < 1e-6 for M in Mlist)
    mag = Mlist[0] if same else np.eye(2)
    if not same:
        notes.append("the optics groups have different magnification matrices: the images are not resampled for them "
                     "(each group's odd phase is at its own M k; the matrices are kept for a RELION export)")
    w = {g: float((counts or {}).get(g, 1)) for g in u4s}
    tot = sum(w.values()) or 1.0
    u4 = [sum(w[g] * u4s[g][i] for g in u4s) / tot for i in range(n_u)]
    spread = max((max(abs(u4s[g][i] - u4[i]) for i in range(5)) for g in u4s), default=0.0) * sm ** 4
    if spread > 0.2:
        notes.append(f"the optics groups' 4th-order even aberrations differ by up to {spread:.2f} rad at "
                     f"{1 / sm:.2f} A: one set (their particle-weighted mean) is used for all")
    fit = OpticsFit(mag=np.asarray(mag).tolist(), odd=odd, even=[0.0] * n_even(even_order(3 + n_u)), s_max=sm,
                    groups=list(range(G)))
    describe(fit, optics)
    even_u4 = u4_scale(u4, 1.0, sm)                 # (per (1/A)^n -> rad at u = s / sm = 1)
    return dict(fit=fit, mag_applied=bool(same and np.abs(mag - np.eye(2)).max() > 1e-9),
                even_u4=even_u4 if any(abs(v) > 1e-6 for v in even_u4) else [], even_s_max=sm, groups=per, notes=notes)


# cryoSPARC's per-exposure-group optics fields (Global CTF Refinement's results; constant per exposure group): read by
# relion_row_from_cryosparc (import), written through cryosparc_odd / cryosparc_even (export).
#
# The fields' model, in the standard expansion of the wave aberration W(w) = Re{ B2 w conj(w)^2 + 1/3 A2 conj(w)^3
# + 1/4 C3 |w|^4 + S3 w conj(w)^3 + 1/4 A3 conj(w)^4 } (complex angle w = lambda (qx + i qy); every coefficient in A,
# C3 = ctf/cs_mm x 1e7; a complex one's pair (a, b) multiplies |q|^n (cos m t, sin m t)), the phase 2 pi / lambda W,
# q in 1/A at the CTF's frequency (q = M k, M = I + anisomag stored row by row, 0 = none):
#   odd, the phase of exp(i phi): ctf/tilt_A = B2 (axial coma; tilt_A = Cs x beam tilt in rad, Glaeser et al. 2011),
#   ctf/trefoil_A = A2 (threefold astigmatism):
#     phi = 2 pi lambda^2 |q|^2 (tilt_A . q) + (2 pi / 3) lambda^2 (tref0 (qx^3 - 3 qx qy^2) + tref1 (3 qx^2 qy - qy^3))
#   even, added to our chi (the opposite sign of the wave aberration's, as -pi/2 Cs lambda^3 |q|^4 in chi):
#   ctf/cs_mm (C3), ctf/tetra_A = (S3 (star aberration), A3 (fourfold astigmatism)):
#     -pi lambda^3 (1/2 Cs |q|^4 + 2 |q|^2 (t0 (qx^2 - qy^2) + t1 2 qx qy) + 1/2 (t2 Re q^4 + t3 Im q^4)),
#     Cs in A, Re q^4 = qx^4 - 6 qx^2 qy^2 + qy^4, Im q^4 = 4 qx qy (qx^2 - qy^2).
# Evidence (scripts/cryosparc_optics_blackbox.py:
# cryoSPARC's own .cs outputs imported without the fields, a CtfRefine fitting the aberrations from the images against
# cryoSPARC's half maps, in our convention): the polynomials (harmonic order, power of lambda) are the published
# aberration theory's; tilt_A = Cs x tilt (A, cryoSPARC's guide) with the published coma 2 pi Cs lambda^2 |q|^2 (tau . q);
# the signs, the trefoil's 1/3, the star aberration's factor and the tetra_A order (S3 pair first) measured (case c1:
# coma and trefoil at 3.2 A within 0-9 %, residual 0.005 rad against 0.17-0.19 for a flipped sign or trefoil factor 1;
# case c2: the cos 2t term 0.143 measured / 0.145 predicted at 2.6 A, residual 0.010 rad against 0.147 for a flipped
# sign and 0.027 for the pairs swapped; ctf/cs_mm is the whole Cs, 0.009 mm left); the fourfold term's 1/4 is the
# standard expansion's (the data hold it within their noise, not tighter). ctf/anisomag = M - I, row by row, with the
# projection AND the CTF (defocus, Cs, the fields above) at q = M k, measured (scripts/cryosparc_anisomag_blackbox.py,
# record records/data/cryosparc-anisomag-blackbox.json: per-particle correlation of cryoSPARC's images with
# the CTF-modulated projection of its other half map at its poses, 8000 particles each, 5-3 A): best of every arm in
# three Global CTF Refinement outputs (|A| 0.02 / 0.003 / 0.005); against it I - A and (I + A)^-1 lose 0.028 / 0.0011 /
# 0.012 (32-220 SE), the off-diagonal sign flipped 0.0062 / 0.00013 / 0.0073 (12-112 SE), x and y swapped 0.014 /
# 0.0009 / 0.0059, the projection alone (CTF at k) 0.034 / 0.0003 / 0.0034, A x 0.75 or x 1.25 0.006 / 0.00002 /
# 0.0002; A^T is not resolvable (A symmetric within 1e-4). The beam tilt's sign holds there too (flipped: 29-50 SE).
CS_OPTICS = ("ctf/tilt_A", "ctf/trefoil_A", "ctf/tetra_A", "ctf/anisomag", "ctf/shift_A")


def _cs_quartic_basis(sx, sy, lam: float) -> np.ndarray:
    """(P, 5): the phase (rad, our chi's sign) per unit of ctf/cs_mm (mm) and of each ctf/tetra_A entry (A) at q =
    (sx, sy) (1/A); see the model above."""
    sx, sy = np.asarray(sx, np.float64), np.asarray(sy, np.float64)
    s2 = sx * sx + sy * sy
    l3 = math.pi * lam ** 3
    return np.stack([-0.5 * l3 * 1e7 * s2 * s2,
                     -2.0 * l3 * s2 * (sx * sx - sy * sy),
                     -2.0 * l3 * s2 * (2.0 * sx * sy),
                     -0.5 * l3 * (sx ** 4 - 6.0 * sx * sx * sy * sy + sy ** 4),
                     -0.5 * l3 * (4.0 * sx * sy * (sx * sx - sy * sy))], -1)


def relion_row_from_cryosparc(tilt_A, trefoil_A, tetra_A, anisomag, cs_mm: float, optics: Optics) -> dict:
    """RELION optics-table values (rlnBeamTiltX / Y, rlnOddZernike, rlnEvenZernike, rlnMagMat..) of one exposure group's
    cryoSPARC aberration fields; {} for none.

    tilt_A, trefoil_A (2,), tetra_A (4,) in A; anisomag (4,) = M - I row by row; cs_mm the group's own Cs (mm), optics
    the data set's (its cs_mm is the reference RELION's Cs term holds). Read by relion_import, the rows give the
    fields' phases (the model above) at q = M k:
      - the coma as rlnBeamTiltX / Y = -tilt_A / Cs (mrad; RELION's beam tilt phase has the opposite sign to ours,
        relion_import / export.relion_odd_values), with optics.cs_mm != 0; at Cs = 0 a beam tilt makes no phase, so the
        coma goes into rlnOddZernike's Z(3, +-1), Z(1, +-1) coefficients twice those (cancelling their linear part);
      - the trefoil in Z(3, -3) / Z(3, 3) (rlnOddZernike's phase is ours as it is);
      - the group's Cs beyond optics.cs_mm and the tetra_A terms as rlnEvenZernike (export.relion_even_zernike: pure
        s^4 phases of RELION's gamma = -chi);
      - rlnMagMat = I + anisomag.
    Only keys that carry a non-zero value; the beam tilt (x, y) and the magnification matrix (4 entries) are each
    written whole when any of their values is (a reader gets a complete pair / matrix)."""
    lam = optics.wavelength
    tilt = np.asarray(tilt_A, np.float64).reshape(2)
    tref = np.asarray(trefoil_A, np.float64).reshape(2)
    tetra = np.asarray(tetra_A, np.float64).reshape(4)
    aniso = np.asarray(anisomag, np.float64).reshape(4)
    row = {}
    l2 = TWO_PI * lam ** 2
    z = np.zeros(6)                                   # Z(1,-1) Z(1,1) Z(3,-3) Z(3,-1) Z(3,1) Z(3,3)
    z[5], z[2] = l2 / 3.0 * tref[0], l2 / 3.0 * tref[1]
    if np.any(tilt != 0):
        if optics.cs_mm != 0:
            cs = optics.cs_mm * 1e7
            # (+ 0.0: a zero component written as 0.0, not -0.0)
            row["rlnBeamTiltX"], row["rlnBeamTiltY"] = (float(-t / cs * 1e3) + 0.0 for t in tilt)
        else:                                         # Z(3, 1) = (3 s^3 - 2 s) cos t: 3 a s^3 cos t = l2 tilt_x s^3 cos t
            ax, ay = l2 / 3.0 * tilt[0], l2 / 3.0 * tilt[1]
            z[4], z[3] = ax, ay
            z[1], z[0] = 2.0 * ax, 2.0 * ay
    if np.any(z != 0):
        row["rlnOddZernike"] = [float(v) for v in z]
    dcs = float(cs_mm) - float(optics.cs_mm)
    if dcs != 0 or np.any(tetra != 0):
        from .export import relion_even_zernike
        # gamma = -chi: the s^4 (1, cos 2t, sin 2t, cos 4t, sin 4t) coefficients (per (1/A)^4) of the fields' chi
        # beyond the reference Cs, negated
        l3 = math.pi * lam ** 3
        g = (0.5 * l3 * dcs * 1e7, 2.0 * l3 * tetra[0], 2.0 * l3 * tetra[1], 0.5 * l3 * tetra[2], 0.5 * l3 * tetra[3])
        row["rlnEvenZernike"] = [float(v) for v in relion_even_zernike(*g)]
    if np.any(aniso != 0):
        M = np.eye(2) + aniso.reshape(2, 2)
        row.update(rlnMagMat00=float(M[0, 0]), rlnMagMat01=float(M[0, 1]), rlnMagMat10=float(M[1, 0]),
                   rlnMagMat11=float(M[1, 1]))
    return row


def cryosparc_odd(d, s_max: float, optics: Optics) -> tuple:
    """(ctf/tilt_A, ctf/trefoil_A) of an odd phase d = (coma x, coma y, trefoil cos, trefoil sin), given in rad at
    |q| / s_max = 1.

    In u = q / s_max the fields' odd phase is 2 pi lambda^2 s_max^3 (u^2 (tilt_A . u) + 1/3 (tref0 (ux^3 - 3 ux uy^2)
    + tref1 (3 ux^2 uy - uy^3))) (the model above), so each coefficient divides by that factor (trefoil: times 3).
    Independent of Cs."""
    d = np.asarray(d, np.float64).reshape(4)
    f = TWO_PI * optics.wavelength ** 2 * float(s_max) ** 3
    return [float(d[0] / f), float(d[1] / f)], [float(3.0 * d[2] / f), float(3.0 * d[3] / f)]


def cryosparc_even(phase, sx, sy, optics: Optics) -> tuple:
    """(ctf/cs_mm, ctf/tetra_A) whose quartic phase at q = (sx, sy) (1/A) best fits phase (least squares).

    phase: the k^4 part of our CTF phase (rad, Cs included: engine.quartic_phase). The five quartics of the fields (the
    model above) span every homogeneous quartic, so a quartic phase is met exactly."""
    B = _cs_quartic_basis(np.ravel(sx), np.ravel(sy), optics.wavelength)
    c = np.linalg.lstsq(B, np.asarray(phase, np.float64).ravel(), rcond=None)[0]
    return float(c[0]), [float(v) for v in c[1:]]


def defocus_rows(ctf: np.ndarray, group: np.ndarray, imp: dict, optics: Optics) -> np.ndarray:
    """The defocus / phase shift columns (ctf (n, >= 4): U, V, angle, phase shift deg) of particles whose RELION optics
    relion_import applies (group: each row's index into imp["groups"]): each group's even s^2 / constant phases added (at
    q), then - when the magnification is applied - taken to the detector's frame (transform_defocus(..., M^-1)), so a
    reader's transform_defocus(..., M) gives RELION's CTF at q again. Returns a copy."""
    out = np.array(ctf, np.float64, copy=True)
    for g, p in imp["groups"].items():
        sel = np.asarray(group) == g
        if not sel.any():
            continue
        if any(abs(v) > 0 for v in p["s2"]):
            out[sel, 0], out[sel, 1], out[sel, 2] = add_defocus(out[sel, 0], out[sel, 1], out[sel, 2], p["s2"], optics)
        if p["phase"]:
            out[sel, 3] += math.degrees(p["phase"])
    if imp["mag_applied"]:
        out[:, 0], out[:, 1], out[:, 2] = transform_defocus(out[:, 0], out[:, 1], out[:, 2],
                                                            np.linalg.inv(np.asarray(imp["fit"].mag, np.float64)))
    return out


# --------------------------------------------------------------------------------------------- batches
# A fit's batch is sized from the GPU memory left once the spectra and half maps are resident (CtfRefine's `batch`
# is only the upper bound): 256 particles of a box-570 Ewald-sphere fit beside 10 GB of spectra and 1.5x-padded half
# maps (24 GB card) asked for more than was left and the job failed in fit_even. Per particle a stage holds SLICES
# complex spectra of the working box (the fetched image, a projection before its band is cut, the small box's
# padding) and BAND_ROWS[stage] = (a, b): a + b e complex values (8 bytes) per band pixel at once, e = 2 on the Ewald
# sphere (the projection's two caps) - counted from predict / model / uv / fit_mag's temporaries, upper bounds. An
# out-of-memory error anyway halves the batch and runs the same rows again (batched): every result is a sum over
# batches, so the batch changes nothing beyond float rounding.
FIT_SHARE = 0.8                     # of engine.gpu_free (its headroom already set aside)
SLICES = 4
BAND_ROWS = dict(score=(8, 3), odd=(10, 3), even=(12, 4), mag=(20, 4), local=(14, 3))
MIN_ROWS = 8                        # never planned below this: a smaller batch comes only from a real out-of-memory


def row_bytes(b: int, F: int, ewald: bool, stage: str = "score") -> int:
    """Bytes one particle of a batch holds at once in a stage (BAND_ROWS) on a working box b with F band pixels."""
    a, k = BAND_ROWS[stage]
    return int(SLICES * b * (b // 2 + 1) * 8 + (a + k * (2 if ewald else 1)) * F * 8)


def batch_rows(dev, per_row: float, cap: int, share: float = FIT_SHARE, reserve: float = 0.0) -> int:
    """Particles per batch: share of the memory this process may still use on dev (abinitio._free: engine.gpu_free
    after the cached blocks are returned, or with them counted as free while on_devices runs shares on several GPUs;
    less reserve bytes the caller will still take) over per_row bytes, at most cap (the user's batch), at least
    min(cap, MIN_ROWS). Off the GPU: cap."""
    cap = max(1, int(cap))
    if not gpu.is_gpu(dev):
        return cap
    from .engine import ordered_batch_budget
    budget = ordered_batch_budget(dev)
    if budget is not None:
        free = max(0.0, budget - float(reserve))
    else:
        from . import abinitio as ab
        # If uncached memory covers the largest allowed batch, flushing the
        # allocator cannot change the choice. Preserve the low-memory retry.
        limit = float(reserve) + cap * max(per_row, 1) / share if share > 0 else math.inf
        free = max(0.0, ab._budget_for(dev, limit) - float(reserve))
    return int(max(min(cap, MIN_ROWS), min(cap, share * free // max(per_row, 1))))


def batched(n: int, rows: int, work, add=None, log=None, what: str = "", on_oom=None, start: int = 0,
            tag: str = "[optics]") -> int:
    """work(i, j) over consecutive blocks of at most rows rows covering start..n, add(result) after each block that
    completed. A block that ran out of GPU memory runs again, so work must not accumulate state itself: what it sums
    goes through add; it may write values of rows i..j in place (CtfRefine's defocus search), as the block's rerun
    overwrites them. Out of GPU memory (gpu.device_oom) the cached blocks are returned (on_oom() first: the caller
    drops what it keeps), the rows halved and the same block run again, one log line each time; at one row the error
    is raised.
    Returns the rows per block it ended with: a caller that keeps it (Particles.each per stage, CtfRefine's local
    terms) stays at the halved batch for the rest of the job."""
    i, rows = start, max(1, int(rows))
    while i < n:
        j = min(i + rows, n)
        try:
            r = work(i, j)
            oom = False
        except Exception as e:          # noqa: BLE001 - out of GPU memory only (gpu.device_oom: MPS raises a RuntimeError)
            if rows <= 1 or not gpu.device_oom(e):
                raise
            oom = True                  # (handled below: out of the except block, the failed block's tensors are freed)
        if oom:
            if on_oom is not None:
                on_oom()
            from .engine import release_cache
            release_cache()
            rows = max(1, rows // 2)
            if log is not None:
                log(f"{tag} out of GPU memory at {j - i} particles a batch{what}: {rows} a batch from here on")
            continue
        if add is not None:
            add(r)
        i = j
    return rows


# --------------------------------------------------------------------------------------------- the data
class ProjectionBand:
    """The same frequency selection for optics fitting and the defocus search.
    Keep only indices here, so releasing the half maps still releases their memory.
    """

    def __init__(self, vols: Sequence[Volume], band: torch.Tensor, zeta: torch.Tensor | None = None) -> None:
        self.band = band
        self.indices = torch.nonzero(band.flatten()).flatten()
        self.keep = self._reference_mask(vols)
        self.cap = zeta[band] if zeta is not None and self.keep is not None else zeta

    def _reference_mask(self, vols: Sequence[Volume]) -> torch.Tensor | None:
        """Cropping rows and columns preserves band order. A selection including
        padded zeros or a custom projector still needs the full projection.
        """
        from .abinitio import Volume
        from .polish import _BandVolume
        if not vols or not all(isinstance(v, (Volume, _BandVolume)) for v in vols):
            return None
        sizes = {getattr(v, "vol", v).b for v in vols}
        if len(sizes) != 1:
            return None
        b = sizes.pop()
        if b == len(self.band):
            return self.band
        if b % 2 or b > len(self.band):
            return None
        h = b // 2
        band = torch.cat((self.band[:h, :h + 1], self.band[-h:, :h + 1]))
        return band if int(band.sum()) == len(self.indices) else None

    def select(self, x: torch.Tensor) -> torch.Tensor:
        return x.flatten(1).index_select(1, self.indices)

    def _project(self, v: Volume, A: torch.Tensor, kz: torch.Tensor | None = None) -> torch.Tensor:
        if self.keep is None:
            return self.select(v.project(A) if kz is None else v.project(A, kz=kz))
        return v.project(A, keep=self.keep, kz=kz)

    @staticmethod
    def half_rows(half: torch.Tensor, count: int) -> tuple[torch.Tensor, ...]:
        return tuple(torch.nonzero(half == h).squeeze(1) for h in range(count))

    def fill(
        self, out: torch.Tensor, vols: Sequence[Volume], A: torch.Tensor, half: torch.Tensor,
        matrix: torch.Tensor | list | None, rows: tuple | None = None,
    ) -> None:
        """Fill the flat projection or Ewald sum and difference, grouped by half."""
        mag = None if matrix is None else torch.as_tensor(matrix, device=A.device, dtype=torch.float32)
        try:
            for v in vols:
                getattr(v, "vol", v).mag = mag
            if rows is None:
                rows = self.half_rows(half, len(vols))
            for v, k in zip(vols, rows):
                if not len(k):
                    continue
                if self.cap is None:
                    out[k] = self._project(v, A[k])
                else:
                    pp = self._project(v, A[k], self.cap)
                    pm = self._project(v, A[k], -self.cap)
                    out[0, k], out[1, k] = 0.5 * (pp + pm), 0.5 * (pp - pm)
                    del pp, pm
        finally:
            for v in vols:
                getattr(v, "vol", v).mag = None


class Particles:
    """The particles the fits read, in batches, against the projections of their half maps.
    fetch(rows) -> (n, b, b//2+1) spectra (norm="forward") of the particles at those rows; A (N, 3, 3) poses, t (N, 2)
    shifts (A, image = shift_t of the projection), half (N,) 0/1, ctfp (N, 6), group (N,) exposure group index 0..G-1,
    vols: the two half maps (objects with project(A) -> (n, b, b//2+1); a _BandVolume's Volume is .vol), band (b, bh)
    frequencies used. ewald (+1 / -1; 0: flat): the model on the curved Ewald sphere (ewald.py's two side bands, the
    sign as reconstruct.backproject's): x = env (sin chi S - i cos chi D) with S, D = (P(+zeta) +- P(-zeta)) / 2 the
    projections zeta = ewald lambda |k|^2 / 2 off the central plane - predict()'s projection is then (2, n, F) =
    (S, D), and signal() / uv() take it (the flat model is S = P, D = 0)."""

    def __init__(self, fetch, A, t, half, ctfp, group, vols, band, box_a: float, optics: Optics, batch: int = 256,
                 ctf_at_mag: bool = False, ewald: float = 0.0):
        self.fetch, self.vols, self.band, self.box_a, self.optics = fetch, vols, band, box_a, optics
        self.ewald = float(ewald or 0.0)
        self.ctf_at_mag = ctf_at_mag        # the CTF at M k too (RELION's model: defocus in the specimen's frame); default
                                            # at k (the micrograph's CTF fit is in the detector's frame)
        dev = band.device
        self.dev = dev
        self.A, self.t = A.to(dev).float(), t.to(dev).float()
        self.half = torch.as_tensor(half, device=dev).long()
        self._half_batches = {}
        self.ctfp = ctfp.to(dev).float()
        self.group = torch.as_tensor(group, device=dev).long()
        self.G = int(self.group.max()) + 1 if len(self.group) else 1
        self.N, self.batch = len(self.A), batch
        self.log = None                     # (batches halved after an out-of-memory error are logged here)
        self._rows = {}                     # stage -> rows a batch after an out-of-memory error (shared by subsets)
        b, bh = band.shape
        fy = torch.fft.fftfreq(b, d=1.0 / b, device=dev)
        fx = torch.arange(bh, device=dev, dtype=torch.float32)
        self.kx = fx[None, :].expand(b, -1)[band]
        self.ky = fy[:, None].expand(-1, bh)[band]
        kr = torch.sqrt(self.kx ** 2 + self.ky ** 2)
        self.s = kr / box_a                                     # 1/A
        self.s_max = float(self.s.max())
        self.u, self.th = self.s / self.s_max, torch.atan2(self.ky, self.kx)
        self.shell = torch.round(kr).long()
        self.herm = torch.where(self.kx > 0, 2.0, 1.0)          # rfft half plane: a pixel and its Friedel mate
        self.w = self.herm.clone()                              # pixel weights: set by noise_weights()
        self.amp = torch.ones_like(self.herm)                   # map / data amplitude per shell: noise_weights()
        self.zeta = None                                        # (b, bh) cycles / box: the caps' distance off the plane
        if self.ewald:
            fx_ = torch.arange(bh, device=dev, dtype=torch.float32)
            self.zeta = self.ewald * optics.wavelength * (fy[:, None] ** 2 + fx_[None, :] ** 2) / (2.0 * box_a)

        self.projector = ProjectionBand(vols, band, self.zeta)

    def rows(self, stage: str = "score") -> int:
        """Particles a batch of this stage (BAND_ROWS) from the free GPU memory, at most the batch given (and what an
        out-of-memory error left)."""
        cap = min(self.batch, self._rows.get(stage, self.batch))
        return batch_rows(self.dev, row_bytes(self.band.shape[0], len(self.u), bool(self.ewald), stage), cap)

    def each(self, stage: str, work, add=None, n: int | None = None):
        """work(i, j) over the rows 0..n (all) in batches sized for stage, add(result) after each (batched). A stage
        halved by an out-of-memory error stays halved for the rest of the job (self._rows, shared with subsets)."""
        n = self.N if n is None else min(n, self.N)
        k0 = self.rows(stage)
        batches = self._half_batches
        try:
            self._half_batches = self._partition(n, k0)
        except gpu.OutOfMemoryError:
            self._half_batches = {}
        try:
            k = batched(n, k0, work, add, self.log, f" ({stage} stage of the optics fit)")
        finally:
            self._half_batches = batches
        if k < k0:
            self._rows[stage] = k

    def _partition(self, n: int, step: int) -> dict:
        """Group a pass once to avoid two CUDA nonzero waits per projection.
        A resized OOM retry misses the lookup and groups its rows as usual.
        """
        if not gpu.uses_cuda(self.half.device) or n <= step:
            return {}
        half = self.half[:n].cpu().numpy()
        groups = []
        for h in range(len(self.vols)):
            idx = np.flatnonzero(half == h)
            ends = idx.searchsorted(np.arange(0, n + step, step))
            local = torch.from_numpy(idx % step).to(self.dev, non_blocking=True)
            groups.append(local.split(np.diff(ends).tolist()))
        return {(i, min(i + step, n)): rows for i, rows in zip(range(0, n, step), zip(*groups))}

    def _shift(self, i: int, j: int) -> torch.Tensor:
        tt = self.t[i:j]
        return torch.exp(-1j * (TWO_PI / self.box_a) * (self.kx * tt[:, 0, None] + self.ky * tt[:, 1, None]))

    def projections(self, i: int, j: int, M=None, rows=None, shift=None) -> torch.Tensor:
        """Band projections (n, F) of rows i..j with the centring shift, the projection sampled at M k; with ewald
        (2, n, F): S and D of the two caps."""
        A, hh = self.A[i:j], self.half[i:j]
        F_ = len(self.kx)
        grouped = self._half_batches.get((i, j))
        if rows is None:
            rows = grouped
        # A held-out fold often uses just one reference. Its projection is
        # already in particle order, with no gather or scatter needed.
        single = None
        if grouped is not None and rows is grouped:
            single = next((v for v, k in zip(self.vols, rows) if len(k) == len(A)), None)
        if single is not None and not self.ewald and self.projector.keep is not None:
            ref = getattr(single, "vol", single)
            try:
                ref.mag = None if M is None else torch.as_tensor(M, device=self.dev, dtype=torch.float32)
                out = self.projector._project(single, A)
            finally:
                ref.mag = None
        else:
            out = torch.zeros(((2,) if self.ewald else ()) + (j - i, F_), dtype=torch.complex64, device=self.dev)
            self.projector.fill(out, self.vols, A, hh, M, rows)
        return out.mul_(self._shift(i, j) if shift is None else shift)

    def signal(self, P, chi, env):
        """The model (n, F) from predict()'s projection: env P sin chi, or on the Ewald sphere env (sin chi S - i cos
        chi D)."""
        if P.dim() == 3:
            return env * (P[0] * torch.sin(chi) - 1j * P[1] * torch.cos(chi))
        return env * P * torch.sin(chi)

    def _phases(self, fit: OpticsFit | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None:
        """Stage constants on device, including the matrix used by the central projection."""
        if fit is None:
            return None
        u = self.s / fit.s_max
        odd = torch.stack([fit.odd_phase(u, self.th, q, applied=False) for q in range(self.G)])
        mag = torch.as_tensor(fit.mag, device=self.dev, dtype=torch.float32) if fit.mag is not None else None
        return odd, fit.even_phase(u, self.th, physical=False), mag

    def factor(self, i, j, fit: OpticsFit | None, phases=None) -> torch.Tensor:
        """What multiplies the projection of rows i..j besides the CTF: the map's amplitude and the odd phase."""
        if fit is None:
            return self.amp[None].to(torch.complex64)
        odd = (self._phases(fit) if phases is None else phases)[0]
        return self.amp * torch.exp(1j * odd[self.group[i:j]])

    def predict(self, i, j, fit: OpticsFit | None, M=None, *, phases=None, rows=None):
        """(projection times factor(), chi + even phase, envelope) of rows i..j under fit; M: instead of fit.mag."""
        if phases is None:
            phases = self._phases(fit)
        if M is None and fit is not None:
            M = phases[2]
        P = self.projections(i, j, M, rows) * self.factor(i, j, fit, phases)
        kx, ky = self.kx, self.ky
        if self.ctf_at_mag and M is not None:
            M_ = torch.as_tensor(M, device=self.dev, dtype=torch.float32)
            kx, ky = M_[0, 0] * self.kx + M_[0, 1] * self.ky, M_[1, 0] * self.kx + M_[1, 1] * self.ky
        chi, env = ctf_phase(self.ctfp[i:j], self.optics, kx, ky, self.box_a)
        if fit is not None:
            chi = chi + phases[1]
        return P, chi, env

    def uv(self, P, chi, env):
        """(U, V) (n, F): the model's parts that multiply cos e and sin e of an even phase e added to chi, m = U cos e +
        V sin e: U = env P sin chi, V = env P cos chi (Ewald: U = env (sin chi S - i cos chi D), V = env (cos chi S +
        i sin chi D))."""
        if P.dim() == 3:
            sn, cs = torch.sin(chi), torch.cos(chi)
            return env * (P[0] * sn - 1j * P[1] * cs), env * (P[0] * cs + 1j * P[1] * sn)
        return env * P * torch.sin(chi), env * P * torch.cos(chi)

    def model(self, i, j, fit: OpticsFit | None, parts: bool = False, *, phases=None, rows=None):
        """Data x (n, F) and model m (n, F) of rows i..j under fit (None: no optics). parts: (x, the projection
        times factor(), chi + even phase, envelope) instead."""
        x = self.projector.select(self.fetch(torch.arange(i, j)))
        P, chi, env = self.predict(i, j, fit, phases=phases, rows=rows)
        if parts:
            return x, P, chi, env
        return x, self.signal(P, chi, env)

    def noise_weights(self, fit: OpticsFit | None = None, n: int = 2000):
        """Pixel weights herm / noise power of the shell (residual at the best per-particle scale) and the map's
        amplitude relative to the data per shell (FSC-weighted maps are weaker than the signal at high frequency)."""
        nsh = int(self.shell.max()) + 1
        num, den, rp, rc = (torch.zeros(nsh, device=self.dev, dtype=gpu.wide(self.dev)) for _ in range(4))
        self.amp = torch.ones_like(self.herm)

        phases = self._phases(fit)

        def amp_terms(i, j):
            x, m = self.model(i, j, fit, phases=phases)
            return ((x.conj() * m).real * self.herm).sum(0), ((m.abs() ** 2) * self.herm).sum(0)

        def add_amp(r):
            num.index_add_(0, self.shell, r[0].to(num.dtype))
            den.index_add_(0, self.shell, r[1].to(num.dtype))
        self.each("score", amp_terms, add_amp, n=n)
        a = (num / den.clamp_min(1e-30)).clamp_min(1e-3).float()
        self.amp = a[self.shell]

        def noise_terms(i, j):
            x, m = self.model(i, j, fit, phases=phases)
            return (((x - m).abs() ** 2) * self.herm).sum(0), len(x)

        def add_noise(r):
            rp.index_add_(0, self.shell, r[0].to(num.dtype))
            rc.index_add_(0, self.shell, self.herm.to(num.dtype) * r[1])
        self.each("score", noise_terms, add_noise, n=n)
        self.w = self.herm / (rp / rc.clamp_min(1)).float().clamp_min(1e-20)[self.shell]

    def scores(self, fit: OpticsFit | None) -> torch.Tensor:
        """Per particle (N,) float64 on the CPU: the squared noise-weighted normalised correlation of particle and
        model."""
        out = []
        phases = self._phases(fit)

        def work(i, j):
            x, m = self.model(i, j, fit, phases=phases)
            num = (self.w * (x.conj() * m).real).sum(1)
            return (num * num / ((self.w * m.abs() ** 2).sum(1) * (self.w * x.abs() ** 2).sum(1))
                    .clamp_min(1e-30)).cpu().double()
        self.each("score", work, out.append)
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.float64)

    def score(self, fit: OpticsFit | None) -> float:
        """Mean over particles of the squared noise-weighted normalised correlation of particle and model."""
        return float(self.scores(fit).sum()) / max(self.N, 1)

    def subset(self, rows) -> "Particles":
        """The particles at rows (indices into this set), with the same maps, band and optics; exposure groups keep
        their numbers (G as here)."""
        rows = torch.as_tensor(rows, dtype=torch.long).cpu()
        r_d = rows.to(self.dev)
        sub = Particles(lambda r: self.fetch(rows[torch.as_tensor(r).cpu()]), self.A[r_d], self.t[r_d],
                        self.half[r_d], self.ctfp[r_d], self.group[r_d], self.vols, self.band, self.box_a,
                        self.optics, batch=self.batch, ctf_at_mag=self.ctf_at_mag, ewald=self.ewald)
        sub.G = self.G
        sub.log, sub._rows = self.log, self._rows
        return sub


# --------------------------------------------------------------------------------------------- the stages
def _add_rows(z: torch.Tensor, idx: torch.Tensor, rows: torch.Tensor):
    """z[idx] += rows, z complex128: on its device, or (MPS: z on the CPU, gpu.exact_device) the batch summed per
    index on the device first, then added in complex128."""
    if z.device == rows.device:
        z.index_add_(0, idx, rows.to(z.dtype))
    else:
        z += gpu.exact(torch.zeros(z.shape, dtype=rows.dtype, device=rows.device).index_add_(0, idx, rows))


def fit_odd(d: Particles, fit: OpticsFit, iters: int = 20, start=None, free=None) -> OpticsFit:
    """Odd aberrations per exposure group, the rest of fit held: z(k) = sum_i w x conj(m) with the current odd phase
    taken out, then Newton steps on sum_k Re(z exp(-i phi)) from zero, or from start (per group the coefficients, e.g.
    a beam tilt RELION fitted: odd_from_relion). The order is fit.odd's (odd_order of its length). free: the
    families fitted (ODD_FAMILIES names; None: all) - the others held at fit's values (or start's); the shift terms
    are always free (a nuisance)."""
    F = len(d.u)
    n_c = max([len(o) for o in fit.odd] + [6])
    N = odd_order(n_c)
    sd = gpu.exact_device(d.dev)                     # (float64: on the CPU for MPS)
    z = torch.zeros((d.G, F), dtype=torch.complex128, device=sd)
    base = OpticsFit(**{**fit.to_json(), "odd": [[0.0] * n_c] * d.G})

    phases = d._phases(base)

    def work(i, j):
        x, m = d.model(i, j, base, phases=phases)
        return i, j, d.w * x * m.conj()
    d.each("odd", work, lambda r: _add_rows(z, d.group[r[0]:r[1]], r[2]))
    d.stat_odd = z                                                               # (aberration_report, phase_maps)
    B = gpu.exact(odd_terms(d.u, d.th, N))                            # (n_c, F)
    fr = family_mask(n_c, True, ("shift",) + tuple(ODD_FAMILIES if free is None else free))
    fi = torch.as_tensor(np.flatnonzero(fr), device=sd)
    out = []
    for g in range(d.G):
        held = pad_coef(fit.odd[g] if g < len(fit.odd) else [], n_c)
        c = torch.as_tensor(held, dtype=torch.float64, device=sd)
        c[fi] = 0.0
        if start is not None and g < len(start) and start[g] is not None:
            c = torch.as_tensor(pad_coef(_odd6(start[g]).tolist(), n_c), dtype=torch.float64, device=sd)
        for _ in range(iters if float(z[g].real.sum()) > 0 else 0):        # (a group without particles: zeros)
            r = z[g] * torch.exp(-1j * (c @ B))
            Bf = B[fi]
            grad = Bf @ r.imag
            H = (Bf * r.real.clamp_min(0)) @ Bf.T
            step = torch.linalg.solve(H + 1e-9 * torch.trace(H) * torch.eye(len(fi), device=sd, dtype=H.dtype), grad)
            c[fi] = c[fi] + step
            if float(step.abs().max()) < 1e-5:
                break
        out.append(c.float().cpu().tolist())
    fit.odd = out
    return fit


def _even_value(ph: torch.Tensor, R: torch.Tensor, S: torch.Tensor, shell: torch.Tensor, nsh: int) -> torch.Tensor:
    """sum over shells of (sum_k R.u)^2 / sum_k u'Su, u = (cos, sin) of the even phase ph: the fit at each shell's best
    amplitude (one per shell, not per pixel - a per-pixel amplitude leaves the phase unidentified where all particles
    share a defocus)."""
    cu, su = torch.cos(ph), torch.sin(ph)
    num = torch.zeros(nsh, dtype=ph.dtype, device=ph.device).index_add(0, shell, R[0] * cu + R[1] * su)
    den = torch.zeros(nsh, dtype=ph.dtype, device=ph.device).index_add(
        0, shell, S[0] * cu * cu + 2 * S[1] * cu * su + S[2] * su * su)
    return (num * num / den.clamp_min(1e-30)).sum()


def fit_even(d: Particles, fit: OpticsFit, iters: int = 60, nuisance: bool = True, free=None) -> OpticsFit:
    """Even aberrations (one set), the rest held: per pixel the normal equations of x ~ U a + V b (U, V: the model
    with sin / cos of chi - Particles.uv), then L-BFGS on the fit with (a, b) = (cos, sin) of the even phase, an
    amplitude per shell (value() below). nuisance: also the u^2 (defocus, astigmatism) terms - real data's mean
    defocus error would otherwise go into the Cs term; without one (simulations) they only trade with the u^4 terms.
    The order is fit.even's; free: the families fitted (EVEN_FAMILIES names; None: all), the others held at fit's
    values (the whole even phase stays the fit's: a family not fitted keeps what the particles' CTF carried)."""
    F = len(d.u)
    n_c = max(len(fit.even), 8)
    sd = gpu.exact_device(d.dev)                     # (float64: on the CPU for MPS)
    S = torch.zeros((3, F), dtype=torch.float64, device=sd)
    R = torch.zeros((2, F), dtype=torch.float64, device=sd)
    base = OpticsFit(**{**fit.to_json(), "even": [0.0] * n_c})

    phases = d._phases(base)

    def work(i, j):
        x, P, chi, env = d.model(i, j, base, parts=True, phases=phases)
        U, V = d.uv(P, chi, env)
        del P, chi, env
        return ((d.w * U.abs() ** 2).sum(0), (d.w * (U.conj() * V).real).sum(0), (d.w * V.abs() ** 2).sum(0),
                (d.w * (x.conj() * U).real).sum(0), (d.w * (x.conj() * V).real).sum(0))

    def add(r):
        for k in range(3):
            S[k] += gpu.exact(r[k])
        for k in range(2):
            R[k] += gpu.exact(r[3 + k])
    d.each("even", work, add)
    d.stat_even = (R, S)                                                         # (aberration_report, phase_maps)
    E = gpu.exact(even_terms(d.u, d.th, even_order(n_c)))
    c = torch.zeros(n_c, dtype=torch.float64, device=sd, requires_grad=True)
    fam = tuple(EVEN_FAMILIES if free is None else free) + (("defocus",) if nuisance else ())
    keep = torch.as_tensor(family_mask(n_c, False, fam).astype(np.float64), device=sd)
    hold = torch.as_tensor(pad_coef(fit.even, n_c), dtype=torch.float64, device=sd) * (1 - keep)
    if nuisance:                                     # (the u^2 terms: never held, fitted or 0)
        hold = hold * torch.as_tensor((~family_mask(n_c, False, ("defocus",))).astype(np.float64), device=sd)
    opt = torch.optim.LBFGS([c], lr=1, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                            tolerance_change=1e-15)
    nsh = int(d.shell.max()) + 1
    shell = d.shell.to(sd)

    def value(c):
        return _even_value((c * keep + hold) @ E, R, S, shell, nsh)
    with torch.no_grad():
        scale = float(value(c)) or 1.0                                        # the value at no even phase: loss ~ -1

    def closure():
        opt.zero_grad()
        loss = -value(c) / scale
        loss.backward()
        return loss
    opt.step(closure)
    fit.even = (c * keep + hold).detach().float().cpu().tolist()
    return fit


def fit_mag(d: Particles, fit: OpticsFit, iters: int = 3, eps: float = 1e-3) -> OpticsFit:
    """Magnification (one 2x2 for the data set), the rest held: Gauss-Newton on M, each particle at its best scale,
    the model's derivatives by central differences of the matrix."""
    M = torch.as_tensor(fit.mag, dtype=torch.float32, device=d.dev)
    E = torch.eye(4, device=d.dev).reshape(4, 2, 2)
    sd = gpu.exact_device(d.dev)                     # (float64: on the CPU for MPS)
    phases = d._phases(fit)
    for _ in range(iters):
        H = torch.zeros((4, 4), dtype=torch.float64, device=sd)
        gr = torch.zeros(4, dtype=torch.float64, device=sd)
        phases = (*phases[:2], M)

        def work(i, j):
            # Each nonzero on CUDA waits for the host to learn the row count.
            # All nine matrices use exactly the same two particle selections.
            rows = d._half_batches.get((i, j)) or d.projector.half_rows(d.half[i:j], len(d.vols))
            x, P, chi, env = d.model(i, j, fit, parts=True, phases=phases, rows=rows)
            m = d.signal(P, chi, env)
            del P
            a = ((d.w * (x.conj() * m).real).sum(1) / (d.w * m.abs() ** 2).sum(1).clamp_min(1e-30))[:, None]
            r = x - a * m
            del x, m

            # In detector coordinates the eight perturbations move only the
            # projection. Keep the phase and envelope from the central model.
            factor = None if d.ctf_at_mag else d.factor(i, j, fit, phases)
            shift = None if d.ctf_at_mag else d._shift(i, j)

            def trial(matrix: torch.Tensor) -> torch.Tensor:
                if d.ctf_at_mag:
                    return d.signal(*d.predict(i, j, fit, matrix, phases=phases, rows=rows))
                projected = d.projections(i, j, matrix, rows, shift).mul_(factor)
                if projected.dim() == 2:
                    return projected.mul_(env).mul_(sn)
                return d.signal(projected, chi, env)

            sn = torch.sin(chi) if not d.ctf_at_mag and not d.ewald else None
            J = []
            for q in range(4):
                delta = eps * E[q]
                diff = trial(M + delta).sub_(trial(M - delta))
                J.append(diff.mul_(a).div_(2 * eps))
                del diff
            factor = shift = sn = chi = env = None
            # Pack directly in the frequency-major order of the two einsums.
            # This avoids transposing both Jacobians again for the normal matrix.
            J = torch.stack([column.T for column in J], dim=2)           # F, n, 4
            Jw = torch.empty((4, *J.shape[:2]), device=J.device, dtype=J.dtype)
            torch.mul(J.permute(2, 0, 1), d.w[:, None], out=Jw)
            gpu.conj_(Jw)
            return torch.einsum("afn,fnb->ab", Jw, J).real, torch.einsum("afn,fn->a", Jw, r.T).real

        def add(res):
            H.add_(gpu.exact(res[0]))
            gr.add_(gpu.exact(res[1]))
        d.each("mag", work, add)
        step = torch.linalg.solve(H, gr).float().to(d.dev)
        M = M + step.reshape(2, 2)
        if float(step.abs().max()) < 1e-5:
            break
    fit.mag = M.cpu().tolist()
    return fit


def refine_optics(d: Particles, stages=("odd", "even", "mag", "odd"), log=print, even_nuisance: bool = True,
                  even0=None, odd0=None, odd_n: int = 3, even_n: int = 4, free_odd=None, free_even=None) -> OpticsFit:
    """The staged fit: noise weights at no optics, then each stage in turn (each holding the others), scores between.
    even0: the even phase to start from (coefficients at d.s_max: the one the particles' CTF already carries), held
    unless the even stage refits it (from zero: the whole even phase of the families it fits). odd0: per exposure group
    odd coefficients at d.s_max (a beam tilt given with the groups: odd_from_relion) - the first odd stage's start, and
    the odd terms the other stages hold (without an odd stage: what is fitted with them). odd_n / even_n: the radial
    orders of the bases (RELION's odd / even Zernike maximum order: 3 / 4 = ODD / EVEN). free_odd / free_even: the
    families the odd / even stages fit (None: all; the others held at odd0 / even0)."""
    t0 = time.time()
    if d.log is None:
        d.log = log
    n_o, n_e = n_odd(odd_n), n_even(even_n)
    odd_start = [pad_coef(_odd6(o).tolist(), n_o) if o is not None else [0.0] * n_o for o in odd0] \
        if odd0 is not None else None
    fit = OpticsFit(mag=np.eye(2).tolist(), odd=odd_start or [[0.0] * n_o] * d.G,
                    even=pad_coef(even0, n_e) if even0 is not None else [0.0] * n_e,
                    s_max=d.s_max, groups=list(range(d.G)), n_particles=d.N)
    d.noise_weights(None)
    s0 = d.score(None)
    fit.score = {"start": s0}
    prev = s0
    first_odd = [odd_start]
    fns = dict(odd=lambda d_, f_: fit_odd(d_, f_, start=first_odd.pop() if first_odd else None, free=free_odd),
               even=lambda d_, f_: fit_even(d_, f_, nuisance=even_nuisance, free=free_even), mag=fit_mag)
    for k, st in enumerate(stages):
        fit = fns[st](d, fit)
        sc = d.score(fit)
        fit.score[f"{k + 1}_{st}"] = sc
        log(f"[optics] {st}: score {prev:.6f} -> {sc:.6f} ({(sc / prev - 1) * 100:+.3f}%)")
        prev = sc
    describe(fit, d.optics)
    log(summary_line(fit) + f" ({since(t0):.0f} s, {d.N} particles)")
    return fit


# The least micrographs for the held-out test's clustered standard error. Below it the test refuses (z None: "too few
# micrographs for a clustered test", the optics not applied): with < 10 micrographs, falling
# back to each particle its own error ignores the shared defocus error / ice of a micrograph's particles and
# inflates z (tests/test_optics_heldout.py: 5 micrographs of 200 particles sharing their difference, z 28.0 per
# particle against 1.8 over the micrographs).
# From 10 micrographs on, the statistic mean / clustered error is t-distributed on G - 1 degrees of freedom when the
# micrographs share their difference: z 3 against the normal is one-sided p 0.00135, but
# against t(9) p 0.0075 - 5.5 x more fits to noise applied at G = 10. clustered_t tests the micrographs' mean
# differences, one equally weighted value each (a particle-weighted CR2 t is not t(G - 1) with unequal particle counts:
# 2.3 % of nulls at [100, 5 x 9]), with their sample variance on G - 1 df; CtfRefine (optics_heldout_test t) applies
# when that p (full precision) is at most the normal p of optics_min_z, so optics_min_z keeps its meaning (the one-sided
# p of a z) at every micrograph count and particle split.
MIN_CLUSTERS = 10


def clustered_z(diff: np.ndarray, cluster: np.ndarray | None = None) -> float | None:
    """mean(diff) / its standard error, the error robust to correlation within clusters (micrographs: the particles of
    one micrograph share their defocus error and ice): sqrt(sum over clusters of (sum (diff - mean))^2) / n, with the
    small-sample factor G / (G - 1). None (refused) with clusters given but fewer than MIN_CLUSTERS of them; without
    clusters (None: the caller states the particles independent) each particle is its own. Read against the normal
    (CtfRefine optics_heldout_test normal, jobs before its settings version 3); clustered_t for the calibrated test."""
    diff = np.asarray(diff, np.float64)
    n = len(diff)
    if n < 2:
        return 0.0
    r = diff - diff.mean()
    if cluster is not None:
        if len(np.unique(cluster)) < MIN_CLUSTERS:
            return None
        _, inv = np.unique(np.asarray(cluster), return_inverse=True)
        g = np.bincount(inv, weights=r)
    else:
        g = r
    G = len(g)
    se = math.sqrt(float((g * g).sum()) * G / max(G - 1, 1)) / n
    return float(diff.mean() / se) if se > 0 else 0.0


def clustered_t(diff: np.ndarray, cluster: np.ndarray | None = None) -> dict | None:
    """{t, df, p, clusters}: the one-sample t of the clusters' mean differences, each micrograph one equally weighted
    observation (mean over its particles), sample variance, G - 1 degrees of freedom, p its one-sided upper tail.
    Exact for micrographs whose particles share their difference whatever the particle counts
    (a particle-weighted CR2 t accepted 2.3 % of nulls at counts [100, 5 x 9] against a nominal 0.135 %). The
    particle-weighted mean is the reported effect (heldout_gain's gain_pct), not the test. Without clusters each
    particle is its own (df n - 1). None (refused) with fewer than MIN_CLUSTERS clusters."""
    from scipy import stats
    diff = np.asarray(diff, np.float64)
    if cluster is not None:
        if len(np.unique(cluster)) < MIN_CLUSTERS:
            return None
        _, inv = np.unique(np.asarray(cluster), return_inverse=True)
        m = np.bincount(inv, weights=diff) / np.bincount(inv)
    else:
        m = diff
    G = len(m)
    if G < 2:
        return dict(t=0.0, df=max(G - 1, 0), p=0.5, clusters=G)
    se = float(np.std(m, ddof=1)) / math.sqrt(G)
    t = float(m.mean() / se) if se > 0 else 0.0
    return dict(t=t, df=G - 1, p=float(stats.t.sf(t, G - 1)), clusters=G)


def normal_p(z: float) -> float:
    """The one-sided normal p of a z (optics_min_z 3: 0.00135)."""
    return 0.5 * math.erfc(float(z) / math.sqrt(2))


def heldout_gain(d: Particles, stages, applied=None, cluster=None, log=print, **fit_kw) -> dict | None:
    """Whether a fit of these stages is real: two-fold cross-fit by half set. The optics are fitted on the particles of
    one half set alone (against their half map: refine_optics with fit_kw) and scored on the other half set's
    particles, which the fit has not seen, each against its own half map (which contains it: if anything a bias
    against applying optics, never for); then the other way round. Per held-out
    particle the paired difference score(applied fit) - score(no optics) (Particles.scores); applied(fit) -> the fit
    as it would be applied (the terms a job corrects; default the fit itself). A fit to noise scores worse on held-out
    particles (it moves the model away from what it fits), a real aberration better. cluster (d.N,): micrograph per
    particle, for the standard error (clustered_z); z None (refused, "too few micrographs for a clustered test") with
    fewer than MIN_CLUSTERS micrographs. None when a half set has < 50 particles."""
    applied = applied or (lambda f: f)
    folds = [torch.nonzero(d.half.cpu() == h).squeeze(1) for h in (0, 1)]
    if min(len(f) for f in folds) < 50:
        return None
    t0 = time.time()
    subs = [d.subset(f) for f in folds]
    fits = [refine_optics(s_, stages, log=lambda *a: None, **fit_kw) for s_ in subs]
    diff = np.zeros(d.N)
    base = np.zeros(d.N)
    fold_gain = []
    for h in (0, 1):
        ev, f = subs[1 - h], applied(fits[h])
        s0, s1 = ev.scores(None).numpy(), ev.scores(f).numpy()
        rows = folds[1 - h].numpy()
        diff[rows], base[rows] = s1 - s0, s0
        fold_gain.append(round(float((s1 - s0).mean() / max(s0.mean(), 1e-30) * 100), 4))
    z = clustered_z(diff, cluster)
    tt = clustered_t(diff, cluster)
    n_mic = int(len(np.unique(cluster))) if cluster is not None else None
    out = dict(gain_pct=round(float(diff.mean() / max(base.mean(), 1e-30) * 100), 4), z=None if z is None else round(z, 2),
               t=None if tt is None else tt["t"], df=None if tt is None else tt["df"],
               p=None if tt is None else tt["p"], fold_gain_pct=fold_gain, improved_share=round(float((diff > 0).mean()), 4), particles=int(d.N),
               micrographs=n_mic, seconds=round(since(t0), 1))
    if z is None:
        out["refused"] = f"too few micrographs for a clustered test ({n_mic} < {MIN_CLUSTERS})"
    log(f"[optics] held out (fitted on one half set, scored on the other): fit {out['gain_pct']:+.4f}% "
        f"(halves {fold_gain[0]:+.4f}%, {fold_gain[1]:+.4f}%), "
        + (out["refused"] if z is None else
           f"z {z:+.2f} (t {tt['t']:+.2f} on {tt['df']} df, one-sided p {tt['p']:.2g}) over {n_mic or d.N} "
           f"{'micrographs' if cluster is not None else 'particles'}")
        + f" ({out['seconds']:.0f} s)")
    return out


def summary_line(fit: OpticsFit) -> str:
    bt = "; ".join(f"{x:+.3f}, {y:+.3f}" for x, y in fit.beam_tilt_mrad)
    bt = f"{bt} mrad" if fit.beam_tilt_mrad else "not measurable (Cs = 0: a beam tilt makes no coma)"
    tr = ", ".join(f"{t:.2f}" for t in fit.trefoil_rad)
    return (f"[optics] beam tilt {bt}, trefoil {tr} rad at {1 / fit.s_max:.2f} A; magnification anisotropy "
            f"{fit.anisotropy_pct:.3f}% (axis {fit.anisotropy_axis_deg:.0f} deg), scale {fit.scale_pct:+.3f}%; "
            f"Cs error {fit.cs_delta_mm:+.3f} mm, tetrafoil {math.hypot(fit.even[6], fit.even[7]):.2f} rad, score "
            f"{(fit.score.get(list(fit.score)[-1], 0) / max(fit.score.get('start', 1), 1e-30) - 1) * 100:+.3f}%")


def measure_all(d: Particles, fit: OpticsFit, nuisance: bool = True, log=print, free_odd=None,
                free_even=None) -> OpticsFit:
    """Every aberration measured for the report, whichever refine_optics fitted: a copy of fit with the stages it did
    not run (or ran for some families only: free_odd / free_even as given to it) measured whole (each one pass over the
    particles). fit itself, what is applied, stays as it is. The even phase is always measured from zero (the whole
    phase, also what the particles' CTF already carries)."""
    p = OpticsFit(**fit.to_json())
    done = {k.split("_", 1)[1] for k in fit.score if "_" in k}
    if "odd" not in done or not (free_odd is None or set(free_odd) >= set(ODD_FAMILIES)):
        p = fit_odd(d, p)
    if "even" not in done or not (free_even is None or set(free_even) >= set(EVEN_FAMILIES)):
        p = fit_even(d, p, nuisance=nuisance)
    if "mag" not in done:
        p = fit_mag(d, p)
    return describe(p, d.optics)


def _stage_gain(fit: OpticsFit, stage: str) -> float | None:
    """What a stage of refine_optics raised the particles' fit by (%; its first run), or None if it did not run."""
    keys = list(fit.score)
    for a, b in zip(keys, keys[1:]):
        if b.split("_", 1)[-1] == stage:
            return (fit.score[b] / max(fit.score[a], 1e-30) - 1) * 100
    return None


def _amps(c, odd: bool, first: int) -> dict:
    """{"n,m": amplitude} of the terms of order >= first of a coefficient vector (the higher-order report)."""
    out = {}
    idx = _index(odd_order(len(c)) if odd else even_order(len(c)), odd)
    for (n, m, t), v in zip(idx, c):
        if n >= first:
            k = f"{n},{m}"
            out[k] = math.hypot(out.get(k, 0.0), float(v))
    return {k: round(v, 3) for k, v in out.items()}


def aberration_report(d: Particles, measured: OpticsFit, applied: dict, fitted: OpticsFit | None = None) -> dict:
    """Each aberration in the units cryoSPARC's and RELION's global CTF refinements report it, as far as the same
    quantity exists: beam tilt in mrad per exposure group, trefoil, spherical aberration (Cs error in mm), 4th-order
    astigmatism, tetrafoil (rad at the band's edge, res_a, and the angle of its pattern) and the magnification
    matrix; with higher orders (odd_zernike 5, even_zernike 6) the amplitude of each (n, m) term beyond them. gain_pct:
    how much that family alone raises the fit of the particles to the maps, from the fits' statistics (no further
    pass): about 0 means the number is noise, whatever its size. applied: which terms the jobs downstream get (the
    caller's settings)."""
    r2 = lambda v, n=3: None if v is None else round(float(v), n)                    # noqa: E731
    ang = lambda x, y, n: round(float(np.degrees(math.atan2(y, x)) / n) % (360 / n), 1)       # noqa: E731
    groups = []
    z = getattr(d, "stat_odd", None)
    sd = gpu.exact_device(d.dev)                     # (float64: on the CPU for MPS, as the fits)
    n_o = len(measured.odd[0]) if measured.odd else 6
    B = gpu.exact(odd_terms(d.u, d.th, odd_order(n_o)))
    counts = torch.bincount(d.group, minlength=d.G).cpu().tolist()
    sh_m = torch.as_tensor(family_mask(n_o, True, ("shift",)).astype(np.float64), device=sd)
    for g, o in enumerate(measured.odd):
        c = torch.as_tensor(pad_coef(o, n_o), dtype=torch.float64, device=sd)
        gain = {}
        if z is not None and float(z[g].real.sum()) > 0:
            sh = c * sh_m
            v = lambda q: float((z[g] * torch.exp(-1j * (q @ B))).real.sum())         # noqa: E731
            v0 = v(sh)
            for name in ODD_FAMILIES:
                m = torch.as_tensor(family_mask(n_o, True, (name,)).astype(np.float64), device=sd)
                gain[name] = (v(sh + c * m) / max(v0, 1e-30) - 1) * 100
        bt = measured.beam_tilt_mrad[g] if measured.beam_tilt_mrad else (None, None)     # (Cs = 0: not measurable)
        groups.append(dict(group=g, particles=int(counts[g]), tilt_x_mrad=r2(bt[0]),
                           tilt_y_mrad=r2(bt[1]), tilt_gain_pct=r2(gain.get("tilt")),
                           trefoil_rad=r2(math.hypot(o[4], o[5])), trefoil_angle_deg=ang(o[4], o[5], 3),
                           trefoil_gain_pct=r2(gain.get("trefoil")),
                           **({"higher": _amps(o, True, 5)} if len(o) > 6 else {})))
    e = measured.even
    gain = {}
    if getattr(d, "stat_even", None) is not None:
        R, S = d.stat_even
        E = gpu.exact(even_terms(d.u, d.th, even_order(len(e))))
        c = torch.as_tensor(e, dtype=torch.float64, device=sd)
        nsh = int(d.shell.max()) + 1
        shell = d.shell.to(sd)
        val = lambda q: float(_even_value(q @ E, R, S, shell, nsh))                 # noqa: E731
        q0 = c * torch.as_tensor(family_mask(len(e), False, ("defocus",)).astype(np.float64), device=sd)
        v0 = val(q0)
        for name in EVEN_FAMILIES:
            m = torch.as_tensor(family_mask(len(e), False, (name,)).astype(np.float64), device=sd)
            gain[name] = (val(q0 + c * m) / max(v0, 1e-30) - 1) * 100
    src = fitted if fitted is not None else measured
    return dict(res_a=round(1 / measured.s_max, 2), n_particles=int(measured.n_particles), applied=dict(applied),
                odd_order=odd_order(n_o), even_order=even_order(len(e)), groups=groups,
                spherical=dict(cs_error_mm=r2(measured.cs_delta_mm), rad=r2(abs(e[3])), gain_pct=r2(gain.get("spherical"))),
                astig4=dict(rad=r2(math.hypot(e[4], e[5])), angle_deg=ang(e[4], e[5], 2), gain_pct=r2(gain.get("astig4"))),
                tetrafoil=dict(rad=r2(math.hypot(e[6], e[7])), angle_deg=ang(e[6], e[7], 4), gain_pct=r2(gain.get("tetrafoil"))),
                **({"even_higher": _amps(e, False, 6)} if len(e) > 8 else {}),
                magnification=dict(matrix=[[round(float(x), 5) for x in row] for row in measured.mag],
                                   anisotropy_pct=r2(measured.anisotropy_pct), axis_deg=round(measured.anisotropy_axis_deg, 1),
                                   scale_pct=r2(measured.scale_pct), gain_pct=r2(_stage_gain(src, "mag"))))


def phase_maps(d: Particles, measured: OpticsFit, n: int = 40) -> dict:
    """The phases behind the numbers, as RELION's and cryoSPARC's refinements plot them: over the detector frequency
    plane (2n + 1 cells a side; rows ky, columns kx; NaN: outside the band), the measured odd phase of the largest
    exposure group (the shift terms taken out) and even phase beside what the fitted coefficients give."""
    sd = gpu.exact_device(d.dev)                     # (float64: on the CPU for MPS, where the fits left their statistics)
    kx, ky, u, th = gpu.exact(d.kx), gpu.exact(d.ky), gpu.exact(d.u), gpu.exact(d.th)
    kmax = float(torch.sqrt(kx ** 2 + ky ** 2).max())
    side = 2 * n + 1
    ix = torch.round(kx / kmax * n).long() + n
    iy = torch.round(ky / kmax * n).long() + n
    cell = iy * side + ix
    cell_f = (2 * n - iy) * side + (2 * n - ix)                  # the Friedel mate's cell
    g = int(torch.bincount(d.group, minlength=d.G).argmax())
    z = d.stat_odd[g] * torch.exp(-1j * (torch.as_tensor(measured.odd[g][:2], dtype=torch.float64, device=sd)
                                         @ gpu.exact(odd_terms(d.u, d.th))[:2]))
    Z = torch.zeros(side * side, dtype=torch.complex128, device=sd)
    Z.index_add_(0, cell, z)
    Z.index_add_(0, cell_f, z.conj())
    Rs = torch.zeros((2, side * side), dtype=torch.float64, device=sd)
    Ss = torch.zeros((3, side * side), dtype=torch.float64, device=sd)
    R, S = d.stat_even
    for c_ in (cell, cell_f):
        for i in range(2):
            Rs[i].index_add_(0, c_, R[i])
        for i in range(3):
            Ss[i].index_add_(0, c_, S[i])
    det = Ss[0] * Ss[2] - Ss[1] ** 2
    a = (Ss[2] * Rs[0] - Ss[1] * Rs[1]) / det.clamp_min(1e-30)
    b = (Ss[0] * Rs[1] - Ss[1] * Rs[0]) / det.clamp_min(1e-30)
    used = torch.zeros(side * side, dtype=torch.bool, device=sd)
    used[cell] = True
    used[cell_f] = True
    used = used.reshape(side, side)
    yy, xx = torch.meshgrid(torch.arange(-n, n + 1.0, device=sd, dtype=torch.float32),
                            torch.arange(-n, n + 1.0, device=sd, dtype=torch.float32), indexing="ij")
    uu, tt = torch.sqrt(xx ** 2 + yy ** 2) / n, torch.atan2(yy, xx)
    cut = lambda m: torch.where(used, m.float(), torch.tensor(float("nan"), device=sd)).cpu().numpy()       # noqa: E731
    return dict(odd=cut(torch.angle(Z).reshape(side, side)), odd_fit=cut(measured.odd_phase(uu, tt, g)),
                even=cut(torch.atan2(b, a).reshape(side, side)), even_fit=cut(measured.even_phase(uu, tt, physical=False)),
                group=g, s_max=measured.s_max)


def fit_optics(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, half: torch.Tensor, vols, res_hi_a: float,
               res_lo_a: float = 10.0, n_max: int = 4000, fit_mag: bool = True, fit_odd: bool = True,
               fit_even: bool = True, iters: int = 100, log=print, group=None, ctf_at_mag: bool = True) -> OpticsFit:
    """The staged fit on up to n_max particles (indices idx into clf, poses A (n, 3, 3), model shifts t (n, 2) A,
    halves 0/1, exposure groups) against Volumes vols[0], vols[1] (half maps; their box sets the band), frequencies
    res_lo_a .. res_hi_a; the CTF at M k (this function's model from the start; CtfRefine's is at k). Returns the fit with .odd as the 4 coma / trefoil terms of the first group and .even as the 5
    u^4 terms (the older layout) besides the full OpticsFit fields."""
    dev = clf.dev
    b = vols[0].b
    g_ = torch.Generator().manual_seed(0)
    sel = torch.randperm(len(idx), generator=g_)[:n_max]
    fy = torch.fft.fftfreq(b, d=1.0 / b, device=dev)
    fx = torch.arange(b // 2 + 1, device=dev, dtype=torch.float32)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= clf.box_a / res_lo_a) & (kr <= clf.box_a / res_hi_a)
    rows = idx[sel]
    grp = torch.zeros(len(rows), dtype=torch.long) if group is None else torch.as_tensor(group)[sel]
    d = Particles(lambda r: clf._fetch(rows[r.cpu()], dev, b), A[sel], t[sel], torch.as_tensor(half)[sel],
                  clf.ctf_p[rows], grp, vols, band, clf.box_a, clf.optics, ctf_at_mag=ctf_at_mag)
    stages = [s for s, on in (("odd", fit_odd), ("even", fit_even), ("mag", fit_mag)) if on]
    if fit_odd and len(stages) > 1:
        stages.append("odd")
    fit = refine_optics(d, stages, log, even_nuisance=False)       # the older layout: u^4 terms only
    out = OpticsFit(**fit.to_json())
    out.odd, out.even = fit.odd[0][2:], fit.even[3:]
    return out


# --------------------------------------------------------------------------------------------- corrections
def transform_defocus(du, dv, ang_deg, M):
    """Defocus U, V (A) and angle (deg) of a CTF seen at M^-1 k instead of k (the image resampled by correct_images):
    the defocus quadratic form D (s' D s = df(theta) s^2) becomes M^-T D M^-1. Arrays of any shape; the Cs term's
    (|M^-1 s|^4 vs |s|^4, < 1 % for magnification errors < 0.25 %) change is left out."""
    du, dv, a = (np.asarray(v, np.float64) for v in (du, dv, np.radians(ang_deg)))
    m, h = 0.5 * (du + dv), 0.5 * (du - dv)
    D = np.stack([np.stack([m + h * np.cos(2 * a), h * np.sin(2 * a)], -1),
                  np.stack([h * np.sin(2 * a), m - h * np.cos(2 * a)], -1)], -2)
    Mi = np.linalg.inv(np.asarray(M, np.float64))
    return _from_form(Mi.T @ D @ Mi, du, dv, a)


def _from_form(D2, du, dv, a):
    """(U, V, angle deg) of defocus quadratic forms D2, U along the direction nearest the original angle a (rad)."""
    ev, vec = np.linalg.eigh(D2)                                   # ascending
    a1 = np.arctan2(vec[..., 1, 1], vec[..., 0, 1])                 # direction of the larger eigenvalue
    a0 = np.arctan2(vec[..., 1, 0], vec[..., 0, 0])
    big = du >= dv                                                  # keep U the value along the original angle
    du2 = np.where(big, ev[..., 1], ev[..., 0])
    dv2 = np.where(big, ev[..., 0], ev[..., 1])
    a2 = np.where(big, a1, a0)
    a2 = np.where(np.abs(du2 - dv2) < 1e-6, a, a2)                  # no astigmatism: the angle is arbitrary (a round
                                                                    # CTF is astigmatic after an anisotropic M: a1)
    d = (a2 - a + np.pi / 2) % np.pi - np.pi / 2                     # the same direction mod 180 deg, near the old angle
    return du2, dv2, np.degrees(a + d)


def correct_images(img: torch.Tensor, fit: OpticsFit, box_a: float, group=None, odd: bool = True, mag: bool = True,
                   order: int = 6) -> torch.Tensor:
    """Images (n, B, B) (centre at B/2) with the fitted odd phase taken out and resampled so that the projection is
    at k (not M k): Y(k) = X'(M^-1 k), X' = X exp(-i phi_odd). The resampled spectrum is the exact transform of the
    box at the moved frequencies, summed as a Taylor series in the image's moments about the grid frequency q0 nearest
    q = M^-1 k: X(q0 + d) = sum_n (-2 pi i / B)^n / n! sum_{a+b=n} C(n, a) d_x^a d_y^b FT[x^a y^b f](q0) (x, y from the
    box centre), |d| <= 0.5 px. While (M^-1 - I) k < 0.5 px everywhere (a 0.3 % magnification error) q0 = k and order 6
    is exact to ~1e-4 inside the particle; a larger magnification (a RELION star's, ImportParticles) uses order >= 8.
    Frequencies q beyond the box's band are 0."""
    apply = _image_correction(fit, box_a, img.shape[1], img.device, odd, mag, order)
    return apply(img, group)


def _image_correction(
    fit: OpticsFit, box_a: float, B: int, dev: torch.device, odd: bool = True, mag: bool = True, order: int = 6,
    *, reuse: bool = False,
) -> Callable:
    """Prepare an optical correction for one fixed fit, pixel grid and device.

    A single use generates Taylor weights lazily. A polishing worker can
    retain the weights across batches and capture the application on CUDA.
    """
    fy = torch.fft.fftfreq(B, d=1.0 / B, device=dev)
    fx = torch.arange(B // 2 + 1, device=dev, dtype=torch.float32)
    kx, ky = fx[None, :].expand(B, -1), fy[:, None].expand(-1, B // 2 + 1)
    ph = None
    if odd:
        s = torch.sqrt(kx * kx + ky * ky) / box_a
        u, th = s / fit.s_max, torch.atan2(ky, kx)
        G = len(fit.odd)
        ph = torch.stack([fit.odd_phase(u, th, q, applied=True) for q in range(G)])          # (G, B, bh)
    Mi = np.linalg.inv(np.asarray(fit.mag, np.float64))
    magnify = mag and np.abs(Mi - np.eye(2)).max() > 1e-7
    if magnify:
        Mt = torch.as_tensor(Mi, dtype=torch.float32, device=dev)
        qx, qy = Mt[0, 0] * kx + Mt[0, 1] * ky, Mt[1, 0] * kx + Mt[1, 1] * ky                 # M^-1 k, cycles / box
        # expanded about the nearest grid frequency q0 (d = q - q0, |d| <= 0.5 px per axis), not about k: the same as
        # expanding about k while (M^-1 - I) k < 0.5 px (CtfRefine's fits), and still exact for a larger magnification
        # (a RELION star's: 5 % at box 128 moves Nyquist by 3 px, where a series about k diverges)
        q0x, q0y = torch.round(qx), torch.round(qy)
        dx, dy = qx - q0x, qy - q0y
        moved = bool((q0x != kx).any() or (q0y != ky).any())
        if moved:
            order = max(order, 8)                     # |2 pi d x| up to ~2.2 at the box corners
        neg = q0x < 0                                 # the half spectrum: X(-q) = conj X(q) (real images and moments)
        gx = torch.where(neg, -q0x, q0x).long()
        gy = torch.where(neg, -q0y, q0y).long()
        inside = (gx <= B // 2) & (gy.abs() <= B // 2)
        flat = ((gy % B) * (B // 2 + 1) + gx.clamp(max=B // 2)).reshape(-1)
        # the spectra carry the box centre's phase (-1)^(kx + ky) of their own grid point: the output's is k's, not q0's
        sign = 1.0 - 2.0 * ((kx - q0x + ky - q0y).abs().round() % 2)

        r = torch.arange(B, device=dev, dtype=torch.float32) - B // 2
        xs, ys = r[None, :] / B, r[:, None] / B                                              # box units
        neg_i = torch.nonzero(neg.reshape(-1)).squeeze(1) if moved and not reuse else None
        sign = inside * sign
        ws = sign.to(torch.complex64) if moved else None
        powers = range(order + 1)
        xp, yp = [xs ** a for a in powers], [ys ** a for a in powers]

        def moments(n: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
            # Keep the two power tables within one batch spectrum for a single use.
            cache = 0 < order < n and gpu.uses_cuda(dev)
            if cache:
                dxp, dyp = [dx ** a for a in powers], [dy ** a for a in powers]
            for o in range(1, order + 1):
                for a in range(o + 1):
                    b = o - a
                    coef = (-TWO_PI * 1j) ** o / (math.factorial(a) * math.factorial(b))
                    w = coef * dxp[a] * dyp[b] if cache else coef * (dx ** a) * (dy ** b)
                    yield xp[a], yp[b], w * ws if moved else w.to(torch.complex64)

        if moved and reuse:
            from . import splat
        prepared = tuple(moments(0)) if reuse else None

    def apply(img: torch.Tensor, group: torch.Tensor | np.ndarray) -> torch.Tensor:
        n = len(img)
        X = torch.fft.rfft2(img.float(), norm="forward")
        if ph is not None:
            g = torch.zeros(n, dtype=torch.long, device=dev) if group is None else torch.as_tensor(group, device=dev).long()
            X = X * torch.exp(-1j * ph[g])
        if not magnify:
            return torch.fft.irfft2(X, s=(B, B), norm="forward")
        f = torch.fft.irfft2(X, s=(B, B), norm="forward")
        if moved:
            v = X.reshape(n, -1)[:, flat].reshape(n, B, B // 2 + 1)
            Y = torch.where(neg, v.conj(), v) * sign
            del v
        else:
            Y = X.clone() if X.requires_grad else X
        del X
        terms = prepared if reuse else moments(n)
        for x, y, weight in terms:
            mom = torch.fft.rfft2(f * (x * y), norm="forward")
            if moved and reuse:
                splat.add_moment(mom, flat, neg, weight, Y)
            elif moved:
                v = mom.reshape(n, -1).index_select(1, flat)
                if len(neg_i):
                    v[:, neg_i] = v[:, neg_i].conj()
                Y.addcmul_(v.reshape_as(Y), weight)
                del v
            else:
                Y.addcmul_(mom, weight)
            del mom
        return torch.fft.irfft2(Y, s=(B, B), norm="forward")

    return apply


def compose(fits: list, groups: list) -> tuple[OpticsFit, np.ndarray]:
    """One correction equal to correct_images with fits[0], then fits[1], ... (a CtfRefine of particles that an earlier
    CtfRefine had corrected, or of Polish sums made from them): (fit, per-particle group index into its odd list).
    groups[i] (N,): each particle's group index into fits[i].odd. Images corrected by fit_1 then fit_2 are
    X2(k) = X0(M1^-1 M2^-1 k) exp(-i phi1(M1^-1 M2^-1 k) - i phi2(M2^-1 k)), i.e. one correction with M = M2 M1 and
    odd phase phi(k) = phi1(k) + phi2(M1 k). phi2(M1 k) is again a sum of the applied odd terms (homogeneous odd
    polynomials stay homogeneous of the same order under a linear map, and the basis of each order spans them), so the
    composition is exact: fitted by least squares on a polar grid, at the last fit's s_max, at the highest odd order
    of the fits. Even phases are not corrected in the images: the last fit's. The defocus of the corrected images goes
    back to the detector's frame with transform_defocus(..., inv(fit.mag))."""
    fits = list(fits)
    if len(fits) == 1:
        return fits[0], np.asarray(groups[0], np.int64)
    s_max = float(fits[-1].s_max)
    sx, sy = _polar(s_max, 12, 36)                                                # 1/A
    n_c = max(max((len(_odd_np(o)) for o in f.odd), default=6) for f in fits)
    B0 = basis_np(sx, sy, s_max, odd_order(n_c), True)
    combos, gidx = np.unique(np.stack([np.asarray(g, np.int64) for g in groups], 1), axis=0, return_inverse=True)
    odd = []
    for cmb in combos:
        ph = np.zeros(len(sx))
        M = np.eye(2)                                                # M_{i-1} ... M_1
        for f, g in zip(fits, cmb):
            c = _odd_np(f.odd[int(g)])                 # (the older 4-term layout: _odd6)
            c = c * ~family_mask(len(c), True, ("shift",))            # (the shift terms are not applied)
            q = M @ np.stack([sx, sy])                               # phi_i at M_{<i} k, in fit i's own u
            ph += basis_np(q[0], q[1], float(f.s_max), odd_order(len(c)), True) @ c
            M = np.asarray(f.mag, np.float64) @ M
        odd.append(np.linalg.lstsq(B0, ph, rcond=None)[0].tolist())
    M = np.eye(2)
    for f in fits:
        M = np.asarray(f.mag, np.float64) @ M
    out = OpticsFit(mag=M.tolist(), odd=odd, even=list(fits[-1].even), s_max=s_max, groups=list(range(len(odd))),
                    n_particles=int(len(gidx)))
    return out, np.asarray(gidx, np.int64).reshape(-1)


def inverse(fit: OpticsFit) -> OpticsFit:
    """The correction that undoes fit's (correct_images with fit, then with inverse(fit), gives the images back): the
    images corrected by fit are Y(k) = X(M^-1 k) exp(-i phi(M^-1 k)), so X(k) = Y(M k) exp(i phi(k)) - a correction
    with magnification M^-1 and odd phase -phi(M^-1 q) (refitted in the basis: exact, see compose). Used to take a reset
    family (reset_*) out of images that carry it in their stacks (polish.pending_optics)."""
    Mi = np.linalg.inv(np.asarray(fit.mag, np.float64))
    sx, sy = _polar(float(fit.s_max), 12, 36)
    odd = []
    for o in fit.odd:
        c = _odd_np(o)
        c = c * ~family_mask(len(c), True, ("shift",))
        N = odd_order(len(c))
        q = Mi @ np.stack([sx, sy])
        odd.append(np.linalg.lstsq(basis_np(sx, sy, fit.s_max, N, True),
                                   -(basis_np(q[0], q[1], fit.s_max, N, True) @ c), rcond=None)[0].tolist())
    return OpticsFit(mag=Mi.tolist(), odd=odd, even=list(fit.even), s_max=float(fit.s_max), groups=list(fit.groups),
                     n_particles=fit.n_particles)


# --------------------------------------------------------------------------------------------- exposure groups
def _movie_sidecars(path: str, *, plate=False):
    """SerialEM and EPU sidecars, including compressed stacks and separate fraction files."""
    base = os.path.splitext(path)[0]
    if base.endswith((".mrc", ".tif", ".tiff")):
        base = os.path.splitext(base)[0]
    # The phase reader also recognises lower-case EER. Preserve the original
    # beam-shift lookup, since a new sidecar there changes exposure grouping.
    stems = dict.fromkeys((base, re.sub(r"_(fractions|eer)$", "", base, flags=re.I)) if plate else
                          (base, re.sub(r"_[Ff]ractions$", "", base), re.sub(r"_EER$", "", base)))
    return (path + ".mdoc", base + ".mdoc"), [s + ".xml" for s in stems]


# Only acquisition states indicate use. Never infer a plate from a name, position,
# free text or a setting that merely enables the hardware.
_PLATE_FIELDS = {"phaseplate", "phaseplateused", "phaseplateinserted", "phaseplateisinserted",
                 "phaseplateactive", "phaseplateisactive", "phaseplatestate", "phaseplatestatus"}


def _plate_xml(root):
    """EPU fields, including namespaces, structured PhasePlate and Key/Value entries."""
    local = lambda name: name.rsplit("}", 1)[-1].lower()
    for node in root.iter():
        tag = local(node.tag)
        attrs = [(local(k), v) for k, v in node.attrib.items()]
        children = [(local(c.tag), c.text) for c in node]
        if tag == "phaseplate":
            # A container may also carry a plate name as text.
            if not (attrs or children) or (node.text or "").strip().lower() not in ("", "volta"):
                yield tag, node.text
            for k, v in attrs + children:
                yield tag + k, v
        else:
            yield tag, node.text
        yield from attrs
        keys = [v for k, v in children if k == "key"]
        values = [v for k, v in children if k == "value"]
        if len(keys) == len(values) == 1 and keys[0]:
            yield keys[0].strip().lower(), values[0]


def _plate_table(filename, movie) -> float | None:
    """A movie-specific RELION or cryoSPARC sidecar. Never borrow a neighbouring row. None: the file states no phase
    for this movie (no phase column, or no row of it) - no vote, as an .mdoc / .xml without a plate field."""
    from .sources import cs_path
    if filename.endswith(".star"):
        from .star import read_star
        tables = [t for t in read_star(filename).values() if "rlnPhaseShift" in t]
        if not tables:
            return None
        if len(tables) != 1 or tables[0].attrs.get("malformed_rows"):
            return 0.
        table = tables[0]
        column, names, fields = "rlnPhaseShift", ("rlnMicrographMovieName", "rlnMicrographName"), table.columns
    else:
        table = np.lib.format.open_memmap(filename, mode="r")
        if table.ndim == 1 and "ctf/phase_shift_rad" not in (table.dtype.names or ()):
            return None
        if table.ndim != 1 or table["ctf/phase_shift_rad"].dtype.kind not in "fiu":
            return 0.
        column, names, fields = "ctf/phase_shift_rad", ("movie_blob/path", "micrograph_blob/path"), table.dtype.names
    name = next((k for k in names if k in fields), None)
    values = table[column]
    if name:
        values = [v for n, v in zip(table[name], values)
                  if os.path.basename(cs_path(n).replace("\\", "/")) == os.path.basename(movie)]
        if not len(values):
            return None
    if len(values) != 1:
        return 0.
    value = float(next(iter(values)))
    return value if column == "rlnPhaseShift" else math.degrees(value)


def phase_plate_metadata(path: str) -> tuple[bool, str | None]:
    """The per-movie decision and its sources. All recognised states must agree."""
    return _plate_state(path)[:2]


def stated_plate_phase(path: str) -> float | None:
    """The phase shift (deg) a RELION or cryoSPARC table beside the movie states for it when the sidecars agree on a
    plate, else None (an .mdoc or .xml states no value)."""
    on, _, phase = _plate_state(path)
    return phase if on else None


def stated_branch(fitted_deg: float, stated_deg: float | None) -> float:
    """A phase fitted in 0 - 180 deg on the branch the sidecar's value is on. The power repeats every 180 deg and the
    signed CTF changes sign (sin(chi + phase + 180) = -sin(chi + phase)): a table stating 230 deg is the same power as
    50 deg with the opposite CTF, so a fit of 50 is written as 230. A statement in 0 - 180 deg (or none) keeps the fit."""
    if fitted_deg is None or stated_deg is None or not math.isfinite(stated_deg):
        return fitted_deg
    return float(fitted_deg) + 180.0 if 180.0 < stated_deg % 360.0 < 360.0 else float(fitted_deg)


def _plate_state(path: str) -> tuple[bool, str | None, float | None]:
    import xml.etree.ElementTree as ET
    from . import pathmap
    path = pathmap.native(path)
    mdocs, xmls = _movie_sidecars(path, plate=True)
    bases = (path, os.path.splitext(path)[0])
    sources = {"serialem_mdoc": mdocs, "epu_xml": xmls,
               "relion_star": [p + ".star" for p in bases], "cryosparc_cs": [p + ".cs" for p in bases]}
    votes, phase, silent = [], None, set()
    for source, files in sources.items():
        for filename in files:
            if not os.path.isfile(filename):
                continue
            try:
                if source == "serialem_mdoc":
                    with open(filename, encoding="utf-8-sig") as f:
                        fields = [(k.strip().lower(), v) for k, _, v in (line.partition("=") for line in f)]
                elif source == "epu_xml":
                    fields = _plate_xml(ET.parse(filename).getroot())
                else:
                    value = _plate_table(filename, path)
                    if value is None:                # (no phase stated for this movie: a "no" as always, but one
                        silent.add(len(votes))       # that does not veto a plate another file states)
                        votes.append((source, False))
                        continue
                    # Compare in degrees, allowing float32 radian conversion.
                    positive = math.isfinite(value) and value > 0
                    votes.append((source, positive and (phase is None or math.isclose(value, phase, rel_tol=1e-6))))
                    if positive:
                        phase = value
                    continue
                for key, raw in fields:
                    if key not in _PLATE_FIELDS and key != "phaseplateenabled":
                        continue
                    word = (raw or "").strip().lower()
                    yes = word in ("true", "yes", "on", "inserted", "active", "in") or bool(
                        re.fullmatch(r"1(?:\.0+)?(?:e[+-]?0+)?", word))
                    if key != "phaseplateenabled" or not yes:
                        votes.append((source, yes))
            except (ET.ParseError, OSError, EOFError, TypeError, ValueError, LookupError, OverflowError):
                votes.append((source, False))
    if not votes:
        return False, None, None
    loud = [v for i, v in enumerate(votes) if i not in silent]
    if loud and {v for _, v in loud} == {True} and len(loud) < len(votes):
        return True, ", ".join(dict.fromkeys(s for s, _ in loud)), phase
    states = {v for _, v in votes}
    origin = ", ".join(dict.fromkeys(s for s, _ in votes))
    return states == {True}, ("conflict: " if len(states) > 1 else "") + origin, phase


def movie_phase_plate(path: str) -> bool:
    """True only when the recognised acquisition fields agree on plate use."""
    return phase_plate_metadata(path)[0]


def beam_shift(path: str):
    """Beam / image shift (x, y) of a movie from its acquisition metadata, or None: EPU's <movie stem>.xml (BeamShift
    _x / _y; the .xml beside the movie, with or without the _fractions / _Fractions suffix), SerialEM's
    <movie>.mdoc (ImageShift = x y)."""
    cands, xmls = _movie_sidecars(path)
    for c in cands:
        if os.path.isfile(c):
            with open(c, errors="replace", encoding="utf-8") as f:
                m = re.search(r"^\s*ImageShift\s*=\s*([-\d.eE+]+)\s+([-\d.eE+]+)", f.read(), re.M)
            if m:
                return float(m.group(1)), float(m.group(2))
    for c in xmls:
        if os.path.isfile(c):
            with open(c, errors="replace", encoding="utf-8") as f:
                t = f.read()
            m = re.search(r"BeamShift.*?<[^>]*_x>\s*([-\d.eE+]+)\s*<.*?<[^>]*_y>\s*([-\d.eE+]+)\s*<", t, re.S)
            if m:
                return float(m.group(1)), float(m.group(2))
    return None


def assign_exposure_groups(paths, n_groups: int = 0, seed: int = 0) -> np.ndarray:
    """Exposure group (0..G-1) per movie from the beam shifts in its metadata (beam_shift), by k-means. n_groups 0:
    the smallest k whose clusters are tight (rms within clusters < 10 % of the spread of the shifts) - one group per
    beam-shift position of a multi-shot pattern; movies without metadata, or no spread: one group."""
    sh = [beam_shift(p) for p in paths]
    ok = np.array([s is not None for s in sh])
    out = np.zeros(len(paths), np.int64)
    if ok.sum() < 2:
        return out
    X = np.array([s for s in sh if s is not None], np.float64)
    spread = float(np.sqrt(((X - X.mean(0)) ** 2).sum(1).mean()))
    if spread <= 1e-9:
        return out
    rng = np.random.default_rng(seed)

    def kmeans(k):
        c = X[rng.choice(len(X), k, replace=False)]
        for _ in range(100):
            lab = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            c2 = np.array([X[lab == q].mean(0) if (lab == q).any() else c[q] for q in range(k)])
            if np.allclose(c2, c):
                break
            c = c2
        return lab, float(np.sqrt(((X - c[lab]) ** 2).sum(1).mean()))

    if n_groups:
        best = min((kmeans(n_groups) for _ in range(5)), key=lambda r: r[1])[0]
    else:
        best = None
        for k in range(1, min(len(X), 50) + 1):
            lab, rms = min((kmeans(k) for _ in range(5)), key=lambda r: r[1])
            if rms < 0.1 * spread:
                best = lab
                break
        best = best if best is not None else np.zeros(len(X), np.int64)
    _, best = np.unique(best, return_inverse=True)
    out[ok] = best
    out[~ok] = 0
    return out

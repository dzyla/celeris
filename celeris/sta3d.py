# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Subtomogram averaging in 3D: the search grid of one round, missing-wedge-constrained alignment of each
subtomogram against a reference, and wedge-weighted averaging (Castano-Diez et al. 2012; the score is Roseman 2003's
locally normalised correlation). The SubtomoRefine job (sta3d_job.py) runs rounds and iterations of these.

Frames and signs. A subtomogram is a cube cut from the tomogram without turning it, so its axes are the tomogram's
(arrays (z, y, x), centre voxel c = box // 2). Pose M (3, 3, acting on x y z vectors; dynamo_io.dynamo_matrix) maps the
reference frame to the particle: a reference point r sits at box point c + t + M r, where t (px, x y z) is the
particle's centre offset from c - the same meaning as SubvolSet.shift0() / apix. So

    particle(x) = ref(M^T (x - c - t))        rotate(ref, M) (tomo_pick.rotate: out(X) = vol(M^T X)) is the
                                               reference as it appears in the particle's box, centred at c.

Wedges. A particle's own sampling W_i lives in the tomogram frame = its box frame: subvolumes.wedge_mask(w, box, None).
The alignment filters the reference turned onto the particle, rotate(ref, M), by that mask. The average turns each
particle back into the reference frame, ref_est(r) = particle(c + t + M r); its spectrum at reference frequency k is
the particle's at M k, so its sampling there is W_i(M k) = subvolumes.wedge_mask(w, box, M) (`wedge_masks` here: the
same rule batched over many poses).

Search grid (`search_grid`, `Round.level`; Dynamo's dynamo_angleincrement2list): rotations R relative to the current
pose, tried as M R (R acts in the reference frame first). The reference z axis turned by R (R e_z) lies in a cone
around e_z of APERTURE cone_range (half angle cone_range / 2; Dynamo's (30, 10) list has tilts 0 and 10 only, checked
with Dynamo 1.1.591): rings of tilt 0, s, 2 s, ... <= cone_range / 2, each ring's azimuths at most s apart along the
ring (ceil(360 sin(tilt) / s) of them; Dynamo's rings are a little sparser - 6 at tilt 10, s 10 - so this grid has a
few more axes). The cone rotation of axis (tilt, phi) is the shortest one from e_z, Rz(phi) Ry(tilt) Rz(-phi) (Dynamo's
narot ~ -tdrot), then in-plane Rz(psi), psi = -range / 2 .. range / 2 in steps of inplane_sampling (the whole circle
without a repeat for a range >= 360). cone_flip adds every axis turned over (R Rx(180)), inplane_flip psi + 180 (both
at level 0 only). Level l > 0 (Dynamo's refine levels): range = refine_factor x the previous sampling, sampling halved,
centred on the previous level's best rotation for each particle; a range of 0 stays 0 (no search on that angle).

Score (`align`). For each particle, candidate rotation M and shift d, Dynamo's: the reference band-passed, turned by M
(trilinear, tomo_tm.rotate: a Triton kernel on a GPU), filtered by the particle's wedge W_i, then zero mean and unit
variance under the alignment mask turned with it, m_M(x) = mask(M^T x) (tomo_pick.normalise_in_mask's arithmetic, a
mask per candidate); the particle band-passed and filtered by W_i. The score is the local normalised correlation

    cc(d) = sum_x T'_M(x - d) S(x) / (N sigma_S(d)),   N = sum m,   sigma_S(d)^2 = <S^2>_m(. - d) - <S>_m(. - d)^2

for every d at once by FFTs (the template at shift d has its centre at c + d, so d is the particle's t). The template
(T - mu) m / sigma is never formed: the correlation of T m with S, less mu N <S>_m(d), over sigma (`_weigh`: mu and
sigma from two sums over T, the same numbers; tests compare with the direct formula). <S>_m and sigma_S are computed
once per particle when the mask is a function of the radius alone (`isotropic`: then m_M = m, not resampled), else per
candidate from the turned mask's spectrum. Shifts are limited by shift_limit_px around 0 (shift_modus 1), around the
start t0 (2), or not at all (0; Dynamo: "can produce artefacts"); the best integer shift gets a parabola per axis
(tomo_tm.refine_sites' rule, offsets within +-0.5 voxel) and is then put back on the limit's sphere if the parabola
crossed it. The sub-voxel peak's value is not interpolated: cc is the best integer shift's score.

Cost and memory. Candidates are (particle, rotation) pairs in chunks of whole particles x all their level's rotations
(one particle x a slice of rotations when one particle's rotations do not fit): per chunk one batched rotation and,
per candidate, two forward and one inverse FFT of b^3 (the wedge filter, the normalised template's spectrum); the
correlation is then transformed back only at the shifts the limit allows (`_inverse`: three batched matrix products
with inverse-DFT rows on a window of +-(limit + 1.5) voxels, never the b^3 map - with an anisotropic mask also the
local mean and mean square), and one flat arg-max per particle over its rotations and shifts. The particles' spectra
(and 1 / (N sigma_S)) are prepared once per block of particles. Chunk and block sizes come from engine.gpu_free
(tomo_tm.free_bytes: plus torch's cached free blocks), CPU_BUDGET on the CPU. Box 64, 1000 particles, cone 15 / 5,
in-plane 15 / 5, refine 2 (234 rotations each), shift limit 4 px, spherical mask, one RTX PRO 4000 Blackwell: 19.9 s
(19.9 ms per particle, 85 us per particle and rotation; 7.5 GB peak); the full inverse FFT of every correlation with
a masked arg-max over the box took 29.8 s. The average of those 1000: 0.4 s.

Average (`average`): per half set, sum_i F[ref_est_i] W_i(M_i k) / (sum_i W_i(M_i k) + eps) with eps = EPS_FRAC x the
mean of the denominator over the frequencies inside Nyquist (a Wiener-style constant relative to the weight: where
fewer particles measured k than average their sum is shrunk a little instead of being divided by a small count;
EPS_FRAC 0.02 keeps a frequency measured at the mean weight within 2 % of the plain ratio). Shift and rotation are
one trilinear interpolation (ref_est(r) = particle(c + t + M r)). Symmetry: only the user's `sym`
(abinitio.symmetry_ops; C1 = none) - each particle enters once per operator S as pose M S with its wedge W(M S k).

Multireference alignment (`align_multi`, `average_classes`, `match_halves`; Dynamo's nref with swap). With K
references each particle is aligned against every one from its current pose (the same round, band and mask: the
locally normalised scores of different references are on one scale) and takes the pose and class of the best score
(swap); without swap it is aligned against its own class's reference only. Each class is averaged from its particles
as above. The SubtomoRefine job keeps K references per half set, each half classified against its own: the class
labels of the two halves are then arbitrary, and `match_halves` pairs them (Hungarian assignment on the correlation of
the class differences - each class map minus the particle-weighted mean of its half's classes, in the alignment mask,
band-limited). Those correlations are also the classes' reproducibility (Class3D's half_reproducibility, here without
extra runs): a real difference between particles comes back in both halves, a split of one population by noise does
not.

CTF (`TiltCTF`, `CTF3D`, `ctf3d`; the job's ctf_model raw / flipped, default off = the wedge alone, the code above
unchanged). A tomogram reconstructed by weighted back-projection carries in each tilt's central slice that tilt's
image spectrum, i.e. the object's spectrum times the tilt's CTF. The model is RELION's 3D CTF (Bharat et al. 2015): in
the tomogram frame, at frequency q (Fourier voxels of the box),

    C_i(q) = sum_t L_t(q) c_t,i(A_t q) / max(1, sum_t L_t(q)),   L_t(q) = max(0, 1 - |(A_t q)_z|)

- each tilt t's slice (A_t: tomogram frame -> tilt image frame, row 2 its beam direction - tomo_io's RELION geometry; for
a Dynamo y-tilt range A_t = Ry(theta), whose beam (-sin theta, 0, cos theta) is the wedge's) with a linear kernel one
Fourier voxel thick, its value the 2D CTF of engine.ctf_2d's formula at the slice's in-plane frequency (A_t q)_xy (in
the tilt image's frame, so astigmatism angles are the tilt's own) at the particle's own defocus U, V = U_t + hand d,
V_t + hand d, d = [A_t X]_z (Å, X the particle's centre about the tomogram centre: tomo_extract's local defocus), times
the tilt's scale and Grant & Grigorieff dose weight at its pre-exposure (tomo_extract.dose_weight). Where slices
overlap (near the origin) their values are averaged, where none passes C = 0 (the missing wedge, implicit). Mode raw
(a tomogram not CTF-corrected): c = sin(chi), the first lobe positive (ctf_2d's sign; subtomograms cut with the
reference's contrast, Crop subtomograms' invert); flipped (each tilt phase-flipped before reconstruction): |sin(chi)|.

Alignment: the template is filtered by C_i in place of W_i (the particle by C_i's support, sum_t L_t > 0); the local
normalisation is unchanged. Average: per half set sum_i F[ref_est_i] C_i(M_i k) / (sum_i C_i(M_i k)^2 + eps), eps the
same EPS_FRAC rule on the denominator (a Wiener filter: frequencies near a CTF zero of most particles are shrunk, not
divided by a small number). C_i in the tomogram frame (alignment) is made per tomogram and cube of CTF_DEPTH_BIN_A of
the particles' centres (particles in one cube share it); in the average per particle copy at M_i S_j k (the slices'
normals turned by the pose: no interpolation).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from . import gpu
from .subvolumes import EDGE_EPS, Wedge, wedge_mask, wedge_normals

CPU_BUDGET = 1.0e9          # bytes a CPU alignment / average plans for per chunk (GPU: tomo_tm.free_bytes)
CAND_BYTES = 40             # bytes per voxel of one candidate in a chunk (rotated template, its spectrum, the
                            # filtered template and irfftn's copy of its input, the normalised template's spectrum
                            # times the particle's; grid_sample's coordinates on the CPU)
CAND_BYTES_ANISO = 64       # + the turned mask and its spectrum, the local mean / square products
WIN_BYTES = 32              # per b^2 w of the windowed inverse transform (complex, + einsum's permuted copies)
PART_BYTES = 16             # bytes per voxel of one prepared particle (spectrum; local mean and 1 / (N sigma), or
                            # the squares' spectrum)
COPY_BYTES = 48             # bytes per voxel of one particle copy in the average (volume, coordinates, spectrum, wedge)
PREP_BYTES = 40             # bytes per voxel of one particle while it is prepared (volume, spectra, local maps)
WRAP_FRAC = 0.01            # the mask's weight a search shift may carry across the box faces (all axes together)
MAX_CHUNK = 1024            # candidates per chunk at most
EPS_FRAC = 0.02             # the average's eps: this fraction of the mean wedge weight inside Nyquist
CTF_DEPTH_BIN_A = 50.0      # ctf: particles of one tomogram whose centres lie in one cube of this edge (Å) share their
                            # 3D CTF in the alignment (defocus error <= 43 Å: 0.05 rad of CTF phase at 8 Å, 300 kV)
CTF_PART_BYTES = 6          # ctf: + bytes per voxel of one prepared particle (its C, float32 on the half grid, and
                            # support, held twice: per depth-bin cube and per particle - CTF3D.tomo)
CTF_COPY_BYTES = 6          # ctf: + bytes per voxel of one copy in the average (its C(M k) float32 on the half grid,
                            # and ctf3d's C and support of the same copies while they are made - CTF3D.posed)
CTF_TMP_BYTES = 40          # ctf: bytes per half-grid voxel of one 3D CTF while it is made (slice coordinates, phase)


# ------------------------------------------------------------------------------------------------ the round
@dataclass
class Round:
    """One round of the refinement (parameter names as Dynamo's, Castano-Diez et al. 2012). Angles in degrees; ranges are full apertures."""
    cone_range: float = 360.0           # aperture of the cone of the reference z axis around its current direction
    cone_sampling: float = 15.0         # angular step in the cone
    inplane_range: float = 360.0        # range of the rotation about the (new) axis: -range / 2 .. range / 2
    inplane_sampling: float = 15.0      # step of the in-plane rotation
    cone_flip: bool = False             # also try every axis turned over (level 0)
    inplane_flip: bool = False          # also try every in-plane angle + 180 (level 0)
    refine: int = 2                     # finer levels after the first (each: range = refine_factor x sampling, step / 2)
    refine_factor: float = 2.0
    lowpass_a: float = 0.0              # Å; 0 = automatic from the FSC (the job's), in align: no low-pass
    highpass_a: float = 0.0             # Å; 0 = none
    shift_limit_px: float = 4.0         # shifts searched within this radius (px)
    shift_modus: int = 2                # 0 no limit, 1 from the box centre, 2 from the previous position
    separation_px: float = 0.0          # the job's: particles closer than this after alignment are dropped (0: none)
    iterations: int = 3                 # the job's: iterations of this round

    def check(self) -> "Round":
        if int(self.shift_modus) not in (0, 1, 2):
            raise ValueError(f"shift_modus {self.shift_modus}: 0 (no limit), 1 (from the box centre) or 2 (from the "
                             "previous position)")
        if self.cone_range < 0 or self.inplane_range < 0:
            raise ValueError("cone_range and inplane_range are apertures in degrees, >= 0")
        if self.cone_range > 0 and not self.cone_sampling > 0:
            raise ValueError(f"cone_sampling {self.cone_sampling}: a cone of {self.cone_range} deg needs a step > 0")
        if self.inplane_range > 0 and not self.inplane_sampling > 0:
            raise ValueError(f"inplane_sampling {self.inplane_sampling}: an in-plane range needs a step > 0")
        if int(self.refine) < 0 or (int(self.refine) > 0 and not self.refine_factor > 0):
            raise ValueError("refine >= 0 levels with refine_factor > 0")
        if self.shift_limit_px < 0 or self.lowpass_a < 0 or self.highpass_a < 0:
            raise ValueError("shift_limit_px, lowpass_a and highpass_a are >= 0")
        return self

    def level(self, level: int) -> "Round":
        """The round as searched at refinement level `level` (0 = as given): range = refine_factor x the previous
        level's sampling, sampling halved; a range of 0 stays 0; flips only at level 0."""
        r = replace(self)
        for _ in range(int(level)):
            if r.cone_range > 0:
                r.cone_range, r.cone_sampling = self.refine_factor * r.cone_sampling, r.cone_sampling / 2
            if r.inplane_range > 0:
                r.inplane_range, r.inplane_sampling = self.refine_factor * r.inplane_sampling, r.inplane_sampling / 2
            r.cone_flip = r.inplane_flip = False
        return r


def _rz(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def _ry(a):
    c, s = np.cos(a), np.sin(a)
    o, z = np.ones_like(a), np.zeros_like(a)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def cone_axes(cone_range: float, sampling: float) -> tuple[np.ndarray, np.ndarray]:
    """(tilt, phi) in radians of the axes in a cone of aperture cone_range around z (module docstring)."""
    half = min(float(cone_range) / 2, 180.0)
    if half <= 0:
        return np.zeros(1), np.zeros(1)
    s = float(sampling)
    tilts = np.arange(int(math.floor(half / s + 1e-9)) + 1) * s
    th, ph = [], []
    for t in tilts:
        n = 1 if (t < 1e-9 or abs(t - 180) < 1e-9) else max(1, int(math.ceil(360 * math.sin(math.radians(t)) / s - 1e-9)))
        th += [t] * n
        ph += list(360.0 * np.arange(n) / n)
    return np.radians(th), np.radians(ph)


def inplane_angles(inplane_range: float, sampling: float) -> np.ndarray:
    """In-plane angles (radians): -range / 2 .. range / 2 in steps (0 alone for range 0), the circle for >= 360."""
    r, s = float(inplane_range), float(sampling)
    if r <= 0:
        return np.zeros(1)
    if r >= 360:
        return np.radians(np.arange(int(math.ceil(360 / s - 1e-9))) * s)
    n = int(math.floor(r / 2 / s + 1e-9))
    return np.radians(np.arange(-n, n + 1) * s)


def search_grid(r: Round, level: int) -> np.ndarray:
    """Rotations (K, 3, 3) relative to the current pose (tried as M R) of round r's refinement level; the identity
    first. K == 1 when both ranges are 0."""
    lv = r.level(level).check()
    th, ph = cone_axes(lv.cone_range, lv.cone_sampling)
    cone = _rz(ph) @ _ry(th) @ _rz(-ph)                                    # shortest turn of e_z onto the axis
    psi = inplane_angles(lv.inplane_range, lv.inplane_sampling)
    psi = psi[np.argsort(np.abs(psi), kind="stable")]
    ip = _rz(psi)
    parts = [(cone[:, None] @ ip[None]).reshape(-1, 3, 3)]
    if lv.cone_flip:
        parts.append((cone[:, None] @ (np.diag([1.0, -1.0, -1.0]) @ ip)[None]).reshape(-1, 3, 3))  # Rx(180)
    R = np.concatenate(parts)
    if lv.inplane_flip:
        R = np.concatenate([R, R @ _rz(np.array([math.pi]))[0]])
    return R


# ------------------------------------------------------------------------------------------------ wedges
def _wedge_key(w: Wedge):
    nb = None if w.normals is None else np.asarray(w.normals, np.float64).tobytes()
    return (int(w.ftype), float(w.ymin), float(w.ymax), float(w.xmin), float(w.xmax), nb)


def _wedge_groups(wedges) -> tuple[np.ndarray, list]:
    """Per particle the index of its distinct wedge, and the distinct wedges."""
    keys, uniq, out = {}, [], np.empty(len(wedges), np.int64)
    for i, w in enumerate(wedges):
        k = _wedge_key(w)
        if k not in keys:
            keys[k] = len(uniq)
            uniq.append(w)
        out[i] = keys[k]
    return out, uniq


def wedge_masks(w: Wedge, box: int, M: torch.Tensor, dev="cpu") -> torch.Tensor:
    """subvolumes.wedge_mask(w, box, M_i, dev) for many poses M (B, 3, 3) at once: (B, box, box, box // 2 + 1) bool,
    the particle's sampling seen from the reference frame, W_tomogram(M k). The same rules: Dynamo ranges strictly
    between their extreme planes (subvolumes._range_mask, |k . n| <= EDGE_EPS |k| on a plane), a series' normals by
    dewedge.measured_from_dots with half a Fourier voxel's tolerance."""
    from .dewedge import _kvec, measured_from_dots
    b = int(box)
    h = b // 2 + 1
    Mn = (M.detach().cpu().double().numpy() if isinstance(M, torch.Tensor) else np.asarray(M, np.float64))
    Mn = Mn.reshape(-1, 3, 3)
    B = len(Mn)
    sets = wedge_normals(w)
    out = torch.zeros((B, b, b, h), dtype=torch.bool, device=dev)
    if sets is None:
        return out.fill_(True)
    if w.normals is not None:
        kv = _kvec((b, b, b), dev)                                          # cycles / voxel, (b, b, h, 3)
        T = len(sets[0])
        per = max(1, int(2.5e8 // (b * b * h * T * 4)))
        for i0 in range(0, B, per):
            rn = torch.as_tensor(np.einsum("tj,bjk->btk", sets[0], Mn[i0:i0 + per]).astype(np.float32), device=dev)
            d = torch.einsum("zyxc,btc->bzyxt", kv, rn)
            out[i0:i0 + per] = measured_from_dots(d, 0.5 / b)
        return out
    wd = gpu.wide(dev)
    ky = torch.fft.fftfreq(b, device=dev, dtype=wd) * b
    kx = torch.fft.rfftfreq(b, device=dev, dtype=wd) * b
    kz = torch.fft.fftfreq(b, device=dev, dtype=wd) * b
    Y, X = torch.meshgrid(ky, kx, indexing="ij")
    R2 = X ** 2 + Y ** 2
    per = max(1, int(2.5e8 // (b * b * h * 2 * 8 * 3)))
    for i0 in range(0, B, per):
        Mb = Mn[i0:i0 + per]
        for p in sets:
            P = torch.as_tensor(np.einsum("tj,bjk->btk", np.asarray(p, np.float64), Mb), dtype=wd, device=dev)
            base = X[None, ..., None] * P[:, None, None, :, 0] + Y[None, ..., None] * P[:, None, None, :, 1]
            for z in range(b):                                             # plane by plane, as _range_mask
                d = base + kz[z] * P[:, None, None, :, 2]
                eps = EDGE_EPS * torch.sqrt(R2 + kz[z] ** 2)[None, ..., None]
                d = torch.where(d.abs() <= eps, torch.zeros_like(d), d)
                out[i0:i0 + per, z] |= (d[..., 0] * d[..., 1] < 0) | ((d[..., 0] == 0) & (d[..., 1] == 0))
    return out


# ------------------------------------------------------------------------------------------------ the 3D CTF
@dataclass
class TiltCTF:
    """One tomogram's tilts as its subtomograms' 3D CTF reads them (module docstring "CTF")."""
    A: np.ndarray                       # (T, 3, 3) tomogram frame -> tilt image frame (row 2: the beam direction)
    defocus: np.ndarray                 # (T, 3): U, V (Å, underfocus > 0) at the tomogram centre, astigmatism angle (deg)
    pre_exposure: np.ndarray            # (T,) e/Å^2 before the tilt (0: no dose weight)
    scale: np.ndarray | None = None     # (T,) CTF scale (None: 1)
    hand: float = -1.0                  # defocus = U_t + hand x depth (tomo_extract, RELION's rlnTomoHand)
    kv: float = 300.0
    cs_mm: float = 2.7
    amp_contrast: float = 0.1


def ry_tilts(tilt_deg) -> np.ndarray:
    """(T, 3, 3) Ry(theta) of tilts about y (Dynamo's y-tilt range): beam direction (-sin theta, 0, cos theta), the
    wedge's normals (subvolumes._range_normals)."""
    return _ry(np.radians(np.asarray(tilt_deg, np.float64).reshape(-1)))


def ctf3d(tc: TiltCTF, X: np.ndarray, box: int, apix: float, dev, M=None, mode: str = "raw"):
    """The 3D CTF (module docstring "CTF") of particles at centres X (B, 3; Å, x y z about the tomogram centre) of
    the tomogram tc on the rfftn grid of a box^3 subtomogram of voxel apix (Å): (C (B, b, b, b // 2 + 1) float32,
    support (same shape, bool: a slice passes)). M None: in the tomogram (particle box) frame; M (B, 3, 3): seen from
    each reference frame, C(M k). mode raw: sin(chi); flipped: |sin(chi)|."""
    from .dewedge import _kvec
    from .tomo_extract import dose_weight
    if mode not in ("raw", "flipped"):
        raise ValueError(f"ctf mode {mode!r}: raw or flipped")
    b = int(box)
    h = b // 2 + 1
    X = np.asarray(X, np.float64).reshape(-1, 3)
    B = len(X)
    A = np.asarray(tc.A, np.float64).reshape(-1, 3, 3)
    T = len(A)
    kq = _kvec((b, b, b), dev).reshape(-1, 3) * b                            # Fourier voxels (x y z)
    if M is None:
        R = np.broadcast_to(A[None], (B, T, 3, 3))
    else:
        Mn = M.detach().cpu().double().numpy() if isinstance(M, torch.Tensor) else np.asarray(M, np.float64)
        R = np.einsum("tij,bjk->btik", A, Mn.reshape(B, 3, 3))                # image frame of reference frequency k
    depth = np.einsum("tj,bj->bt", A[:, 2, :], X)                             # (B, T) Å along each beam
    df = np.asarray(tc.defocus, np.float64).reshape(T, 3)
    du = df[None, :, 0] + float(tc.hand) * depth
    dv = df[None, :, 1] + float(tc.hand) * depth
    da = np.radians(np.broadcast_to(df[None, :, 2], du.shape))
    sc = np.ones(T) if tc.scale is None else np.asarray(tc.scale, np.float64).reshape(T)
    pre = np.asarray(tc.pre_exposure, np.float64).reshape(T)
    from .engine import Optics
    op = Optics(float(tc.kv), float(tc.cs_mm), float(tc.amp_contrast))
    lam, cs = op.wavelength, float(tc.cs_mm) * 1e7
    k3 = math.atan(float(tc.amp_contrast) / math.sqrt(1 - float(tc.amp_contrast) ** 2))
    s_of = 1.0 / (b * float(apix))                                            # Fourier voxel -> 1/Å
    C = torch.empty((B, b, b, h), dtype=torch.float32, device=dev)
    S = torch.empty((B, b, b, h), dtype=torch.bool, device=dev)
    per = int(max(1, min(B, _budget(dev) // (CTF_TMP_BYTES * b * b * h))))    # C and S above already allocated
    Rt_all = torch.as_tensor(np.array(R, np.float32), device=dev)          # (B, T, 3, 3)
    for i0 in range(0, B, per):
        i1 = min(B, i0 + per)
        num = torch.zeros((i1 - i0, b * b * h), dtype=torch.float32, device=dev)
        wsum = torch.zeros_like(num)
        for t in range(T):
            g = torch.einsum("vc,bjc->bjv", kq, Rt_all[i0:i1, t])              # (P, 3, V): (A_t M q) per voxel
            L = (1.0 - g[:, 2].abs()).clamp_(min=0.0)
            sx, sy = g[:, 0] * s_of, g[:, 1] * s_of
            del g
            s2 = sx * sx + sy * sy
            dut = torch.as_tensor(du[i0:i1, t], dtype=torch.float32, device=dev)[:, None]
            dvt = torch.as_tensor(dv[i0:i1, t], dtype=torch.float32, device=dev)[:, None]
            dat = torch.as_tensor(da[i0:i1, t], dtype=torch.float32, device=dev)[:, None]
            dft = 0.5 * (dut + dvt) + 0.5 * (dut - dvt) * torch.cos(2 * (torch.atan2(sy, sx) - dat))
            chi = math.pi * lam * dft * s2 - 0.5 * math.pi * cs * lam ** 3 * s2 * s2 + k3
            c = torch.sin(chi)
            if mode == "flipped":
                c = c.abs()
            c = c * float(sc[t])
            if pre[t] > 0:
                c = c * dose_weight(torch.sqrt(s2), torch.tensor([pre[t]], dtype=gpu.wide(dev), device=dev), float(tc.kv))[0]
            num.add_(L * c)
            wsum.add_(L)
            del sx, sy, s2, dft, chi, c, L
        C[i0:i1] = (num / wsum.clamp(min=1.0)).view(i1 - i0, b, b, h)
        S[i0:i1] = (wsum > 0).view(i1 - i0, b, b, h)
    return C, S


class CTF3D:
    """The 3D CTFs of a set of particles: tilts (list of TiltCTF), key (n,) each particle's index into it, X (n, 3) Å
    its centre about its tomogram's centre, apix the subtomograms' voxel (Å), mode raw | flipped. take(idx) is the
    subset in that order; tomo(idx, box, dev) the CTFs in the tomogram frame shared within a cube of CTF_DEPTH_BIN_A;
    posed(idx, M, box, dev) the CTFs seen from poses M. seconds: the time spent making them."""

    def __init__(self, tilts: list, key, X, apix: float, mode: str = "raw"):
        if mode not in ("raw", "flipped"):
            raise ValueError(f"ctf mode {mode!r}: raw or flipped")
        self.tilts = list(tilts)
        self.key = np.asarray(key, np.int64).reshape(-1)
        self.X = np.asarray(X, np.float64).reshape(-1, 3)
        if len(self.key) != len(self.X):
            raise ValueError(f"CTF3D: {len(self.key)} keys for {len(self.X)} centres")
        self.apix, self.mode = float(apix), mode
        self.seconds = [0.0]                                                  # shared by the subsets (take)

    def __len__(self):
        return len(self.key)

    def take(self, idx) -> "CTF3D":
        i = np.asarray(idx.detach().cpu().numpy() if isinstance(idx, torch.Tensor) else idx, np.int64).reshape(-1)
        out = CTF3D(self.tilts, self.key[i], self.X[i], self.apix, self.mode)
        out.seconds = self.seconds
        return out

    def tomo(self, idx, box: int, dev):
        """(C, support) (len(idx), b, b, h) in the tomogram frame: one per tomogram and CTF_DEPTH_BIN_A cube."""
        import time
        t0 = time.perf_counter()
        i = np.asarray(idx, np.int64).reshape(-1)
        cell = np.floor(self.X[i] / CTF_DEPTH_BIN_A).astype(np.int64)
        g = np.concatenate([self.key[i, None], cell], 1)
        uq, first, inv = np.unique(g, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        Cs, Ss = [], []
        for k in np.unique(uq[:, 0]):
            sel = np.flatnonzero(uq[:, 0] == k)
            Xc = (uq[sel, 1:] + 0.5) * CTF_DEPTH_BIN_A                         # the cube's centre
            c, s = ctf3d(self.tilts[int(k)], Xc, box, self.apix, dev, mode=self.mode)
            Cs.append((sel, c))
            Ss.append((sel, s))
        h = int(box) // 2 + 1
        C = torch.empty((len(uq), int(box), int(box), h), dtype=torch.float32, device=dev)
        S = torch.empty((len(uq), int(box), int(box), h), dtype=torch.bool, device=dev)
        for (sel, c), (_, s) in zip(Cs, Ss):
            st = torch.as_tensor(sel, device=dev)
            C[st], S[st] = c, s
        ii = torch.as_tensor(inv, device=dev)
        out = C[ii], S[ii]
        self.seconds[0] += time.perf_counter() - t0
        return out

    def posed(self, idx, M, box: int, dev) -> torch.Tensor:
        """C (len(idx), b, b, h) of particles idx seen from poses M (len(idx), 3, 3): C_i(M k)."""
        import time
        t0 = time.perf_counter()
        i = np.asarray(idx, np.int64).reshape(-1)
        Mn = (M.detach().cpu().double().numpy() if isinstance(M, torch.Tensor) else np.asarray(M, np.float64))
        Mn = Mn.reshape(len(i), 3, 3)
        out = torch.empty((len(i), int(box), int(box), int(box) // 2 + 1), dtype=torch.float32, device=dev)
        for k in np.unique(self.key[i]):
            sel = np.flatnonzero(self.key[i] == k)
            c, _ = ctf3d(self.tilts[int(k)], self.X[i[sel]], box, self.apix, dev, M=Mn[sel], mode=self.mode)
            out[torch.as_tensor(sel, device=dev)] = c
        self.seconds[0] += time.perf_counter() - t0
        return out


# ------------------------------------------------------------------------------------------------ helpers
def isotropic(mask: torch.Tensor, tol: float = 1e-4) -> bool:
    """True when the mask (b^3, centre b // 2) is a function of the radius alone (equal on every voxel of the same
    integer squared radius, to tol x its maximum): turning it changes nothing, so the local statistics under it are
    computed once per particle."""
    m = mask.detach().float()
    b = m.shape[-1]
    r = torch.arange(b, device=m.device) - b // 2
    r2 = (r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2).reshape(-1)
    v = m.reshape(-1)
    n = int(r2.max()) + 1
    hi = torch.full((n,), -float("inf"), device=m.device).scatter_reduce(0, r2, v, "amax")
    lo = torch.full((n,), float("inf"), device=m.device).scatter_reduce(0, r2, v, "amin")
    ok = torch.isfinite(hi)
    return bool(((hi - lo)[ok].abs().max() <= tol * max(float(v.abs().max()), 1e-30)).item())


def band(box: int, apix, lowpass_a: float, highpass_a: float, dev) -> torch.Tensor:
    """Band-pass weights on the rfftn grid of a box^3 cube (tomo_pick.bandpass: Gaussian high-pass, cosine low-pass
    edge from 0.8 / lowpass to 1 / lowpass), the mean (k = 0) removed. apix may be None when both cuts are 0."""
    from .tomo_pick import bandpass
    b = int(box)
    w = torch.ones((b, b, b // 2 + 1), device=dev)
    if lowpass_a > 0 or highpass_a > 0:
        if not apix:
            raise ValueError("a band-pass in Å (lowpass_a / highpass_a) needs the subvolumes' pixel size (apix)")
        w = bandpass(w, (b, b, b), float(apix), float(highpass_a), float(lowpass_a))
    w[0, 0, 0] = 0
    return w


def _budget(dev) -> int:
    if gpu.is_gpu(dev):
        from .tomo_tm import free_bytes                                     # engine.gpu_free + torch's cached free
        return int(0.8 * free_bytes(dev))
    return int(CPU_BUDGET)


def _weigh(T: torch.Tensor, w: torch.Tensor):
    """T (C, b, b, b) times the mask weights w (b^3, or C x b^3) in place, and the moments that make (T - mu) w / sigma
    - tomo_pick.normalise_in_mask's template - out of it without more passes over T: mu (C,) = sum T w / n, sigma (C,)
    with n sigma^2 = sum ((T - mu) w)^2 = sum (T w)^2 - 2 mu sum T w^2 + mu^2 sum w^2, n (C,) = sum w. The correlation
    of (T - mu) w with S is that of T w less mu n <S>_m (the particle's local mean)."""
    C = T.shape[0]
    Tf = T.reshape(C, -1)
    if w.dim() == 3:
        wf = w.reshape(-1)
        s = Tf @ torch.stack([wf, wf * wf], 1)                                  # (C, 2): sum T w, sum T w^2
        n = wf.sum().expand(C)
        sw2 = (wf * wf).sum().expand(C)
        T.mul_(w)
    else:
        wf = w.reshape(C, -1)
        s = torch.stack([(Tf * wf).sum(1), (Tf * wf * wf).sum(1)], 1)
        n, sw2 = wf.sum(1), (wf * wf).sum(1)
        T.mul_(w)
    mu = s[:, 0] / n
    ssq = torch.linalg.vector_norm(Tf, dim=1).square()                         # sum (T w)^2 (T now holds T w)
    var = (ssq - 2 * mu * s[:, 1] + mu * mu * sw2) / n
    return mu, torch.sqrt(var.clamp_min(1e-30)), n


def _var_floor(var: torch.Tensor) -> torch.Tensor:
    f = 1e-6 * var.reshape(var.shape[0], -1).mean(1).clamp_min(1e-30)
    return f.reshape((-1,) + (1,) * (var.dim() - 1))


# ------------------------------------------------------------------------------------------------ alignment
def _prepare(sub, W, bp, mask, iso, dev, step: int = 32):
    """Per particle: Fc = conj(rfftn(particle) x bp x W_i) (conjugated: the correlation is then evaluated at -d, no
    conjugation per candidate), and for an isotropic mask the particle's local mean <S>_m and 1 / (N sigma_S) maps
    (P, 2, b, b, b), else the conjugated spectrum of the filtered particle's square (sigma per candidate)."""
    b = sub.shape[-1]
    dims = (-3, -2, -1)
    P = sub.shape[0]
    Fc = torch.empty((P, b, b, b // 2 + 1), dtype=torch.complex64, device=dev)
    aux = (torch.empty((P, 2, b, b, b), device=dev) if iso else
           torch.empty((P, b, b, b // 2 + 1), dtype=torch.complex64, device=dev))
    Fm = gpu.conj_(torch.fft.rfftn(mask, dim=dims)) if iso else None
    n = float(mask.sum())
    for i0 in range(0, P, step):
        s = sub[i0:i0 + step].to(dev, non_blocking=True).float()
        f = torch.fft.rfftn(s, dim=dims).mul_(bp).mul_(W[i0:i0 + step])
        Fc[i0:i0 + step] = f.conj()
        sf = torch.fft.irfftn(f, s=(b, b, b), dim=dims)
        f2 = torch.fft.rfftn(sf.square_(), dim=dims)
        if iso:
            mu = torch.fft.irfftn(f * Fm, s=(b, b, b), dim=dims).div_(n)
            var = torch.fft.irfftn(f2.mul_(Fm), s=(b, b, b), dim=dims).div_(n).sub_(mu.square())
            aux[i0:i0 + step, 0] = mu
            aux[i0:i0 + step, 1] = 1.0 / (n * torch.sqrt(torch.maximum(var, _var_floor(var))))
        else:
            aux[i0:i0 + step] = gpu.conj_(f2)
    return Fc, aux


def wrap_bounds(mask: torch.Tensor, iso: bool) -> tuple[np.ndarray, np.ndarray]:
    """The shifts (integer px per axis x y z: lo <= 0 <= hi) at which the alignment mask, moved with the template, stays
    in the box: the correlation is circular, so beyond them template x mask would wrap across the box faces (the
    average, zero-padded, would not see what was scored). WRAP_FRAC of the mask's weight may cross. A spherical
    (isotropic) mask is not turned: per axis the largest shift that carries at most WRAP_FRAC / 3 of its weight across
    a face (its marginal along that axis; three axes together at most WRAP_FRAC, a union bound). Any other mask is
    turned with each candidate, so a radius bounds it for every rotation: R = the radius outside which it holds at most
    WRAP_FRAC of its weight, + sqrt(3) for the trilinear turn; the ball of radius R stays in the box, c + d + R <= b - 1
    and c + d - R >= 0. Box 64, soft sphere of radius 24 + a 4 voxel edge: -8 .. 7 (as any mask: -3 .. 2); box 32,
    radius 12 + 3: -3 .. 2."""
    m = mask.detach().float()
    b = m.shape[-1]
    c = b // 2
    n = float(m.abs().sum())
    if n <= 0:
        return np.full(3, -c, np.int64), np.full(3, b - 1 - c, np.int64)
    if iso:
        lo, hi = [], []
        for dims in ((0, 1), (0, 2), (1, 2)):                               # marginals along x, y, z
            pm = m.abs().sum(dims).cpu().double().numpy() / n
            tail_hi = np.cumsum(pm[::-1])                                   # tail_hi[j]: weight of the last j + 1 voxels
            tail_lo = np.cumsum(pm)
            h = 0
            while h + 1 <= b - 1 - c and tail_hi[h] <= WRAP_FRAC / 3:       # shift h + 1 moves the last h + 1 out
                h += 1
            l_ = 0
            while l_ + 1 <= c and tail_lo[l_] <= WRAP_FRAC / 3:
                l_ += 1
            lo.append(-l_)
            hi.append(h)
        return np.array(lo, np.int64), np.array(hi, np.int64)
    r = torch.arange(b, device=m.device, dtype=torch.float32) - c
    rr = torch.sqrt(r[:, None, None] ** 2 + r[None, :, None] ** 2 + r[None, None, :] ** 2).reshape(-1)
    order = torch.argsort(rr, descending=True)
    wd = gpu.wide(m)                                                         # float32 on MPS (no float64)
    tail = torch.cumsum(m.abs().reshape(-1)[order].to(wd), 0) / n            # weight at radii >= rr[order]
    k = int(torch.searchsorted(tail, torch.tensor([WRAP_FRAC], dtype=wd, device=tail.device),
                               right=True))                                 # the first k voxels hold <= WRAP_FRAC
    R = float(rr[order[k]]) + math.sqrt(3) if k < len(order) else 0.0
    h = max(0, int(math.floor(b - 1 - c - R + 1e-9)))
    l_ = max(0, int(math.floor(c - R + 1e-9)))
    return np.full(3, -l_, np.int64), np.full(3, h, np.int64)


def _window(ctr, lim, lo, hi, b: int, Q: int, dev):
    """Shift coordinates (px) the scores are computed at, per particle and axis: (ux, uy, uz) each (Q, w_axis) float,
    monotonic. With a limit: round(the centre moved into the bounds lo .. hi) +- (the limit + a half + 1 for the
    parabola's neighbours) - it holds every allowed shift, as moving into a box shortens every distance to the box;
    without one (or when that window is not smaller than the box): the shifts lo .. hi of each axis."""
    wd = gpu.wide(dev)
    if ctr is not None:
        L = int(math.ceil(max(float(lim), 0.87) + 0.5)) + 1
        if 2 * L + 1 < b:
            o = torch.arange(-L, L + 1, device=dev, dtype=wd)
            c = torch.round(_into(ctr, lo, hi)).to(dev, wd)
            return tuple(c[:, a, None] + o[None] for a in range(3))
    return tuple(torch.arange(int(lo[a]), int(hi[a]) + 1, device=dev, dtype=wd)[None].expand(Q, -1)
                 for a in range(3))


def _into(t: torch.Tensor, lo, hi) -> torch.Tensor:
    """t (n, 3) moved into the box of shifts lo .. hi (per axis)."""
    return torch.minimum(torch.maximum(t, torch.as_tensor(lo, dtype=t.dtype, device=t.device)),
                         torch.as_tensor(hi, dtype=t.dtype, device=t.device))


def _inverse(X: torch.Tensor, Ex: torch.Tensor, Ey: torch.Tensor, Ez: torch.Tensor) -> torch.Tensor:
    """irfftn of X (Q, K, b, b, h) (z, y, x half) at the window's shifts only: (Q, K, wz, wy, wx) real. Three batched
    matrix products (x, then y, then z) with the rows of `_rows`; the same numbers as irfftn's full map gathered there
    (an inverse transform that never makes the b^3 map)."""
    Q, K, b, _, h = X.shape
    Y = torch.bmm(X.reshape(Q, K * b * b, h), Ex).reshape(Q, K, b, b, -1)      # (Q, K, z, y, wx)
    Y = torch.einsum("qjy,qkzyx->qkzjx", Ey, Y)                                 # (Q, K, z, wy, wx)
    Y = torch.einsum("qiz,qkzjx->qkijx", Ez, Y)                                 # (Q, K, wz, wy, wx)
    return Y.real


def _rows(win, b: int):
    """The inverse-DFT rows of `_inverse` for the window win = (ux, uy, uz): Ex (Q, h, wx) with irfftn's Hermitian
    weights (1 for k = 0 and an even box's Nyquist plane, 2 between) and 1 / b^3, Ey (Q, wy, b), Ez (Q, wz, b)."""
    ux, uy, uz = (u.long() for u in win)                                       # integer shifts
    dev = ux.device
    wd = gpu.wide(dev)
    h = b // 2 + 1
    a = torch.full((h,), 2.0, dtype=wd, device=dev)
    a[0] = 1.0
    if b % 2 == 0:
        a[-1] = 1.0
    k = torch.arange(b, device=dev)

    def rows(kk, u):                                     # e^(2 pi i (k u mod b) / b): exact phases in any precision
        ph = torch.remainder(kk[None, :, None] * u[:, None, :], b).to(wd) * (2 * math.pi / b)
        return torch.polar(torch.ones_like(ph), ph)
    Ex = rows(k[:h], ux) * (a / b ** 3)[None, :, None]                           # (Q, h, wx)
    Ey = rows(k, uy).transpose(1, 2)                                            # (Q, wy, b)
    Ez = rows(k, uz).transpose(1, 2)
    return Ex.to(torch.complex64), Ey.to(torch.complex64), Ez.to(torch.complex64)


def _gather(v: torch.Tensor, win, b: int) -> torch.Tensor:
    """v (Q, b, b, b) at the window's shifts (indices mod b): (Q, wz, wy, wx)."""
    ux, uy, uz = (torch.remainder(u, b).long() for u in win)
    q = torch.arange(v.shape[0], device=v.device)
    return v[q[:, None, None, None], uz[:, :, None, None], uy[:, None, :, None], ux[:, None, None, :]]


def _parabola(sc: torch.Tensor, k: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """Sub-voxel offsets (Q, 3: z, y, x) of the peaks at (rotation k, flat window voxel j) of scores sc (Q, K, wz, wy,
    wx): a parabola through each axis' two neighbours (tomo_tm.refine_sites' rule: within +-0.5; none at the window's
    edge or when a neighbour is not finite)."""
    Q, _, wz, wy, wx = sc.shape
    q = torch.arange(Q, device=sc.device)
    pos = [j // (wy * wx), (j // wx) % wy, j % wx]
    size = (wz, wy, wx)
    c0 = sc[q, k, pos[0], pos[1], pos[2]]
    out = []
    for ax in range(3):
        inside = (pos[ax] > 0) & (pos[ax] < size[ax] - 1)
        lo, hi = list(pos), list(pos)
        lo[ax] = (pos[ax] - 1).clamp(0, size[ax] - 1)
        hi[ax] = (pos[ax] + 1).clamp(0, size[ax] - 1)
        a = sc[q, k, lo[0], lo[1], lo[2]]
        c = sc[q, k, hi[0], hi[1], hi[2]]
        den = a - 2 * c0 + c
        ok = inside & (den < -1e-12) & torch.isfinite(a) & torch.isfinite(c)
        off = torch.where(ok, 0.5 * (a - c) / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(den))
        out.append(off.clamp(-0.5, 0.5))
    return torch.stack(out, -1)


def cand_bytes(b: int, w: int, iso: bool) -> int:
    """Device bytes one candidate holds in a chunk: CAND_BYTES (CAND_BYTES_ANISO) x b^3 for the template's volumes and
    spectra, + the window's inverse transform (complex b^2 w and its permuted copies; three of them anisotropic)."""
    return int((CAND_BYTES if iso else CAND_BYTES_ANISO) * b ** 3 + WIN_BYTES * b * b * w * (1 if iso else 3))


def _search_level(Fc, aux, iso, ref_bp, mask, Wp, keys, Mc, R, ctr, lim, lo, hi, b, dev, budget, done, steps):
    """One level for a block of P prepared particles: best (score (P,), rotation M (P, 3, 3) float64, t (P, 3) px
    x y z, the integer shift of the peak (P, 3)) over rotations Mc_i R_k and the shifts within the limit (ctr None:
    no limit) and the wrap bounds lo .. hi (`wrap_bounds`). When no shift of the limit lies inside the bounds, the
    nearest inside ones are searched."""
    from .tomo_tm import rotate
    dims = (-3, -2, -1)
    P, K = Fc.shape[0], R.shape[0]
    best_s = torch.full((P,), -float("inf"), dtype=torch.float64)
    best_M = Mc.clone()
    best_t = _into(ctr.clone(), lo, hi) if ctr is not None else torch.zeros((P, 3), dtype=torch.float64)
    best_i = torch.round(best_t)
    win_all = _window(ctr, lim, lo, hi, b, P, dev)
    w = int(max(u.shape[1] for u in win_all))
    cap = int(max(1, min(MAX_CHUNK, budget // cand_bytes(b, w, iso))))
    lim2 = float(lim) ** 2 if ctr is not None else 0.0
    wd = gpu.wide(dev)
    Rd = R.to(dev, wd)
    Mcd = Mc.to(dev, wd)
    q, kk = (max(1, cap // K), K) if K <= cap else (1, cap)
    for p0 in range(0, P, q):
        p1 = min(P, p0 + q)
        Q = p1 - p0
        win = tuple(u[p0:p1] for u in win_all)
        Ex, Ey, Ez = _rows(tuple(-u for u in win), b)                       # conj(X) F at d = X conj(F) at -d
        if iso:
            aw = _gather(aux[p0:p1].reshape(Q * 2, b, b, b), tuple(u.repeat_interleave(2, 0) for u in win), b)
            mus, isig = aw.reshape(Q, 2, *aw.shape[1:]).unbind(1)                # <S>_m, 1 / (N sigma_S) there
            mus, isig = mus[:, None], isig[:, None]
        inb = [(win[a] >= int(lo[a])) & (win[a] <= int(hi[a])) for a in range(3)]   # inside the wrap bounds
        out = ~(inb[2][:, :, None, None] & inb[1][:, None, :, None] & inb[0][:, None, None, :])
        if ctr is not None:                                     # the limit: d2 <= max(lim^2, nearest inside the bounds)
            c = ctr[p0:p1].to(dev, wd)
            dd = [(win[a] - c[:, a, None]).square() for a in range(3)]          # (Q, w) per axis
            d2 = dd[2][:, :, None, None] + dd[1][:, None, :, None] + dd[0][:, None, None, :]
            near = sum(torch.where(i, x, torch.full_like(x, float("inf"))).amin(1) for x, i in zip(dd, inb))
            out |= d2 > (torch.clamp(near, min=lim2) * (1 + 1e-6))[:, None, None, None]
        for k0 in range(0, K, kk):
            k1 = min(K, k0 + kk)
            Kc = k1 - k0
            Mcand = (Mcd[p0:p1, None] @ Rd[None, k0:k1]).reshape(-1, 3, 3)      # (Q Kc, 3, 3)
            T = rotate(ref_bp, Mcand.float())                                   # (Q Kc, b, b, b)
            FT = torch.fft.rfftn(T, dim=dims)
            del T
            FT.view(Q, Kc, b, b, -1).mul_(Wp[keys[p0:p1]][:, None])
            T = torch.fft.irfftn(FT, s=(b, b, b), dim=dims)
            del FT
            wm = mask if iso else rotate(mask, Mcand.float())
            mu_t, sig_t, n_t = _weigh(T, wm)                                     # T <- T w
            X = torch.fft.rfftn(T, dim=dims).view(Q, Kc, b, b, -1)
            del T
            sc = _inverse(X.mul_(Fc[p0:p1, None]), Ex, Ey, Ez)                   # corr(T w, S) in the window
            del X
            mu_t, sig_t, n_t = (x.view(Q, Kc, 1, 1, 1) for x in (mu_t, sig_t, n_t))
            if iso:
                sc.sub_(mu_t * n_t * mus).mul_(isig).div_(sig_t)
            else:
                Fw = torch.fft.rfftn(wm, dim=dims).view(Q, Kc, b, b, -1)
                del wm
                mus = _inverse(Fw * Fc[p0:p1, None], Ex, Ey, Ez).div_(n_t)
                var = _inverse(Fw.mul_(aux[p0:p1, None]), Ex, Ey, Ez).div_(n_t).sub_(mus.square())
                del Fw
                var = torch.maximum(var, _var_floor(var.reshape(Q, -1)).reshape(Q, 1, 1, 1, 1))
                sc.sub_(mu_t * n_t * mus).div_(var.sqrt_().mul_(n_t * sig_t))
                del var, mus
            msk = sc.masked_fill(out[:, None], -float("inf"))
            v, idx = msk.reshape(Q, -1).max(1)
            del msk
            w3 = sc[0, 0].numel()
            k = idx // w3
            j = idx % w3
            off = _parabola(sc, k, j)
            del sc
            wz, wy, wx = (int(x.shape[1]) for x in (win[2], win[1], win[0]))
            jz, jy, jx = j // (wy * wx), (j // wx) % wy, j % wx
            qi = torch.arange(Q, device=dev)
            ti = torch.stack([win[0][qi, jx], win[1][qi, jy], win[2][qi, jz]], -1)                     # x y z
            t = ti + off.flip(-1).to(wd)
            v, k, t, ti = v.cpu().double(), k.cpu(), t.cpu().double(), ti.cpu().double()
            up = v > best_s[p0:p1]
            if bool(up.any()):
                ii = torch.nonzero(up).reshape(-1)
                best_s[p0 + ii] = v[ii]
                best_t[p0 + ii] = t[ii]
                best_i[p0 + ii] = ti[ii]
                best_M[p0 + ii] = (Mc[p0 + ii] @ R[k0 + k[ii]])
            done[0] += Q * Kc
            if steps is not None:
                steps(done[0])
        if ctr is not None:                                                   # the parabola stays inside the limit
            v_ = best_t[p0:p1] - ctr[p0:p1]
            r_ = v_.norm(dim=1, keepdim=True)
            far = r_ > float(lim)
            best_t[p0:p1] = torch.where(far, ctr[p0:p1] + v_ * (float(lim) / r_.clamp_min(1e-30)), best_t[p0:p1])
        best_t[p0:p1] = _into(best_t[p0:p1], lo, hi)                          # and inside the wrap bounds
    return best_s, best_M, best_t, best_i


def align(sub: torch.Tensor, wedges: list, ref: torch.Tensor, mask: torch.Tensor, M0, t0, r: Round, dev,
          apix: float | None = None, log=None, stats: dict | None = None,
          ctf: "CTF3D | None" = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align subtomograms sub (n, b, b, b; z y x, any device / float type) with wedges (n Wedge) against ref
    (b, b, b, reference frame) under the alignment mask (b, b, b, reference frame; turned with each candidate), from
    poses M0 (n, 3, 3; reference -> particle) and centre offsets t0 (n, 3; px, x y z: the particle's centre minus the
    box centre b // 2, as SubvolSet.shift0() / apix), by one round r: levels 0 .. r.refine of search_grid, each centred
    on the last level's best rotation; shifts per r.shift_modus / shift_limit_px (modus 2 measures from t0 at every
    level). apix (Å / px) is needed only for r.lowpass_a / highpass_a (0 = none here; the job resolves "automatic").
    Returns (M (n, 3, 3) float64, t (n, 3) float64 px x y z - same meaning as t0 -, cc (n,) float32: the local
    normalised correlation at the best pose). Shifts never leave the wrap bounds (`wrap_bounds`: the moved mask stays
    in the box); stats (a dict, if given) gets wrap_lo_px / wrap_hi_px (x y z), at_bound (the number of particles whose
    best integer shift lies on a bound - their true shift may lie beyond it) and at_bound_mask (n,) bool; both are also
    logged. ctf (a CTF3D of these n particles): the template filtered by each particle's 3D CTF instead of its wedge,
    the particle by the CTF's support (module docstring "CTF"); None: the wedges. Module docstring: score, frames,
    memory."""
    from .progress import Steps
    r.check()
    n = int(sub.shape[0])
    b = int(sub.shape[-1])
    if tuple(sub.shape[1:]) != (b, b, b) or tuple(ref.shape) != (b, b, b) or tuple(mask.shape) != (b, b, b):
        raise ValueError(f"align: subvolumes {tuple(sub.shape)}, reference {tuple(ref.shape)} and mask "
                         f"{tuple(mask.shape)} must be cubes of one box")
    if len(wedges) != n:
        raise ValueError(f"align: {len(wedges)} wedges for {n} subvolumes")
    M0 = torch.as_tensor(np.asarray(M0, np.float64).reshape(n, 3, 3))
    t0 = torch.as_tensor(np.asarray(t0, np.float64).reshape(n, 3))
    if n == 0:
        return M0.numpy(), t0.numpy(), np.zeros(0, np.float32)
    if ctf is not None and len(ctf) != n:
        raise ValueError(f"align: a CTF of {len(ctf)} particles for {n} subvolumes")
    if ctf is None:
        keys, uniq = _wedge_groups(wedges)
        Wp = torch.stack([wedge_mask(w, b, None, dev) for w in uniq])    # particle (tomogram) frame
    bp = band(b, apix, r.lowpass_a, r.highpass_a, dev)
    dims = (-3, -2, -1)
    ref_bp = torch.fft.irfftn(torch.fft.rfftn(ref.to(dev).float(), dim=dims) * bp, s=(b, b, b), dim=dims)
    mask = mask.to(dev).float()
    if float(mask.sum()) <= 0:
        raise ValueError("align: the alignment mask is empty")
    iso = isotropic(mask)
    lo, hi = wrap_bounds(mask, iso)
    modus, lim = int(r.shift_modus), float(r.shift_limit_px)
    grids = [torch.as_tensor(search_grid(r, lv)) for lv in range(int(r.refine) + 1)]
    total = n * sum(len(g) for g in grids)
    steps = Steps(total, "subtomogram alignment", log=log, what="", steps_per=1)
    b3 = b ** 3
    budget = _budget(dev)
    per_part = (PART_BYTES + (CTF_PART_BYTES if ctf is not None else 0)) * b3
    P = int(max(1, min(n, 0.4 * budget // per_part)))
    left = max(budget - P * per_part, cand_bytes(b, b, iso))
    step = int(max(1, min(64, left // (PREP_BYTES * b3))))                  # particles prepared at a time
    out_M, out_t = M0.clone(), t0.clone()
    out_s = torch.zeros(n, dtype=torch.float64)
    out_i = torch.zeros((n, 3), dtype=torch.float64)
    keys_t = torch.as_tensor(keys, device=dev) if ctf is None else None
    done = [0]
    with torch.no_grad():
        for i0 in range(0, n, P):
            i1 = min(n, i0 + P)
            if ctf is None:
                Fc, aux = _prepare(sub[i0:i1], Wp[keys_t[i0:i1]], bp, mask, iso, dev, step)
                Wb, kb = Wp, keys_t[i0:i1]
            else:                                                # each particle's own 3D CTF (tomogram frame)
                Wb, Sb = ctf.tomo(np.arange(i0, i1), b, dev)
                Fc, aux = _prepare(sub[i0:i1], Sb, bp, mask, iso, dev, step)
                del Sb
                kb = torch.arange(i1 - i0, device=dev)
            ctr = None if modus == 0 else (torch.zeros((i1 - i0, 3), dtype=torch.float64) if modus == 1
                                           else t0[i0:i1].clone())
            Mc = M0[i0:i1].clone()
            for R in grids:
                s, Mc, t, ti = _search_level(Fc, aux, iso, ref_bp, mask, Wb, kb, Mc, R, ctr,
                                             lim if modus else None, lo, hi, b, dev, left, done, steps)
            out_M[i0:i1], out_t[i0:i1], out_s[i0:i1], out_i[i0:i1] = Mc, t, s, ti
            del Fc, aux, Wb
    steps(total)
    oi = out_i.numpy()
    c = b // 2                                                  # a bound short of the box's own shifts restricts
    at = (((oi <= lo[None]) & (lo[None] > -c)) | ((oi >= hi[None]) & (hi[None] < b - 1 - c))).any(1)
    if stats is not None:
        stats.update(wrap_lo_px=lo.tolist(), wrap_hi_px=hi.tolist(), at_bound=int(at.sum()), at_bound_mask=at)
    if log is not None:
        log(f"subtomogram alignment: shifts within x {lo[0]} .. {hi[0]}, y {lo[1]} .. {hi[1]}, z {lo[2]} .. {hi[2]} px "
            f"(the mask, moved with the template, stays in the box); {int(at.sum())} of {n} particles at that bound")
    return out_M.numpy(), out_t.numpy(), out_s.float().numpy()


def align_multi(sub, wedges: list, refs, mask: torch.Tensor, M0, t0, r: Round, dev, cls0=None, swap: bool = True,
                apix: float | None = None, log=None, stats: dict | None = None, ctf: "CTF3D | None" = None):
    """Multireference alignment: `align` of every particle against each of the K references refs (K, b, b, b, or a
    list), all from the start poses M0 / t0; each particle takes the pose of its best score and that reference's
    index (swap), or - swap off - is aligned against its own class cls0's reference only (cls0: 0-based, default
    0). Ties go to the lower index. Returns (M, t, cc, cls (n,) int64). K = 1 is `align` itself (cls zeros). stats
    (a dict): align's keys, at_bound_mask / at_bound of the chosen alignments, scores (n, K) float32 (NaN where a
    reference was not tried). ctf: align's (a CTF3D of the n particles)."""
    refs = list(refs)
    K = len(refs)
    n = int(sub.shape[0])
    cls0 = np.zeros(n, np.int64) if cls0 is None else np.asarray(cls0, np.int64).reshape(n)
    if K < 1:
        raise ValueError("align_multi: at least one reference")
    if K == 1:
        M, t, cc = align(sub, wedges, refs[0], mask, M0, t0, r, dev, apix=apix, log=log, stats=stats, ctf=ctf)
        return M, t, cc, np.zeros(n, np.int64)
    M0 = np.asarray(M0, np.float64).reshape(n, 3, 3)
    t0 = np.asarray(t0, np.float64).reshape(n, 3)
    M, t = M0.copy(), t0.copy()
    cc = np.full(n, -np.inf, np.float32)
    cls = cls0.copy()
    at = np.zeros(n, bool)
    scores = np.full((n, K), np.nan, np.float32)
    st_last: dict = {}
    for k in range(K):
        idx = np.arange(n) if swap else np.flatnonzero(cls0 == k)
        if not len(idx):
            continue
        st: dict = {}
        ii = torch.as_tensor(idx)
        Mk, tk, ck = align(sub[ii], [wedges[i] for i in idx], refs[k], mask, M0[idx], t0[idx], r, dev, apix=apix,
                           log=log, stats=st, ctf=None if ctf is None else ctf.take(idx))
        scores[idx, k] = ck
        up = ck > cc[idx]
        j = idx[up]
        M[j], t[j], cc[j], cls[j] = Mk[up], tk[up], ck[up], k
        at[j] = np.asarray(st.get("at_bound_mask", np.zeros(len(idx), bool)))[up]
        st_last = st
    if stats is not None:
        stats.update({k_: v for k_, v in st_last.items() if k_ in ("wrap_lo_px", "wrap_hi_px")},
                     at_bound=int(at.sum()), at_bound_mask=at, scores=scores)
    return M, t, cc, cls


def match_halves(maps1: list, maps2: list, n1, n2, mask: torch.Tensor, w: torch.Tensor):
    """Pairs the K classes of half set 1 with those of half set 2: (perm, C) - perm[k] is half 2's class matched to
    half 1's class k (Hungarian assignment maximising the summed correlation), C[i, j] the correlation of half 1's class
    difference i with half 2's j. A class difference is the class map minus the particle-weighted mean (counts n1 / n2)
    of its half's classes, times the alignment mask, filtered by w (rfftn weights: the band compared, its k = 0 term
    out). A class without particles in its half has no difference (its row / column of C is 0)."""
    from scipy.optimize import linear_sum_assignment
    K = len(maps1)
    dims = (-3, -2, -1)

    def diffs(maps, cnt):
        cnt = np.asarray(cnt, np.float64)
        if cnt.sum() <= 0:
            return [None] * K
        mean = sum(float(c) * m.float() for c, m in zip(cnt, maps)) / float(cnt.sum())
        dev_ = mask.device
        return [None if cnt[k] <= 0 else
                torch.fft.rfftn(((maps[k].float() - mean) * mask).to(dev_), dim=dims) * w for k in range(K)]
    d1, d2 = diffs(maps1, n1), diffs(maps2, n2)
    C = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            a, b = d1[i], d2[j]
            if a is None or b is None:
                continue
            # rfftn half spectrum: the kx = 0 plane counts once, the others twice (both mates)
            wt = torch.full(a.shape[-1:], 2.0, device=a.device)
            wt[0] = 1.0
            if a.shape[-3] % 2 == 0:
                wt[-1] = 1.0
            num = float(((a.conj() * b).real * wt).sum())
            den = math.sqrt(float((a.abs().square() * wt).sum())) * math.sqrt(float((b.abs().square() * wt).sum()))
            C[i, j] = num / den if den > 0 else 0.0
    ii, jj = linear_sum_assignment(-C)
    perm = np.empty(K, np.int64)
    perm[ii] = jj
    return perm, C


# ------------------------------------------------------------------------------------------------ average
def _rotate_each(v: torch.Tensor, M: torch.Tensor, t: torch.Tensor, oversample: int = 1) -> torch.Tensor:
    """out_i(X) = v_i(c + t_i + M_i X) (trilinear, zero outside): v (N, b, b, b), M (N, 3, 3), t (N, 3) px x y z.
    oversample o > 1: v is first resampled to (o b)^3 by Fourier padding (subvolumes.fourier_crop_batch: voxel b // 2
    -> o b // 2, values kept) and the trilinear read is made on that finer grid - its damping of the highest
    frequencies (sinc^2 of the voxel fraction: ~0.4 at Nyquist) falls to that of o x Nyquist."""
    N, b = v.shape[0], v.shape[-1]
    dev = v.device
    o = max(1, int(oversample))
    r = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    Z, Y, X = torch.meshgrid(r, r, r, indexing="ij")
    P = torch.stack([X, Y, Z], -1).reshape(-1, 3)
    src = P[None] @ M.float().transpose(1, 2) + t.float()[:, None, :]          # (N, b^3, 3): M X + t
    if o > 1:
        from .subvolumes import fourier_crop_batch
        m = o * b
        v = fourier_crop_batch(v.float(), m)
        g = ((src * o + m // 2) / (m - 1) * 2 - 1).reshape(N, b, b, b, 3)
    else:
        g = ((src + b // 2) / (b - 1) * 2 - 1).reshape(N, b, b, b, 3)
    return torch.nn.functional.grid_sample(v[:, None].float(), g, mode="bilinear", padding_mode="zeros",
                                           align_corners=True)[:, 0]


def average_chunk(b: int, budget: int, oversample: int = 1, ctf: bool = False) -> int:
    """Particle copies (one particle at one symmetry operator) the average takes at once within budget bytes: each
    COPY_BYTES per voxel times oversample^3 (_rotate_each's finer grid), + CTF_COPY_BYTES with a CTF."""
    per_voxel = COPY_BYTES * max(1, int(oversample)) ** 3 + (CTF_COPY_BYTES if ctf else 0)
    return int(max(1, min(256, budget // (per_voxel * b ** 3))))


def average(sub: torch.Tensor, wedges: list, M, t, halves: np.ndarray, sym: str, dev,
            log=None, oversample: int = 1, ctf: "CTF3D | None" = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Wedge-weighted averages (h1, h2) (b, b, b float32 on dev, reference frame) of the subvolumes in half set 1 and
    2 (`halves` values 1 / 2; any other value: left out): sum_i F[ref_est_i] W_i(M_i k) / (sum_i W_i(M_i k) + eps), each
    particle shifted by -t_i (px x y z, as align's t) and turned back by M_i in one trilinear interpolation, once per
    operator of the user's `sym` (C1: none), in chunks of (particle, operator) pairs within the memory budget
    (`average_chunk`: an I average at box 200 never holds a particle's 60 copies at once). eps = EPS_FRAC x the mean
    weight inside Nyquist. A half without particles is zeros. oversample: the rotate-back read on a grid this many
    times finer (_rotate_each; o^3 times the memory per copy). sub: a tensor, or any object with .shape and indexing
    by an index tensor that returns one (sta3d_job's particle store). ctf (a CTF3D of the n particles): the Wiener
    average sum_i F[ref_est_i] C_i(M_i k) / (sum_i C_i(M_i k)^2 + eps) instead (module docstring "CTF")."""
    from .abinitio import symmetry_ops
    from .progress import Steps
    n = int(sub.shape[0])
    b = int(sub.shape[-1])
    if len(wedges) != n:
        raise ValueError(f"average: {len(wedges)} wedges for {n} subvolumes")
    M = torch.as_tensor(np.asarray(M, np.float64).reshape(n, 3, 3))
    t = torch.as_tensor(np.asarray(t, np.float64).reshape(n, 3))
    halves = np.asarray(halves).reshape(-1)
    if len(halves) != n:
        raise ValueError(f"average: {len(halves)} half-set labels for {n} subvolumes")
    if ctf is not None and len(ctf) != n:
        raise ValueError(f"average: a CTF of {len(ctf)} particles for {n} subvolumes")
    ops = symmetry_ops(sym or "C1").double()
    S = len(ops)
    keys, uniq = _wedge_groups(wedges)
    dims = (-3, -2, -1)
    h = b // 2 + 1
    cw = gpu.wide_complex(dev)
    num = [torch.zeros((b, b, h), dtype=cw, device=dev) for _ in range(2)]
    den = [torch.zeros((b, b, h), dtype=gpu.wide(dev), device=dev) for _ in range(2)]
    use = np.flatnonzero(np.isin(halves, (1, 2)))
    ov = max(1, int(oversample))
    per = average_chunk(b, _budget(dev), ov, ctf is not None)  # (particle, operator) copies at once
    pairs = len(use) * S
    steps = Steps(max(1, pairs), "subtomogram average", log=log)
    with torch.no_grad():
        for j0 in range(0, pairs, per):
            jj = np.arange(j0, min(pairs, j0 + per))
            ids = use[jj // S]                                                         # the copy's particle
            oo = torch.as_tensor(jj % S)                                               # and operator
            ii = torch.as_tensor(ids)
            Mc = M[ii] @ ops[oo]                                                       # (B, 3, 3): M_i S_j
            v = sub[ii].to(dev).float()
            x = _rotate_each(v, Mc.float().to(dev), t[ii].float().to(dev), ov)
            del v
            Fx = torch.fft.rfftn(x, dim=dims)
            del x
            if ctf is None:
                W = torch.empty((len(jj), b, b, h), dtype=torch.bool, device=dev)
                kc = keys[ids]
                for u in np.unique(kc):
                    sel = np.flatnonzero(kc == u)
                    W[torch.as_tensor(sel, device=dev)] = wedge_masks(uniq[u], b, Mc[sel], dev)
                Fx.mul_(W)
            else:                                                # C_i(M_i S_j k) and its square
                W = ctf.posed(ids, Mc, b, dev)
                Fx.mul_(W)
                W.square_()
            hc = torch.as_tensor(halves[ids], device=dev)
            for k in (1, 2):
                s_ = hc == k
                if bool(s_.any()):
                    num[k - 1] += Fx[s_].sum(0).to(cw)
                    den[k - 1] += W[s_].sum(0).to(den[k - 1].dtype)
            del Fx, W
            steps(int(jj[-1]) + 1)
    kz = torch.fft.fftfreq(b, device=dev)[:, None, None]
    ky = torch.fft.fftfreq(b, device=dev)[None, :, None]
    kx = torch.fft.rfftfreq(b, device=dev)[None, None, :]
    inside = (kz ** 2 + ky ** 2 + kx ** 2) <= 0.25
    outs = []
    for k in range(2):
        d = den[k]
        if float(d.max()) <= 0:
            outs.append(torch.zeros((b, b, b), device=dev))
            continue
        eps = EPS_FRAC * float(d[inside].mean())
        outs.append(torch.fft.irfftn((num[k] / (d + eps)).to(torch.complex64), s=(b, b, b), dim=dims).float())
    return outs[0], outs[1]


def average_classes(sub, wedges: list, M, t, halves: np.ndarray, cls: np.ndarray, K: int, sym: str, dev, log=None,
                    oversample: int = 1, ctf: "CTF3D | None" = None) -> list:
    """Per class k (cls 0-based): `average` of its particles, [(h1, h2) of class 0, ...]. Particles whose half label is
    neither 1 nor 2 are left out, as in average."""
    halves = np.asarray(halves).reshape(-1)
    cls = np.asarray(cls).reshape(-1)
    return [average(sub, wedges, M, t, np.where(cls == k, halves, 0), sym, dev, log=log, oversample=oversample, ctf=ctf)
            for k in range(int(K))]


REGISTER = Round(cone_range=12.0, cone_sampling=3.0, inplane_range=12.0, inplane_sampling=3.0, refine=3,
                 refine_factor=2.0, shift_limit_px=2.0, shift_modus=1)     # register_classes' search: 0.375 deg last


def register_classes(maps: list, cnt, mask: torch.Tensor, dev, apix: float | None = None, lowpass_a: float = 0.0):
    """A rigid-body fit of each class map onto the particle-weighted mean (counts cnt) of the maps: `align` of the map
    (as a particle without a wedge) against the mean, within REGISTER's +-6 deg and 2 px. Returns (M (K, 3, 3), t (K, 3)
    px, the maps turned onto the mean's frame) - map_k(x) ~ mean(M_k^T (x - c - t_k)), moved(X) = map_k(c + t_k + M_k X)
    (`_rotate_each`). A class without particles keeps its map (identity). A particle at pose (M_i, t_i) against map_k is
    at (M_i M_k, t_i + M_i t_k) against the moved map."""
    K = len(maps)
    cnt = np.asarray(cnt, np.float64)
    Mk = np.repeat(np.eye(3)[None], K, 0)
    tk = np.zeros((K, 3))
    moved = [m.to(dev).float() for m in maps]
    live = np.flatnonzero(cnt > 0)
    if len(live) < 2:
        return Mk, tk, moved
    mean = sum(float(cnt[k]) * moved[k] for k in live) / float(cnt[live].sum())
    r = replace(REGISTER, lowpass_a=float(lowpass_a))
    full = Wedge(0, 0.0, 0.0, 0.0, 0.0)
    v = torch.stack([moved[k] for k in live])
    Ml, tl, _ = align(v, [full] * len(live), mean, mask, Mk[live], tk[live], r, dev, apix=apix)
    Mk[live], tk[live] = Ml, tl
    out = _rotate_each(v, torch.as_tensor(Ml, dtype=torch.float32, device=v.device),
                       torch.as_tensor(tl, dtype=torch.float32, device=v.device))
    for j, k in enumerate(live):
        moved[k] = out[j]
    return Mk, tk, moved

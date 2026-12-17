# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which 2D classes are which views of a map: every class average - kept or rejected - matched to the map's projections
over the sphere (in-plane angle and shift searched), with its best view and correlation; given a refinement, how full
that view is there, so rejected classes that would fill its empty directions stand out.

Why: a 3D map from a 2D selection of one view family is smeared along the missing directions, and that map can no
longer recall the missing views - their particles, added back, settle at views the smeared map fits best. Our
tetramer (5.45 A/px): the 9 kept classes were the square top view; its Refine3D (32 % of directions
occupied, cFAR 0.47 as the unweighted area to Nyquist). Adding all 39 clean classes and refining from that map left the side band at 1/8 of
uniform. Against a fitted model's map instead, 10 of the 30 rejected 2/3-ball classes matched views > 60 deg from
the pole far better than against the smeared map (the largest class, 26,871 particles: cc 0.853 at 86 deg vs 0.711): side views the
selection dropped. A smeared map's own reprojections cannot tell that (circular); an independent map can.

    from celeris import classviews
    out = classviews.match(vol, apix, class_images, class_apix)          # arrays
    rows = classviews.report(project, map_job, class2d_job, refinement=None, select=None, sym="C1")
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F


def _prepare(x: torch.Tensor, b: int, apix: float, lowpass_a: float, radius: float) -> torch.Tensor:
    """Low-passed (Gaussian at lowpass_a), masked to a circle, mean-free inside it, unit norm: images (n, b, b)."""
    dev = x.device
    yy, xx = torch.meshgrid(torch.arange(b, device=dev) - b // 2, torch.arange(b, device=dev) - b // 2, indexing="ij")
    msk = ((xx ** 2 + yy ** 2) < (radius * b) ** 2).float()
    fy = torch.fft.fftfreq(b, device=dev)[:, None]
    fx = torch.fft.rfftfreq(b, device=dev)[None]
    lp = torch.exp(-((fx ** 2 + fy ** 2) / (apix / lowpass_a) ** 2))
    x = torch.fft.irfft2(torch.fft.rfft2(x) * lp, s=(b, b)) * msk
    x = x - (x.sum((-1, -2), keepdim=True) / msk.sum()) * msk
    return x / x.norm(dim=(-1, -2), keepdim=True).clamp_min(1e-12)


def _to_grid(c: torch.Tensor, capix: float, b: int, apix: float) -> torch.Tensor:
    """Class images (K, bc, bc) at capix brought to the map's grid (b at apix): Fourier resized, then cut or padded."""
    from .engine import ft_resize
    bc = c.shape[-1]
    nb = max(2, int(round(bc * capix / apix)))
    if nb != bc:                        # resized about the centre pixel bc // 2 (a resize keeps pixel 0 in place)
        c = torch.roll(c, (-(bc // 2), -(bc // 2)), (-2, -1))
        c = torch.roll(torch.fft.irfft2(ft_resize(torch.fft.rfft2(c), nb), s=(nb, nb)), (nb // 2, nb // 2), (-2, -1))
    if nb > b:                          # the centre pixel nb // 2 at b // 2 (any parity of nb and b)
        o = nb // 2 - b // 2
        c = c[:, o:o + b, o:o + b]
    elif nb < b:
        o = b // 2 - nb // 2
        c = F.pad(c, [o, b - nb - o] * 2)
    return c


ANGULAR_FLOOR = 0.05     # _without_radial: an image whose angular part is below this share of its norm (0.25 % of its
                         # power) has no angular structure; its residual is not scaled up to unit norm


def _without_radial(x: torch.Tensor, *, return_power=False):
    """Images (n, b, b) minus their rotational average about the centre (b // 2; radii binned linearly between
    neighbouring integers, so a radial image leaves almost nothing), unit norm again: what is left is the part an
    in-plane rotation changes - a ball of the right size has none of it (mapcheck)."""
    y = radial_residual(x)
    # (an image with no angular structure stays ~0 instead of normalised float noise)
    floor = ANGULAR_FLOOR * x.norm(dim=(-1, -2), keepdim=True) + 1e-12
    if return_power:
        power = (y * y).sum((-1, -2))
    normalized = y / torch.maximum(y.norm(dim=(-1, -2), keepdim=True), floor)
    return (normalized, power) if return_power else normalized


def radial_residual(x: torch.Tensor) -> torch.Tensor:
    """Images (n, b, b) minus their rotational average about the centre (b // 2), not normalised: for a unit-norm
    image (_prepare) its squared norm is the share of the image's power that is angular structure."""
    b = x.shape[-1]
    dev = x.device
    c = torch.arange(b, device=dev, dtype=torch.float32) - b // 2
    r = torch.sqrt(c[:, None] ** 2 + c[None] ** 2).reshape(-1)
    r0 = r.floor().long()
    f = r - r0
    nb = math.ceil(math.sqrt(2) * (b // 2)) + 2  # bound the corner radius without a device sync
    flat = x.reshape(len(x), -1).float()
    n = torch.zeros(nb, device=dev).index_add_(0, r0, 1 - f).index_add_(0, r0 + 1, f)
    s = torch.zeros(len(x), nb, device=dev).index_add_(1, r0, flat * (1 - f)).index_add_(1, r0 + 1, flat * f)
    prof = s / n.clamp_min(1e-6)
    # Advanced indexing owns its result. Reuse it for interpolation without touching the input.
    mean = prof[:, r0].mul_(1 - f)
    mean.add_(prof[:, r0 + 1].mul_(f))
    return (flat - mean).reshape(x.shape)


def _image_tensor(data: np.ndarray | torch.Tensor, dev: torch.device | str) -> torch.Tensor:
    """Keep report inputs on the device, including between successive matches."""
    if torch.is_tensor(data):
        return data.to(device=dev, dtype=torch.float32)
    return torch.as_tensor(np.asarray(data, np.float32), device=dev)


def _projections(
    vol: np.ndarray | torch.Tensor, step_deg: float, dev: torch.device | str | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project a map on the shared viewing grid and return the corresponding angles."""
    from . import abinitio as ab
    from . import gpu
    dev = torch.device(dev or gpu.default())
    v = _image_tensor(vol, dev)
    b = v.shape[0]
    V = ab.Volume(b, dev)
    V.set_real(v)
    rot, tilt = ab.sphere_directions(step_deg)
    A = ab.euler_to_matrix(rot, tilt, torch.zeros_like(rot)).to(dev).float()
    P = torch.cat([torch.fft.irfft2(V.project(A[i:i + 512]), s=(b, b), norm="forward") for i in range(0, len(A), 512)])
    return P, rot, tilt


def angular_shares(vol, apix: float, lowpass_a: float = 18.0, step_deg: float = 30.0, radius: float = 0.45,
                   dev=None) -> np.ndarray:
    """The share of each projection's power (prepared as match prepares it) that is angular structure, for directions
    step_deg apart. On a map's spherical average it is the floor the grid and the projector leave in images of a
    perfectly radial map (mapcheck: 0.8 % on 32-voxel synthetic maps at 5 A/px), not structure of the particle."""
    P, _, _ = _projections(vol, step_deg, dev)
    b = P.shape[-1]
    y = radial_residual(_prepare(P, b, apix, lowpass_a, radius))
    return (y * y).sum((-1, -2)).cpu().numpy().astype(np.float64)


def _shift_indices(b: int, s: int, dev: torch.device | str) -> torch.Tensor:
    """Flat unshifted FFT indices in the centred search window, including clipped edges."""
    centre = b // 2
    axis = torch.arange(b)[centre - s:centre + s + 1]
    axis = (axis - centre) % b
    return (axis[:, None] * b + axis).flatten().to(dev)


def _shift_screen(
    P: torch.Tensor, C: torch.Tensor, radius: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare spatial dot products for the small, fixed report shift window."""
    from . import gpu
    from .engine import gpu_free
    b = P.shape[-1]
    if (b != 128 or radius != 4 or not 1 <= len(C) <= 32 or not 512 <= len(P) <= 2048
            or P.dtype != torch.float32 or C.dtype != torch.float32 or P.requires_grad or C.requires_grad
            or torch.are_deterministic_algorithms_enabled() or torch.is_autocast_enabled()
            or torch.get_float32_matmul_precision() != "highest"):
        return None
    if not gpu.sm80_or_newer(P.device) or gpu_free(P.device) < 1 << 30:
        return None
    # Circular translations of each rotated class, in _shift_indices order.
    axis = torch.arange(b, device=P.device)
    offsets = torch.arange(-radius, radius + 1, device=P.device)
    src = (axis[None, :] - offsets[:, None]) % b
    take = (src[:, None, :, None] * b + src[None, :, None, :]).flatten()
    return P.flatten(1).t(), take, P.norm(dim=(-1, -2)).amax()


def _screened_scores(
    screen: tuple[torch.Tensor, torch.Tensor, torch.Tensor], PF: torch.Tensor, rotated: torch.Tensor,
    shifts: torch.Tensor, best: torch.Tensor,
) -> torch.Tensor | None:
    """Discard distant candidates, then score the contenders with the usual inverse FFT."""
    projections, take, max_norm = screen
    b, K = rotated.shape[-1], len(rotated)
    shifted = rotated.flatten(1).index_select(1, take).reshape(-1, b * b)
    approx = (shifted @ projections).view(K, -1, len(PF)).amax(1)
    del shifted
    # 128² FP32 additions give gamma_n < 0.001. Allow four times that
    # times the norm product for dot and FFT roundoff. Both sides of a
    # comparison with the spatial maximum can round in opposite directions.
    margin = 0.004 * max_norm * rotated.norm(dim=(-1, -2))[:, None]
    cutoff = torch.maximum(best[:, None] - margin, approx.amax(1, keepdim=True) - 2 * margin)
    keep = (~(approx < cutoff)).nonzero()
    if len(keep) > approx.numel() // 4:
        return None  # dense ties, e.g. nearly spherical maps
    scores = torch.full_like(approx, -torch.inf)
    R = torch.fft.rfft2(rotated)
    for start in range(0, len(keep), 512):
        rows, cols = keep[start:start + 512].unbind(1)
        # Tiny cuFFT batches can select a different transform and round
        # differently. Pad the work only, never the list of candidates.
        pad = max(0, 64 - len(rows))
        ri, ci = (F.pad(rows, (0, pad)), F.pad(cols, (0, pad))) if pad else (rows, cols)
        prod = PF.index_select(0, ci) * R.index_select(0, ri).conj()
        cc = torch.fft.irfft2(prod, s=(b, b))
        scores[rows, cols] = cc[:len(rows)].flatten(1).index_select(1, shifts).amax(1)
        del prod, cc
    return scores


def match(vol, apix: float, classes, capix: float, step_deg: float = 4.0, psi_step_deg: float = 5.0,
          lowpass_a: float = 18.0, max_shift_px: int = 4, radius: float = 0.45, dev=None, nonradial: bool = False,
          *, _report=False) -> dict:
    """Each class average against the map's projections (directions about step_deg apart, in-plane angle every
    psi_step_deg, shifts up to +-max_shift_px): normalised correlation of the low-passed, masked images. Returns cc,
    rot / tilt (RELION, deg: the projection's direction), psi (deg), direction (K, 3) unit view vectors. nonradial:
    the images' rotational averages are taken out first (the cc of what a ball of the particle's size cannot match),
    and the result also holds the share of each image's power that is angular structure (radial_residual's squared
    norm): ang_class per class, ang_proj of the projection each class matched, ang_proj_median over all projections."""
    from . import gpu
    P, rot, tilt = _projections(vol, step_deg, dev)
    b, dev = P.shape[-1], P.device
    C = _to_grid(_image_tensor(classes, dev), capix, b, apix)
    P, C = _prepare(P, b, apix, lowpass_a, radius), _prepare(C, b, apix, lowpass_a, radius)
    ang = {}
    if nonradial:
        P, ang["ang_proj_all"] = _without_radial(P, return_power=True)
        C, ang["ang_class"] = _without_radial(C, return_power=True)
    screen = _shift_screen(P, C, max_shift_px) if _report else None
    PF = torch.fft.rfft2(P)
    del P
    K = len(C)
    best = torch.full((K,), -2.0, device=dev)
    bj = torch.zeros(K, dtype=torch.long, device=dev)
    bpsi = torch.zeros(K, device=dev)
    shifts = _shift_indices(b, max_shift_px, dev)
    angles = torch.arange(0.0, 360.0, psi_step_deg)
    matrices = []
    for th in map(math.radians, angles.tolist()):
        matrices.append([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0]])
    for a, M in zip(angles.to(dev).unbind(), torch.tensor(matrices, device=dev).unbind()):
        g = F.affine_grid(M[None].expand(K, 2, 3), (K, 1, b, b), align_corners=False)
        rotated = F.grid_sample(C[:, None], g, align_corners=False)[:, 0]
        scores = None
        if screen is not None:
            try:
                scores = _screened_scores(screen, PF, rotated, shifts, best)
            except gpu.OutOfMemoryError:
                screen = None
            if screen is None:
                gpu.release_after_oom()
        if scores is None:
            R = torch.fft.rfft2(rotated)
            del rotated
            rows = []
            for k in range(K):
                cc = torch.fft.irfft2(PF * R[k].conj(), s=(b, b))
                rows.append(cc.flatten(1).index_select(1, shifts).amax(1))
                del cc
            scores = torch.stack(rows)
        # Compare on device once per angle. Strict improvement keeps the first angle on ties.
        val, j = scores.max(1)
        better = val > best
        best = torch.where(better, val, best)
        bj = torch.where(better, j, bj)
        bpsi = torch.where(better, a, bpsi)
    j = bj.cpu()
    r_, t_ = rot[j].numpy(), tilt[j].numpy()
    d = np.stack([np.sin(np.radians(t_)) * np.cos(np.radians(r_)), np.sin(np.radians(t_)) * np.sin(np.radians(r_)),
                  np.cos(np.radians(t_))], 1)
    out = dict(cc=best.cpu().numpy().astype(np.float64), rot=r_, tilt=t_, psi=bpsi.cpu().numpy(), direction=d)
    if ang:                         # (nonradial: the share of each image's power that is angular structure)
        pa = ang["ang_proj_all"].cpu().numpy().astype(np.float64)
        out.update(ang_class=ang["ang_class"].cpu().numpy().astype(np.float64), ang_proj=pa[j.numpy()],
                   ang_proj_median=float(np.median(pa)))
    return out


def density_at(directions: np.ndarray, rot, tilt, sym: str = "C1", bin_deg: float = 10.0) -> np.ndarray:
    """A refinement's particle density at each direction, relative to uniform (1 = as many as uniform views would put
    there), every symmetry copy counted (rebalance._view_density)."""
    from .abinitio import symmetry_ops
    from .rebalance import _view_density
    B, _, counts, _ = _view_density(np.asarray(rot), np.asarray(tilt), sym, bin_deg, smooth_deg=0.0)
    n_copies = 2 * len(symmetry_ops(sym))
    uniform = len(np.asarray(rot)) * n_copies / len(B)
    d = np.asarray(directions, np.float64)
    k = np.argmax(np.concatenate([d, -d]) @ B.T, 1)[:len(d)]
    return counts[k] / max(uniform, 1e-9)


def report(project, map_ref, class2d, refinement=None, select=None, sym: str | None = None, **kw) -> list[dict]:
    """One row per class of a Class2D job against a map job's (or .mrc's) map: cls (1-based), particles, kept (by the
    Select job, if given), cc, view (rot, tilt, angle from the map's z axis), and with a refinement its relative
    particle density at that view (density_rel: < 0.25 = an under-filled direction). Sorted: rejected classes that
    fill under-filled views first, then by cc."""
    from .jobinputs import map_paths
    from .maputil import read_mrc
    if isinstance(map_ref, str) and map_ref.endswith(".mrc"):
        vol, apix = read_mrc(map_ref)
    else:
        mj = project.job(map_ref)
        paths = map_paths(mj, project=project)
        path = paths.get("map") or paths.get("masked")
        if not path:
            raise ValueError(f"{mj.name} holds no map")
        vol, apix = read_mrc(path)
    c = project.job(class2d)
    imgs, capix = read_mrc(c.find("classes.mrcs"))
    pops = np.bincount(project.table(c, "particles").read(["cls"])["cls"], minlength=len(imgs))
    m = match(vol, apix, imgs, capix, **kw)
    kept = None
    if select is not None:
        kept = set(int(k) for k in project.job(select).params.get("classes") or [])
    dens = None
    if refinement is not None:
        from .jobs import refinement_poses
        rj = project.job(refinement)
        p = refinement_poses(project, rj)
        s_ = sym or str(project.summary_of(rj).get("sym") or rj.params.get("sym") or "C1")
        dens = density_at(m["direction"], p["rot"], p["tilt"], s_)
    rows = []
    for k in range(len(imgs)):
        t = float(m["tilt"][k])
        rows.append(dict(cls=k + 1, particles=int(pops[k]), kept=None if kept is None else (k + 1) in kept,
                         cc=round(float(m["cc"][k]), 3), rot=round(float(m["rot"][k]), 1), tilt=round(t, 1),
                         from_pole_deg=round(min(t, 180 - t), 1),
                         density_rel=None if dens is None else round(float(dens[k]), 3)))
    rows.sort(key=lambda r: (not (r["kept"] is False and r["density_rel"] is not None and r["density_rel"] < 0.25),
                             -r["cc"]))
    return rows

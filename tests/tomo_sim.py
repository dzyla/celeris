# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Simulated tilt series for the tomography tests: a phantom slab of gold-bead-like spheres and weaker blobs,
projected at known tilt axis and shifts (tomo_reconstruct.project_volume, RELION 5 geometry)."""
import numpy as np

from celeris.tomo_io import tilt_matrices
from celeris.tomo_reconstruct import project_volume


def sphere(vol, c, r, value):
    nz, ny, nx = vol.shape
    z, y, x = np.ogrid[:nz, :ny, :nx]
    d = np.sqrt((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
    vol += value * np.clip(r + 0.5 - d, 0, 1)


def phantom(shape=(40, 128, 128), n_beads=24, n_blobs=60, bead_r=5.0, seed=0):
    """(nz, ny, nx) volume: beads (radius bead_r px, density 1) and blobs (radius 2-6 px, density 0.15) inside a
    slab, a little above and below the middle."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    vol = np.zeros(shape, np.float32)
    for _ in range(n_blobs):
        sphere(vol, (rng.uniform(10, nx - 10), rng.uniform(10, ny - 10), rng.uniform(8, nz - 8)), rng.uniform(2, 6), 0.15)
    beads = []
    for _ in range(n_beads):
        c = (rng.uniform(16, nx - 16), rng.uniform(16, ny - 16), rng.uniform(8, nz - 8))
        sphere(vol, c, bead_r, 1.0)
        beads.append(c)
    return vol, np.array(beads)


def tilt_series(vol, apix, tilts, psi, shifts_a, image_shape, noise=0.0, seed=1):
    """Projections (T, h, w) of vol (dark = dense: the images are minus the line integral, as in a micrograph) plus
    Gaussian noise of `noise` x the projections' standard deviation."""
    A = tilt_matrices(np.zeros(len(tilts)), tilts, np.full(len(tilts), psi))
    ims = -project_volume(vol, apix, A, shifts_a, image_shape)
    if noise:
        rng = np.random.default_rng(seed)
        ims = ims + rng.normal(0, noise * ims.std(), ims.shape).astype(np.float32)
    return ims, A


def ctf_gradient_series(ims, apix, A, shifts_a, ctfs, optics, hand, levels=96):
    """Tilt images (T, h, w) multiplied by a CTF whose defocus follows the tilted specimen plane: the pixel at p (Å
    from the image centre) sees the plane z = 0 at camera height z_c (the ray A^T (p - s, z_c) meets z = 0), its
    defocus is ctfs[t] (u, v, angle at the image centre) + hand (z_c(p) - z_c(0)) (RELION's rlnTomoHand). Each pixel
    takes the image filtered at the nearest of `levels` defocus values spanning the tilt's range (a model independent
    of tomo_reconstruct's strips)."""
    import torch
    from celeris.tomo_reconstruct import ctf_image, freq_grid
    T, h, w = ims.shape
    ys = (np.arange(h) - h // 2) * apix
    xs = (np.arange(w) - w // 2) * apix
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    ky, kx = freq_grid(h, w, apix, apix, "cpu")
    out = np.zeros_like(ims)
    for t in range(T):
        a = np.asarray(A[t], np.float64)

        def zc(px, py):
            qx, qy = px - shifts_a[t][0], py - shifts_a[t][1]
            return -(a[0, 2] * qx + a[1, 2] * qy) / a[2, 2]
        dz = hand * (zc(X, Y) - zc(0.0, 0.0))
        lv = np.linspace(dz.min(), dz.max(), levels) if dz.max() > dz.min() else np.array([0.0])
        pick = np.abs(dz[..., None] - lv).argmin(-1)
        F = torch.fft.rfft2(torch.as_tensor(ims[t], dtype=torch.float32))
        for j, d in enumerate(lv):
            c = ctf_image(ky, kx, float(ctfs[t][0] + d), float(ctfs[t][1] + d), float(ctfs[t][2]), optics)
            img = torch.fft.irfft2(F * c, s=(h, w)).numpy()
            out[t][pick == j] = img[pick == j]
    return out


def warp_image(img, apix, field):
    """img (h, w) with its content moved by field(x_px, y_px) -> (dx, dy) Å (arrays of the pixel grid): out(r) =
    img(r - d(r) / apix), bicubic."""
    import torch
    h, w = img.shape
    y, x = np.mgrid[:h, :w].astype(np.float64)
    dx, dy = field(x, y)
    sx, sy = x - np.asarray(dx) / apix, y - np.asarray(dy) / apix
    g = torch.as_tensor(np.stack([2 * sx / (w - 1) - 1, 2 * sy / (h - 1) - 1], -1)[None], dtype=torch.float32)
    out = torch.nn.functional.grid_sample(torch.as_tensor(img, dtype=torch.float32)[None, None], g, mode="bicubic",
                                          padding_mode="border", align_corners=True)
    return out[0, 0].numpy()

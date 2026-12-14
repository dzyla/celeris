# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Does the helical screw average (helical.symmetrize_helical) carry content two half maps share inside a band past its
edge? Synthetic, CPU or GPU, a few minutes at box 96.

    CELERIS_DEVICE=cpu python scripts/helical_screw_mechanism.py [--box 96] [--apix 1.2] [--cut 4] [--seed 0] [--out F]

Halves = S + c N + n_i: S the helix of scripts/helical_fsc_truth.py low-passed with a hard spherical edge at --cut, N a
shared band-limited map that is not helical (white noise low-passed the same way), n_i each half's own white noise
(0.3 x S's sd, all frequencies). Each half is screw-averaged; "alone" = the plain FSC, in the helical FSC mask, of the
two averaged halves' content past edge + 1 (high-passed BEFORE the mask), shells +2 .. +7 past the cut. Rows: the
screw average as shipped (slab weights) with c = 0 / 0.3 / 1, the twist off by 0.3 deg, slab edges 16 and 2 px,
in-plane oversampling 3; C1 without any screw average; and an experimental equal-weight average (every output voxel
the mean of the same copies |k rise| <= the slab's half thickness of the whole, face-tapered box; not shipped).
Input check: the share of each input's power past the cut (S and N: 0 by construction).
records/benchmarks/helical-rerun.md; record records/data/helical-rerun.json."""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from celeris import gpu  # noqa: E402
from celeris import helical as hx  # noqa: E402
from celeris.abinitio import _fsc_shells, _fsc_spectra  # noqa: E402
import helical_fsc_truth as T  # noqa: E402
from public_record import public_arguments  # noqa: E402


def even_average(vol, apix, rise_a, twist_deg, half_px):
    """Experimental: the equal-weight mean of the screw copies |k rise| <= half_px of the face-tapered whole box."""
    bz, by, bx = vol.shape
    rp = rise_a / apix
    ks = [k for k in range(-int(half_px / rp) - 1, int(half_px / rp) + 2) if abs(k * rp) <= half_px]
    nu = torch.fft.fftfreq(bz, device=vol.device)[:, None, None]
    FV = torch.fft.fft(vol, dim=0)
    out = torch.zeros_like(vol)
    for k in ks:
        sh = torch.fft.ifft(FV * torch.exp(-2j * math.pi * nu * k * rp), dim=0).real
        g = hx._rotation_grid(by, bx, torch.tensor([k * twist_deg], device=vol.device), vol.device, 1)
        out += F.grid_sample(sh[None], g, mode="bicubic", padding_mode="zeros", align_corners=False)[0]
    return out / len(ks)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--box", type=int, default=96)
    ap.add_argument("--apix", type=float, default=1.2)
    ap.add_argument("--cut", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    b, apix, cut = a.box, a.apix, a.cut
    dev = gpu.default()
    box_a = b * apix
    k = torch.fft.fftfreq(b, d=apix, device=dev)
    kz = torch.fft.rfftfreq(b, d=apix, device=dev)
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    lp = lambda x: torch.fft.irfftn(torch.fft.rfftn(x) * (kk <= 1 / cut), s=x.shape)       # noqa: E731

    def past_power(x):              # the share of a map's power past the cut
        P = torch.fft.rfftn(x).abs() ** 2
        return round(float(P[kk > 1 / cut].sum() / P.sum()), 6)
    S = lp(T.truth_map(b, apix, dev))
    S = S / S.std()
    _, fm = hx.helical_masks(b, apix, 45.0, 0.0, 0.3, dev)
    sh, m, full = _fsc_shells(b, dev)
    ke = int(math.floor(box_a / cut)) + 1

    def alone(x1, x2):
        F1, F2 = torch.fft.rfftn(x1), torch.fft.rfftn(x2)
        keep = full >= ke + 1
        y1 = torch.fft.irfftn(torch.where(keep, F1, 0 * F1), s=x1.shape) * fm
        y2 = torch.fft.irfftn(torch.where(keep, F2, 0 * F2), s=x2.shape) * fm
        f = _fsc_spectra(torch.fft.rfftn(y1), torch.fft.rfftn(y2), sh, m)
        return [round(float(f[i]), 3) for i in range(ke + 1, ke + 7)]
    N = lp(torch.randn(b, b, b, device=dev))
    N = N / N.std()
    noise0 = 0.3 * torch.randn(b, b, b, device=dev)
    rows = {}
    checks = dict(S_past_cut=past_power(S), N_past_cut=past_power(N), noise_past_cut=past_power(noise0))
    print("input power past the cut:", checks, flush=True)

    def run(name, c_nh, twist=T.TWIST, sym=None, **kw):
        n1, n2 = 0.3 * torch.randn(b, b, b, device=dev), 0.3 * torch.randn(b, b, b, device=dev)
        h1, h2 = S + c_nh * N + n1, S + c_nh * N + n2
        f = sym or (lambda h: hx.symmetrize_helical(h, apix, T.RISE, twist, "C1", 0.3, **kw))
        rows[name] = alone(f(h1), f(h2))
        print(f"{name:40s} alone +2..+7 {rows[name]}", flush=True)
    run("slab, S only", 0.0)
    run("slab, S + shared non-helical 0.3", 0.3)
    run("slab, S + shared non-helical 1.0", 1.0)
    run("slab, S only, twist off by 0.3 deg", 0.0, twist=T.TWIST + 0.3)
    run("slab, S + nh 1.0, edge 16 px", 1.0, edge_px=16.0)
    run("slab, S + nh 1.0, edge 2 px", 1.0, edge_px=2.0)
    run("slab, S + nh 1.0, oversample 3", 1.0, oversample=3)
    run("C1, no screw average, S + nh 1.0", 1.0, sym=lambda h: h)
    ev = lambda h: even_average(h, apix, T.RISE, T.TWIST, 0.15 * b)       # noqa: E731
    run("even weights (experimental), S only", 0.0, sym=ev)
    run("even weights (experimental), S + nh 1.0", 1.0, sym=ev)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(script="scripts/helical_screw_mechanism.py", arguments=public_arguments(a),
                           input_power_past_cut=checks, alone_plus2_to_7=rows), f, indent=1)


if __name__ == "__main__":
    main()

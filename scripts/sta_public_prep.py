# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Scoring frame of a public STA benchmark (records/benchmarks/sta-public.md): a deposited map's half
maps on the comparison grid, the common mask, and an independent model docked once into the frame.

    python scripts/sta_public_prep.py --half1 EMD_half_1.map[.gz] --half2 EMD_half_2.map[.gz] --out DIR \
        --model MODEL.cif [--apix 1.7005 --box 190] [--mask MASK.mrc | --mask-volume 2.96e6] [--case B]

- frame: the two halves resampled (exact Fourier crop / pad, voltools.resample) to --apix and windowed to --box
  (0: as deposited) -> DIR/frame_half1.mrc, frame_half2.mrc.
- mask: --mask given -> checked against the frame (correlation of the mask with the frame average low-passed to 15 A,
  and the shift that maximises it; a shift > 2 A is reported, the mask is not moved here) and copied to DIR/mask.mrc;
  --mask-volume V -> the frame average low-passed to 15 A, binarised at the level enclosing V A^3, extended 3 px, soft
  edge 6 px (raised cosine) -> DIR/mask.mrc.
- model: docked once (rigid + pixel scale, scripts/denmod_eval.dock) into the frame average in the mask ->
  DIR/model_docked.cif; the frame's own map-model FSC is printed.
- DIR/prep.json: the numbers above (public arguments only).
"""
import argparse
import gzip
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402
from denmod_eval import band_mean, dock  # noqa: E402
from celeris import gpu, modelval, voltools  # noqa: E402
from celeris.abinitio import fsc_maps  # noqa: E402
from celeris.maputil import fsc_crossing, read_mrc, write_mrc  # noqa: E402


def read_any(path):
    if path.endswith(".gz"):
        with gzip.open(path) as src, tempfile.NamedTemporaryFile(suffix=".mrc", delete=False) as dst:
            shutil.copyfileobj(src, dst)
        try:
            return read_mrc(dst.name)
        finally:
            os.unlink(dst.name)
    return read_mrc(path)


def lowpass(v, apix, res_a):
    n = v.shape[0]
    f = torch.fft.rfftn(v)
    k = [torch.fft.fftfreq(n, d=apix, device=v.device)] * 2 + [torch.fft.rfftfreq(n, d=apix, device=v.device)]
    kz, ky, kx = torch.meshgrid(*k, indexing="ij")
    r = torch.sqrt(kx ** 2 + ky ** 2 + kz ** 2)
    return torch.fft.irfftn(f * torch.exp(-(r * res_a) ** 2 * 2.0), s=v.shape)


def soft_mask(binary, extend_px, soft_px):
    import scipy.ndimage as ndi
    b = binary.astype(bool)
    if extend_px:
        b = ndi.binary_dilation(b, iterations=int(extend_px))
    d = ndi.distance_transform_edt(~b)
    m = np.where(b, 1.0, np.where(d <= soft_px, 0.5 + 0.5 * np.cos(np.pi * d / soft_px), 0.0))
    return m.astype(np.float32)


def refine_rigid(model, avg, mask, apix, n, dev, lo_a=8.0, hi_a=3.5):
    """The docked model refined locally (rotation about its centre, shift, pixel scale about the box centre) by
    coordinate descent on the mean FSC lo_a-hi_a of frame average and model map in the model's mask (3 A, the
    scorer's map-model measure); steps halved
    when no move helps (0.5 deg / 0.5 A / 0.004 down to 1/8 of those)."""
    from dataclasses import replace
    from scipy.spatial.transform import Rotation
    box_a = n * apix

    def pose(p):
        c = model.xyz.mean(0)
        R = Rotation.from_rotvec(np.radians(p[:3])).as_matrix()
        x = (model.xyz - c) @ R.T + c + p[3:6]
        ctr = (n // 2) * apix
        return (x - ctr) * p[6] + ctr

    def score(p):
        m2 = replace(model, xyz=pose(p))
        mv = modelval.model_map(m2, n, apix, (0.0, 0.0, 0.0), dev=dev)
        mm = modelval.model_mask(m2, n, apix, (0.0, 0.0, 0.0), 3.0, dev=dev)
        return band_mean(fsc_maps(avg * mm, mv * mm).cpu().numpy(), box_a, lo_a, hi_a)

    p = np.array([0, 0, 0, 0, 0, 0, 1.0])
    step = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.004])
    best = s0 = score(p)
    for _ in range(4):
        moved = True
        while moved:
            moved = False
            for i in range(7):
                for sgn in (1, -1):
                    q = p.copy()
                    q[i] += sgn * step[i]
                    v = score(q)
                    if v > best + 1e-5:
                        p, best, moved = q, v, True
                        break
        step = step / 2
    print(f"[dock refine] mean FSC {lo_a:g}-{hi_a:g} A {s0:.4f} -> {best:.4f}, rotvec {p[:3].round(3)} deg, "
          f"shift {p[3:6].round(3)} A, scale {p[6]:.4f}", flush=True)
    return replace(model, xyz=pose(p)), dict(fsc_before=round(s0, 4), fsc_after=round(best, 4),
                                             rotvec_deg=p[:3].round(3).tolist(), shift_a=p[3:6].round(3).tolist(),
                                             scale=round(float(p[6]), 4))


def main(argv=None):
    a_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a_.add_argument("--half1", required=True)
    a_.add_argument("--half2", required=True)
    a_.add_argument("--out", required=True)
    a_.add_argument("--model", required=True)
    a_.add_argument("--apix", type=float, default=0.0)
    a_.add_argument("--box", type=int, default=0)
    a_.add_argument("--mask", default="")
    a_.add_argument("--mask-volume", type=float, default=0.0)
    a_.add_argument("--case", default="")
    a_.add_argument("--flip-hand", action="store_true", help="mirror the deposited halves (z) first: for a deposited map "
                    "whose hand is opposite to the model's")
    a = a_.parse_args(argv)
    dev = gpu.default()
    os.makedirs(a.out, exist_ok=True)
    rec = dict(arguments=public_arguments(a, case=a.case))
    halves = []
    for k, p in ((1, a.half1), (2, a.half2)):
        v, ap = read_any(p)
        ap = float(ap)
        rec["deposited_apix"], rec["deposited_box"] = ap, int(v.shape[0])
        t = torch.as_tensor(np.asarray(v, np.float32), device=dev)
        if a.flip_hand:
            t = torch.flip(t, dims=(0,))
        rec["flip_hand"] = bool(a.flip_hand)
        if a.apix and abs(a.apix - ap) > 1e-4 or a.box:
            t, ap = voltools.resample(t, ap, a.apix or ap, a.box, dev=dev)
            t = t.float()
        halves.append(t)
        write_mrc(os.path.join(a.out, f"frame_half{k}.mrc"), t.cpu().numpy(), ap)
    apix = ap
    n = halves[0].shape[0]
    rec.update(apix=round(apix, 5), box=n)
    avg = 0.5 * (halves[0] + halves[1])
    lp = lowpass(avg, apix, 15.0)
    if a.mask:
        m, map_ = read_mrc(a.mask)
        m = torch.as_tensor(np.asarray(m, np.float32), device=dev)
        if m.shape[0] != n:
            raise SystemExit(f"mask box {m.shape[0]} != frame box {n}")
        cc = float(((m - m.mean()) * (lp - lp.mean())).sum() / ((m - m.mean()).norm() * (lp - lp.mean()).norm()))
        F = torch.fft.rfftn(m) * torch.conj(torch.fft.rfftn(lp))
        xc = torch.fft.irfftn(F, s=m.shape)
        idx = np.unravel_index(int(torch.argmax(xc)), xc.shape)
        sh = [((i + n // 2) % n - n // 2) * apix for i in idx]
        rec["mask_check"] = dict(cc_with_frame_15A=round(cc, 4), best_shift_a=[round(x, 2) for x in sh])
        shutil.copy(a.mask, os.path.join(a.out, "mask.mrc"))
        mask = m
    else:
        v = lp.cpu().numpy()
        order = np.sort(v.ravel())[::-1]
        nvox = int(round(a.mask_volume / apix ** 3))
        thr = float(order[min(nvox, order.size - 1)])
        mk = soft_mask(v > thr, 3, 6)
        write_mrc(os.path.join(a.out, "mask.mrc"), mk, apix)
        rec["mask_made"] = dict(threshold=thr, binary_voxels=nvox, volume_a3=a.mask_volume,
                                soft_volume_a3=round(float(mk.sum()) * apix ** 3, 0))
        mask = torch.as_tensor(mk, device=dev)
    mdl = modelval.read_model(a.model)
    docked = dock(mdl, avg.cpu().numpy(), apix, mask=mask.cpu().numpy(), log=print)
    docked, rec["dock_refine"] = refine_rigid(docked, avg, mask, apix, n, dev)
    modelval.write_cif(os.path.join(a.out, "model_docked.cif"), docked)
    mm = modelval.model_map(docked, n, apix, (0.0, 0.0, 0.0), dev=dev)
    mmask = modelval.model_mask(docked, n, apix, (0.0, 0.0, 0.0), 3.0, dev=dev)
    f = fsc_maps(avg * mmask, mm * mmask).cpu().numpy()
    box_a = n * apix
    rec["frame_model"] = dict(fsc05=round(box_a / max(fsc_crossing(f, 0.5), 1e-6), 3),
                              **{f"fsc_{lo}-{hi}": round(band_mean(f, box_a, lo, hi), 4)
                                 for lo, hi in ((8, 6), (6, 4.5), (4.5, 3.5), (6, 4))})
    print(json.dumps(rec, indent=1))
    json.dump(rec, open(os.path.join(a.out, "prep.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

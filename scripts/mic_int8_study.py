# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Compact micrographs (micstore.py): size and quantisation error on real micrographs.

For every micrograph of a folder (every k-th, --n of them): the size of the float16 / float32 MRC, of zstd on the
float16 / float32 bytes, of the int8 codes at several step divisors (step = weakest shell level / divisor) with zstd
levels 1 / 3 / 19, of int16, of the codes after a delta along x, and the entropy of the codes; the quantisation error as
a share of the noise and, per shell to Nyquist, as a share of the micrograph's power in that shell; and the same ratio
at Fourier-cropped (binned) sizes. The record keeps an anonymous case ID, no paths.

    python scripts/mic_int8_study.py --case M1 --mics DIR --n 12 --out record.json
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402


def zs(b, level=3):
    import imagecodecs as ic
    return len(ic.zstd_encode(b, level=level))


def shell_power(x, nshell=10):
    ny, nx = x.shape
    k = np.hypot(np.fft.fftfreq(ny)[:, None], np.fft.rfftfreq(nx)[None, :]) / 0.5
    s = np.floor(k * nshell).astype(np.int64)
    s[k >= 1] = -1
    F = np.fft.rfft2(x)
    P = ((F.real ** 2 + F.imag ** 2) / x.size).reshape(-1)
    m = s.reshape(-1) >= 0
    return np.bincount(s.reshape(-1)[m], P[m], minlength=nshell) / np.maximum(np.bincount(s.reshape(-1)[m], minlength=nshell), 1)


def fourier_crop(x, b):
    import torch
    ny, nx = x.shape
    my, mx = ny // b // 2 * 2, nx // b // 2 * 2
    F = torch.fft.fftshift(torch.fft.fft2(torch.from_numpy(x)))
    cy, cx = ny // 2, nx // 2
    G = F[cy - my // 2:cy + my // 2, cx - mx // 2:cx + mx // 2]
    return (torch.fft.ifft2(torch.fft.ifftshift(G)).real * (my * mx) / (ny * nx)).numpy().astype(np.float32)


def one(path, divisors):
    from celeris import micstore as ms
    from celeris.maputil import read_mrc_micrograph
    x = read_mrc_micrograph(path)[0].astype(np.float32)
    n = x.size
    r = dict(pixels=n, f16_mrc=n * 2, f32_mrc=n * 4, f16_zstd3=zs(x.astype(np.float16).tobytes()), f32_zstd3=zs(x.tobytes()),
             f16_shuffle_zstd3=zs(np.ascontiguousarray(x.astype(np.float16).view(np.uint8).reshape(-1, 2).T).tobytes()))
    P = shell_power(x)
    r["shell_power_over_weakest"] = (P / P[1:].min()).tolist()
    for D in divisors:
        e = ms.encode(x, D)
        y = ms.decode_np(e.q, e.step, e.offset, e.exc_idx, e.exc_val)
        err = y - x
        d = dict(step=e.step, exceptions=int(len(e.exc_idx)), err_rms_over_std=float(err.std() / x.std()),
                 shell_err_over_signal=(shell_power(err) / P).tolist(), zstd1=zs(e.q.tobytes(), 1), zstd3=zs(e.q.tobytes(), 3),
                 zstd19=zs(e.q.tobytes(), 19),
                 delta_x_zstd3=zs(np.diff(e.q.astype(np.int16), axis=1, prepend=0).astype(np.int8).tobytes()))
        c = np.bincount(e.q.reshape(-1).astype(np.int16) + 128)
        p = c[c > 0] / n
        d["entropy_bytes"] = float(-(p * np.log2(p)).sum() * n / 8)
        r[f"D{D}"] = d
    q16 = np.clip(np.round((x - x.mean()) / (np.sqrt(P[1:].min()) / 256)), -32767, 32767).astype(np.int16)
    r["int16_s256_shuffle_zstd3"] = zs(np.ascontiguousarray(q16.view(np.uint8).reshape(-1, 2).T).tobytes())
    r["binned"] = {}
    for b in (2, 4, 8):
        y = fourier_crop(x, b)
        e = ms.encode(y, 16)
        r["binned"][b] = dict(f16=y.size * 2, int8_zstd3=zs(e.q.tobytes()), err_rms_over_std=e.rms_error / float(y.std()))
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", required=True, help="anonymous case ID written to the record")
    ap.add_argument("--mics", required=True, help="folder of .mrc micrographs (searched below it)")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--divisors", default="4,8,16,32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fs = sorted(glob.glob(os.path.join(a.mics, "**", "*.mrc"), recursive=True))
    fs = fs[::max(1, len(fs) // a.n)][:a.n]
    res = [one(f, [int(v) for v in a.divisors.split(",")]) for f in fs]
    with open(a.out, "w") as f:
        json.dump(dict(arguments=public_arguments(a, a.case), micrographs=len(res), results=res), f)


if __name__ == "__main__":
    main()

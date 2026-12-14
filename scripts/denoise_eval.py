# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Measure the Denoise job (celeris/denoise.py) on real data and draw raw / denoised pictures.

    # micrographs: a project with the movies imported in place, MotionCtf (keep_halves -1) and Denoise jobs
    python scripts/denoise_eval.py mics ROOT --movies '/data/Movies/*.tiff' --apix 0.885 --dose 30.6 --kv 200 \
        --cs 1.4 --gain /data/Movies/gain.mrc [--flip-y] [--set apix_a=3 time_s=150 ...] [--n 24]
    # the same micrographs, a second Denoise job with other settings (e.g. another pixel or training time)
    python scripts/denoise_eval.py again ROOT --set apix_a=2 [--network JOB]
    # tomograms: a Denoise job on a TomoReconstruct job of an existing project (its half tomograms)
    python scripts/denoise_eval.py tomos ROOT --tomograms 2 [--set time_s=300 ...]
    # inference from the full sum vs the mean of the two half predictions, on held-out items, against a synthetic
    # truth: the honest choice needs a known answer (scripts only)
    python scripts/denoise_eval.py inference
    # pictures: raw (and low-passed) beside denoised, crops at full working size
    python scripts/denoise_eval.py picture ROOT --job N --out picture.png [--item NAME]

Numbers printed: training time, time per item, held-out error ratio (E|D(h1) - truth|^2 / E|noise|^2, estimated from the
other half: denoise.heldout_scores), FRC bands.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _settings(pairs):
    out = {}
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out


def _report(p, j):
    s = p.summary_of(p.job(j.id))
    h = s.get("heldout") or {}
    tr = s.get("training") or {}
    print(json.dumps(dict(job=p.job(j.id).name, status=p.job(j.id).status, denoised=s.get("denoised"),
                          apix=s.get("apix"), train_seconds=s.get("train_seconds"), steps=tr.get("steps"),
                          training_items=tr.get("items"), seconds_per_item=s.get("seconds_per_item"),
                          error_ratio=h.get("error_ratio"), gain_db=h.get("gain_db"), items=h.get("items"),
                          frc_low=h.get("frc_low"), frc_mid=h.get("frc_mid"), bands=h.get("bands"),
                          inference=s.get("inference")), indent=1))


def cmd_mics(a):
    from celeris import scheduler
    from celeris.moviejobs import ImportSettings, import_job
    from celeris.project import Project
    p = Project(a.root)
    files = sorted(glob.glob(a.movies))[: a.n or None]
    imp = import_job(p, ImportSettings(movies=a.movies)) if not a.n else None
    if imp is None:
        imp = p.import_movies(files, label="movies")
        p.set_status(imp, "finished", dict(movies=len(files)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id),
                             dict(apix=a.apix, dose_total=a.dose, kv=a.kv, cs_mm=a.cs, gain=a.gain or "",
                                  flip_y=a.flip_y, keep_halves=-1, figures="none", dtype="float16"))
    t0 = time.time()
    scheduler.run_job(p, mc)
    print(f"MotionCtf {p.job(mc.id).status} in {time.time() - t0:.0f} s")
    dj = scheduler.queue_job(p, "Denoise", dict(micrographs=mc.id), _settings(a.set))
    scheduler.run_job(p, dj)
    _report(p, dj)


def cmd_again(a):
    from celeris import scheduler
    from celeris.project import Project
    p = Project(a.root)
    jobs = p.jobs()
    if a.tomograms:
        ins = dict(tomograms=int(a.tomograms))
    else:
        mc = int(jobs[jobs["type"] == "MotionCtf"]["id"].max())
        ins = dict(micrographs=mc)
    st = _settings(a.set)
    if a.network:
        st["network"] = int(a.network)
    dj = scheduler.queue_job(p, "Denoise", ins, st, a.label or "")
    t0 = time.time()
    scheduler.run_job(p, dj)
    print(f"Denoise in {time.time() - t0:.0f} s")
    _report(p, dj)


def cmd_tomos(a):
    a.network = getattr(a, "network", 0)
    cmd_again(a)


def cmd_picture(a):
    """Raw (low-passed to 20 Å, as the micrograph panel's default), raw unfiltered and denoised side by side: a whole
    micrograph / central tomogram slab and a crop at the working pixel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mrcfile
    import torch
    from celeris import denoise as dn
    from celeris.project import Project
    p = Project(a.root)
    j = p.job(a.job)
    src = dn.source_of(p, j)
    keys = sorted(src.done(), key=str)
    k = next((x for x in keys if src.name(x) == a.item), keys[0]) if a.item else keys[len(keys) // 2]
    with mrcfile.open(src.out_path(k), permissive=True) as f:
        den = np.asarray(f.data, np.float32)
        apix = float(f.voxel_size.x)
    raw, _, _ = src.full(k, apix, torch.device("cpu"))
    raw = raw.cpu().numpy()
    if src.dim == 3:
        z = den.shape[0] // 2
        den, raw = den[z - 2:z + 3].mean(0), raw[z - 2:z + 3].mean(0)

    def lowpass(x, res):
        f = np.fft.rfft2(x)
        ky = np.fft.fftfreq(x.shape[0], apix)[:, None]
        kx = np.fft.rfftfreq(x.shape[1], apix)[None, :]
        return np.fft.irfft2(f * np.exp(-0.5 * (ky ** 2 + kx ** 2) * (res / 2.0) ** 2), x.shape)

    def show(ax, x, t):
        lo, hi = np.percentile(x, [0.5, 99.5])
        ax.imshow(np.clip((x - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="lanczos")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    c = min(a.crop, *raw.shape)
    y0, x0 = (raw.shape[0] - c) // 2, (raw.shape[1] - c) // 2
    lp = 20.0 if src.dim == 2 else 40.0
    fig, ax = plt.subplots(2, 3, figsize=(18, 12.5))
    for r, (sl, what) in enumerate(((np.s_[:, :], "whole"), (np.s_[y0:y0 + c, x0:x0 + c], f"{c} px crop"))):
        show(ax[r, 0], raw[sl], f"raw ({what}, {apix:.2f} Å)")
        show(ax[r, 1], lowpass(raw, lp)[sl], f"raw low-passed to {lp:g} Å")
        show(ax[r, 2], den[sl], "denoised (Noise2Noise)")
    fig.suptitle(f"{j.name} · {src.name(k)}", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(a.out, dpi=80)
    print(a.out)


def cmd_inference(a):
    """Full sum vs the mean of the two half predictions, against a synthetic truth (2D and 3D, the network trained on
    the halves): which input gives the denoised image closer to the truth."""
    import torch
    from celeris import denoise as dn
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
    from test_denoise import _pairs
    dev = torch.device(a.device)
    for dim, shape, n, width, steps, patch, batch in ((2, (512, 512), 6, 32, 1500, 128, 16),
                                                     (3, (64, 128, 128), 4, 16, 800, 48, 4)):
        data = _pairs(shape, n + 2, seed=10 + dim, n_blobs=400 if dim == 2 else 600)
        pairs, sig = [], []
        for s, e, o in data:
            en, on, st = dn.normalise_pair(e, o)
            pairs.append((en, on))
            sig.append(st["sigma_half"])
        torch.manual_seed(0)
        net = dn.UNet(dim, width, 3).to(dev)
        dn.train(net, pairs[:n], pairs[n:], dev, patch, batch, 0, steps=steps, log=print)
        res = dict(full=[], halves=[], half=[], raw_full=[])
        for (s, e, o), sg in zip(data[n:], sig[n:]):
            truth = (s - s.mean()) / sg
            en, on, _ = dn.normalise_pair(e, o)
            fn, _ = dn.normalise_full(e + o)
            m = lambda x: float(((x - truth) ** 2).mean())
            res["full"].append(m(dn.apply_net(net, fn, dev)))
            res["halves"].append(m(0.5 * (dn.apply_net(net, en, dev) + dn.apply_net(net, on, dev))))
            res["half"].append(m(dn.apply_net(net, en, dev)))
            res["raw_full"].append(m(fn))
        print(f"{dim}D mean squared error to the truth (half-noise units): " +
              ", ".join(f"{k} {np.mean(v):.4f}" for k, v in res.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mics")
    m.add_argument("root")
    m.add_argument("--movies", required=True)
    m.add_argument("--apix", type=float, required=True)
    m.add_argument("--dose", type=float, required=True)
    m.add_argument("--kv", type=float, default=300.0)
    m.add_argument("--cs", type=float, default=2.7)
    m.add_argument("--gain", default="")
    m.add_argument("--flip-y", action="store_true")
    m.add_argument("--n", type=int, default=0)
    m.add_argument("--set", nargs="*")
    g = sub.add_parser("again")
    g.add_argument("root")
    g.add_argument("--set", nargs="*")
    g.add_argument("--network", type=int, default=0)
    g.add_argument("--tomograms", type=int, default=0)
    g.add_argument("--label", default="")
    t = sub.add_parser("tomos")
    t.add_argument("root")
    t.add_argument("--tomograms", type=int, required=True)
    t.add_argument("--set", nargs="*")
    t.add_argument("--label", default="")
    pi = sub.add_parser("picture")
    pi.add_argument("root")
    pi.add_argument("--job", type=int, required=True)
    pi.add_argument("--out", required=True)
    pi.add_argument("--item", default="")
    pi.add_argument("--crop", type=int, default=400)
    i = sub.add_parser("inference")
    i.add_argument("--device", default="cuda")
    a = ap.parse_args()
    dict(mics=cmd_mics, again=cmd_again, tomos=cmd_tomos, picture=cmd_picture, inference=cmd_inference)[a.cmd](a)


if __name__ == "__main__":
    main()

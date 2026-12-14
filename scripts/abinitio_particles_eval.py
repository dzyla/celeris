# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ab initio from particles (random-start SGD, no 2D run) vs from 2D classes on one particle stack, scored against a
reference map.

usage: abinitio_particles_eval.py <particles> <reference.mrc> <outdir> --diameter D --max-res R [--sym C1] [--seeds 0,1,2]
           [--start particles|classes] [--K 30] [--subset N] [--stage sgd|full] [--rounds 40] [--batch 300,1000]
           [--res 0,15] [--eta 0.5] [--topk 8] [--shift 0] [--starts 1] [--max-hyp 5e4] [--tag x]
           [--junk F] [--noise X] [--offcentre A] [--direct-sym] [--drop F] [--mask reference_mask.mrc] [--per-start]

--start classes runs the existing path: Session 2D classification with K classes (all populated classes), then
abinitio.run. --stage sgd stops after the SGD map (quick checks of the schedule). Every seed's map goes through
compare_maps.py (rotation, hand and translation search). A line of JSON per run goes to <outdir>/results.jsonl: FSC 0.5 /
0.143 of the map against the reference, correlation at the fold search, half-map resolutions, time. A run counts as the
right fold in the summary at the end if its FSC 0.5 against the reference is finer than --right (default 30 A).
Harder versions of a stack, applied to the loaded spectra: --junk F replaces that share of the particles by themselves with
random phases (the same power, no structure); --noise X adds noise of X times the images' power (SNR / (1 + X)); --offcentre
A shifts every particle by a random distance of up to A angstroms.
--per-start (start particles, stage full, --starts > 1): every random start's map saved (RandomStart save_starts) and
each carried through the rest of the run on its own (start_map); a row per start too (start = k, the start-choice
record's fit / held-out views / agreement, the run's view coverage and directional FSC), scored like the run itself.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import mrcfile
import numpy as np
import torch

from celeris import abinitio as ab
from celeris import sgd3d
from celeris.session import Session
from celeris.sources import open_source

HERE = os.path.dirname(os.path.abspath(__file__))


def compare(path, ref, png, label, mask=""):
    env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE))
    r = subprocess.run([sys.executable, os.path.join(HERE, "compare_maps.py"), path, ref, png, label] + ([mask] if mask else []),
                       capture_output=True,
                       text=True, env=env)
    cc = re.search(r"coarse best cc ([\d.]+)", r.stdout)
    fs = re.search(r"FSC(?: \(masked\))?: 0.5 at ([\d.]+) A, 0.143 at ([\d.]+) A", r.stdout)
    if not fs:
        raise RuntimeError(r.stdout + r.stderr)
    return dict(cc=float(cc.group(1)), fsc05=float(fs.group(1)), fsc0143=float(fs.group(2)))


def perturb(clf, junk, noise, offcentre):
    """The loaded spectra in place: junk share with random phases, added noise, random shifts."""
    from celeris.engine import TWO_PI, freqs
    g = torch.Generator().manual_seed(9)
    d = clf.data
    dev = clf.dev
    b = clf.bmax
    fy, fx = freqs(b, dev)
    for i in range(0, clf.N, 2048):
        x = d[i:i + 2048].to(dev)
        x = torch.view_as_complex(x.float()) if clf.half else x
        n = len(x)
        if offcentre:
            r = offcentre * torch.rand(n, generator=g).sqrt().to(dev)
            th = TWO_PI * torch.rand(n, generator=g).to(dev)
            x = x * torch.exp(-1j * TWO_PI / clf.box_a * (fx[None, None, :] * (r * th.cos())[:, None, None]
                                                          + fy[None, :, None] * (r * th.sin())[:, None, None]))
        p = (x.abs() ** 2).mean()
        if noise:
            x = x + (noise * p / 2).sqrt() * torch.complex(torch.randn(x.shape, device=dev), torch.randn(x.shape, device=dev))
        if junk:
            bad = torch.rand(n, generator=g).to(dev) < junk
            ph = torch.exp(1j * TWO_PI * torch.rand(x[bad].shape, device=dev))
            x[bad] = x[bad] * ph
        out = torch.view_as_real(x).half() if clf.half else x
        d[i:i + 2048] = out.to(d.device)


def features(summ):
    """The run's wrong-map features: view coverage, directional FSC (anisotropy, cFAR, the cones' spread over noise)."""
    vc = summ.get("view_coverage") or {}
    df = summ.get("directional_fsc") or {}
    return dict(occupied=vc.get("occupied"), top10=vc.get("top10_share"), aniso=df.get("anisotropy"), cfar=df.get("cfar"),
                band_sd=df.get("band_sd"), noise_ratio=(df.get("noise_null") or {}).get("ratio"),
                resolution=summ.get("resolution_a"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("particles")
    p.add_argument("reference")
    p.add_argument("outdir")
    p.add_argument("--diameter", type=float, required=True)
    p.add_argument("--max-res", type=float, required=True)
    p.add_argument("--sym", default="C1")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--start", default="particles")
    p.add_argument("--K", type=int, default=30)
    p.add_argument("--subset", type=int, default=0)
    p.add_argument("--stage", default="full")
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--batch", default="300,1000")
    p.add_argument("--res", default="0,15")
    p.add_argument("--eta", type=float, default=0.5)
    p.add_argument("--topk", type=int, default=8)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--starts", type=int, default=1)
    p.add_argument("--max-hyp", type=float, default=5e4)
    p.add_argument("--right", type=float, default=30.0)
    p.add_argument("--tag", default="")
    p.add_argument("--drop", type=float, default=0.0)
    p.add_argument("--uids", default="")
    p.add_argument("--mask", default="")
    p.add_argument("--direct-sym", action="store_true")
    p.add_argument("--junk", type=float, default=0.0)
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--offcentre", type=float, default=0.0)
    p.add_argument("--per-start", action="store_true")
    a = p.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    a_star = os.path.abspath(a.particles)
    ref = os.path.abspath(a.reference)
    out = os.path.abspath(a.outdir)
    if os.path.isdir(a_star):                   # an Extract job's folder of a project
        from celeris.export import job_source
        src = job_source(a_star, uids=np.load(a.uids) if a.uids else None)
    else:
        os.chdir(os.path.dirname(a_star))
        src = open_source(a_star)
    b0, b1 = (int(x) for x in a.batch.split(","))
    r0, r1 = (float(x) for x in a.res.split(","))
    rs = sgd3d.RandomStart(rounds=a.rounds, batch_start=b0, batch_end=b1, res_start=r0, res_end=r1, eta=a.eta, topk=a.topk,
                           shift_a=a.shift, max_hyp=a.max_hyp, n_starts=a.starts, c1_first=not a.direct_sym,
                           drop=a.drop)
    if a.subset and a.subset < src.N:
        src.subset(np.sort(np.random.default_rng(0).permutation(src.N)[:a.subset]))
    ses = Session(os.path.join(out, "session"), log=lambda *x: None)
    t0 = time.time()
    kw = dict(image_mask_a=-1.0, nyquist_margin=1.0, max_c64_gb=1.5) if a.start == "particles" else {}
    ses.load(src, diameter=a.diameter, max_res=a.max_res, gpus="0", **kw)
    clf = ses.clf
    clf._wait_loaded(clf.N)
    clf.ensure_polarity()
    print(f"[load] {clf.N} particles, box {clf.bmax}, inverted {clf.flip}, {time.time() - t0:.0f} s", flush=True)
    if a.junk or a.noise or a.offcentre:
        perturb(clf, a.junk, a.noise, a.offcentre)
    t2d = 0.0
    if a.start == "classes":
        t0 = time.time()
        ses.classify("2d", K=a.K)
        t2d = time.time() - t0
        print(f"[2d] {t2d:.0f} s", flush=True)
    rows = []
    for seed in (int(x) for x in a.seeds.split(",")):
        d = os.path.join(out, f"{a.start}{a.tag}_{a.sym}_s{seed}")
        os.makedirs(d, exist_ok=True)
        prm = ab.AbinitioParams(sym=a.sym, seed=seed)
        t0 = time.time()
        if a.start == "classes":
            summ = ab.run(clf, ses.results["2d"], d, prm, log=print)
            path = os.path.join(d, "map_nomask.mrc")
        elif a.stage == "sgd":
            V = sgd3d._best_of_starts(clf, torch.arange(clf.N), a.sym, rs, seed, log=print)
            path = os.path.join(d, "sgd.mrc")
            with mrcfile.new(path, overwrite=True) as f:
                f.set_data(V.real().cpu().numpy().astype(np.float32))
                f.voxel_size = clf.box_a / V.b
            summ = dict()
        else:
            import dataclasses
            summ = sgd3d.run_particles(clf, d, prm, dataclasses.replace(rs, save_starts=bool(a.per_start)), log=print)
            path = os.path.join(d, "map_nomask.mrc")
            choice = dict(sgd3d._best_of_starts.last or {})
            if a.per_start:
                for k in range(1, len(choice.get("fits") or []) + 1):
                    dk = os.path.join(d, f"start{k}")
                    t1 = time.time()
                    sk = sgd3d.run_particles(clf, dk, prm, dataclasses.replace(rs, start_map=os.path.join(d, f"sgd_start_{k}.mrc")),
                                             log=print)
                    rk = dict(start=a.start, sym=a.sym, seed=seed, tag=a.tag, per_start=k, chosen=choice.get("chosen"),
                              rule=choice.get("rule"), fit=choice["fits"][k - 1],
                              heldout_views=(choice.get("views") or [None] * k)[k - 1],
                              agreement=((choice.get("agreement") or {}).get("agreement") or [None] * k)[k - 1],
                              seconds=round(time.time() - t1, 1), **features(sk),
                              **compare(os.path.join(dk, "map_nomask.mrc"), ref, os.path.join(dk, "cmp.png"),
                                        f"seed {seed} start {k}", a.mask))
                    print("RESULT", json.dumps(rk), flush=True)
                    with open(os.path.join(out, "results.jsonl"), "a") as f:
                        f.write(json.dumps(rk) + "\n")
        sec = time.time() - t0 + t2d
        row = dict(start=a.start, sym=a.sym, seed=seed, tag=a.tag, seconds=round(sec, 1), stage=a.stage, n=clf.N,
                   res_solvent=summ.get("resolution_solvent_mask_a"), res_unmasked=summ.get("resolution_unmasked_a"),
                   used=summ.get("particles_used"), views=(summ.get("view_coverage") or {}).get("occupied"),
                   **({"starts": dict(fits=choice.get("fits"), chosen=choice.get("chosen"), rule=choice.get("rule"),
                                      views=choice.get("views"), agreement=(choice.get("agreement") or {}).get("agreement"))}
                      if a.start == "particles" and a.stage == "full" else {}), **features(summ),
                   **compare(path, ref, os.path.join(d, "cmp.png"), f"{a.start} seed {seed}", a.mask))
        rows.append(row)
        print("RESULT", json.dumps(row), flush=True)
        with open(os.path.join(out, "results.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    ok = [r for r in rows if r["fsc05"] < a.right]
    print(f"SUMMARY {a.start} {a.sym}: right fold {len(ok)} / {len(rows)}; FSC 0.5 "
          f"{' '.join(str(r['fsc05']) for r in rows)} A; 0.143 {' '.join(str(r['fsc0143']) for r in rows)} A; time "
          f"{' '.join(str(round(r['seconds'])) for r in rows)} s")


if __name__ == "__main__":
    main()

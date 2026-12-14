# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Rare-class recovery, contamination, noise controls and full-engine comparisons.

PYTHONPATH=. python scripts/class2d_rare_benchmark.py --baseline-engine /tmp/engine-before.py \
    --fractions .001 .005 .01 .05 --seeds 0 1 2 --out /tmp/rare.json

Use --ctf, --coloured, --similar or --noise-only for separate stress tests.
Inputs are identical across engines, modes and starts for each fraction. Timings
include initialization and survival checks, exclude data loading and final nulls.
Synthetic evidence does not establish superiority to other cryo-EM packages.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from celeris import engine, gpu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from public_record import public_arguments  # noqa: E402


def synthetic(n=12000, fraction=.005, seed=31, noise=1.2, rare_noise=.6, ctf=False,
              coloured=False, similar=False, noise_only=False):
    """Known population, poses and independent noise; no reference is used to classify."""
    if n < 6 or not 0 < fraction < 1 or min(noise, rare_noise) <= 0:
        raise ValueError("positive noise, n >= 6 and 0 < rare fraction < 1 required")
    b, apix = 64, 4.
    g = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    rare = max(1, min(n - 2, round(n * fraction)))
    counts = [(n - rare) // 2, n - rare - (n - rare) // 2, rare]
    labels = np.repeat(np.arange(3), counts)
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    specs = [
        [(-8, 0, 3, 1), (0, 0, 3, 1), (8, 0, 3, 1), (8, 8, 3, 1)],
        [(-9, -6, 3, 1), (0, -6, 3, 1), (9, -6, 3, 1), (0, 4, 4, 1.2)],
        [(-7, 6, 5, 1.3), (7, 6, 3, .8), (0, -8, 2.5, 1)],
    ]
    bases = torch.stack([sum(a * torch.exp(-((x-cx)**2+(y-cy)**2)/(2*s*s))
                             for cx, cy, s, a in sp) for sp in specs])
    if similar:
        bases[2] = bases[0] + .8 * torch.exp(-((x+8)**2+(y-8)**2)/8)
    optics = engine.Optics(300., 2.7, .1, no_ctf=not ctf)
    params = np.zeros((n,6), np.float32)
    params[:,5] = 1
    if ctf:
        params[:,0] = rng.uniform(8000,25000,n)
        params[:,1] = params[:,0] + rng.uniform(-500,500,n)
        params[:,2] = rng.uniform(0,180,n)
    fy, fx = engine.freqs(b, "cpu")
    angles = torch.rand(n, generator=g) * 360
    offsets = (torch.rand(n,2,generator=g)-.5)*4
    images = torch.empty(n,b,b)
    colour = 1 + 2*torch.exp(-(fy[:,None]**2+fx[None]**2)/36)
    for start in range(0,n,256):
        j = slice(start,min(n,start+256))
        rot = F.grid_sample(bases[labels[j],None], engine.rot_grid(angles[j],b,b), align_corners=False)[:,0]
        phase = fy[:,None]*offsets[j,1,None,None] + fx[None]*offsets[j,0,None,None]
        ct = engine.ctf_2d(torch.from_numpy(params[j]),optics,fy,fx,b*apix)
        signal = torch.fft.irfft2(torch.fft.rfft2(rot)*ct*torch.exp(-2j*torch.pi/b*phase),s=(b,b))
        eps = torch.randn(signal.shape,generator=g)
        if coloured:
            eps = torch.fft.irfft2(torch.fft.rfft2(eps)*colour,s=(b,b))
            eps /= eps.std((-2,-1),keepdim=True)
        sd = torch.where(torch.as_tensor(labels[j])==2,rare_noise,noise)
        images[j] = (0 if noise_only else signal) + sd[:,None,None]*eps
    order = rng.permutation(n)

    class Source:
        N, box = n, b
        polarity_hint = "white"

        def chunks(self, **kwargs):
            for start in range(0,n,512):
                yield np.arange(start,min(n,start+512)),self.images[start:start+512]

    src = Source()
    src.apix, src.optics, src.ctf = apix, optics, params[order]
    src.images = images.numpy()[order]
    src.templates = bases.numpy() / np.array([noise,noise,rare_noise],np.float32)[:,None,None]
    return src, labels[order], angles.numpy()[order], offsets.numpy()[order]


def recovery(clf, labels, precision=.9):
    pred = clf.cls.numpy()[clf.active.numpy()]
    counts = np.zeros((clf.p.n_classes,3),np.int64)
    np.add.at(counts,(pred,labels),1)
    populations = counts.sum(1)
    fractions = counts / np.maximum(populations[:,None],1)
    recall = [float(counts[fractions[:,k] >= precision,k].sum()/max(1,np.sum(labels==k))) for k in range(3)]
    return dict(recall_at_precision=recall, rare_recall=recall[2], worst_class_recall=min(recall),
                purity=float(counts.max(1).sum()/len(labels)),
                rare_best_purity=float(fractions[:,2].max()),
                rare_class_sizes=populations[fractions[:,2]>=precision].tolist(),
                empty_classes=int((populations==0).sum()), confusion=counts.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n",type=int,default=12000)
    parser.add_argument("--classes",type=int,default=20)
    parser.add_argument("--iterations",type=int,default=20)
    parser.add_argument("--fractions",type=float,nargs="+",default=[.005])
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    parser.add_argument("--modes",nargs="+",choices=["hard","soft"],default=["hard","soft"])
    parser.add_argument("--noise",type=float,default=1.2)
    parser.add_argument("--rare-noise",type=float,default=.6)
    parser.add_argument("--data-seed",type=int,default=31)
    parser.add_argument("--ctf",action="store_true")
    parser.add_argument("--coloured",action="store_true")
    parser.add_argument("--similar",action="store_true")
    parser.add_argument("--noise-only",action="store_true")
    parser.add_argument("--null",action="store_true",help="also run final matched-null checks (outside timing)")
    parser.add_argument("--baseline-engine")
    parser.add_argument("--current-params",type=json.loads,default={},help="JSON engine overrides, current variant only")
    parser.add_argument("--out",required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    variants = [("current",engine)]
    if args.baseline_engine:
        spec = importlib.util.spec_from_file_location("celeris._rare_baseline",args.baseline_engine)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
        variants.insert(0,("baseline",baseline))
    output = dict(arguments=public_arguments(args),torch_version=torch.__version__,
                  engine_sha256=hashlib.sha256(Path(engine.__file__).read_bytes()).hexdigest(),
                  baseline_sha256=hashlib.sha256(Path(args.baseline_engine).read_bytes()).hexdigest()
                  if args.baseline_engine else None,results=[])
    path = Path(args.out)
    path.parent.mkdir(parents=True,exist_ok=True)
    for fraction in args.fractions:
        src, labels, _, _ = synthetic(args.n,fraction,args.data_seed,args.noise,args.rare_noise,
                                      args.ctf,args.coloured,args.similar,args.noise_only)
        for mode in args.modes:
            for si,seed in enumerate(args.seeds):
                for name,module in variants[::(-1 if si % 2 else 1)]:
                    prm = module.Params(n_classes=args.classes,n_iter=args.iterations,n_full_iter=3,
                                        diameter_a=200.,max_res_a=12.,hard_pose=mode=="hard",polarity=1,seed=seed)
                    if name == "current":
                        prm.preserve_rare = True
                        for key,value in args.current_params.items():
                            if not hasattr(prm,key):
                                raise ValueError(f"unknown engine parameter: {key}")
                            setattr(prm,key,value)
                    clf = module.Classifier2D(src,prm,devices=[gpu.default()],log=lambda *a:None)
                    clf._wait_loaded(clf.N)
                    clf.ensure_polarity()
                    clf._find_notch()
                    clf.init_classes()
                    clf.iterate(0)  # warm up FFTs/GEMMs before timing a fresh run
                    gpu.synchronize()
                    torch.manual_seed(seed)
                    if gpu.kind()=="cuda":
                        torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    clf.run(seed=seed)
                    gpu.synchronize()
                    row = dict(variant=name,mode=mode,seed=seed,fraction=fraction,
                               seconds=time.perf_counter()-start,**recovery(clf,labels),
                               peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu.kind()=="cuda" else None,
                               params=asdict(prm),history=clf.history,
                               survival=getattr(clf,"rare_diagnostics",[]))
                    if args.null:
                        from celeris.class2d_support import signal_summary
                        null = clf.noise_null()
                        gains = (null["real_ll"]-null["ll"]).numpy()
                        predicted = clf.cls.numpy()[null["idx"].numpy()]
                        row["null_by_class"] = [signal_summary(gains[predicted==k],min_count=5)
                                                for k in range(args.classes)]
                    output["results"].append(row)
                    path.write_text(json.dumps(output,indent=2)+"\n")
                    print(json.dumps({k:v for k,v in row.items() if k not in
                                      ("params","history","survival","confusion","null_by_class")}),flush=True)
                    del clf
                    engine.release_cache()


if __name__=="__main__":
    main()

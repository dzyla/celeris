# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Reproducible 2D classification timing, memory and recovery benchmark.

    PYTHONPATH=. python scripts/class2d_benchmark.py --out /tmp/class2d.json
    PYTHONPATH=. python scripts/class2d_benchmark.py --input particles.star --root PROJECT \
        --subset 20000 --classes 25 --diameter 200 --resolution 8 --out /tmp/real.json

Loading and synthetic generation are outside the timer. --baseline-engine accepts a saved
engine.py and alternates its batch implementation with the current one on the same loaded
spectra and seeds. --profile writes a CPU/CUDA operator summary for the first run.
"""
import argparse
from dataclasses import asdict, fields
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from celeris import gpu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from public_record import public_arguments  # noqa: E402
from celeris.engine import Classifier2D, Optics, Params, freqs, rot_grid, upsample2


def synthetic(n):
    """Three asymmetric shapes with known angles, shifts and independent Gaussian noise."""
    b = 64
    g = torch.Generator().manual_seed(1)
    r = torch.arange(b, dtype=torch.float32) - b // 2
    y, x = torch.meshgrid(r, r, indexing="ij")
    specs = [
        [(-8, 0, 3, 1), (0, 0, 3, 1), (8, 0, 3, 1), (8, 8, 3, 1)],
        [(-9, -6, 3, 1), (0, -6, 3, 1), (9, -6, 3, 1), (0, 4, 4, 1.2)],
        [(-7, 6, 5, 1.3), (7, 6, 3, .8), (0, -8, 2.5, 1)],
    ]
    labels = torch.arange(n) % 3
    bases = torch.stack([sum(a * torch.exp(-((x - cx)**2 + (y - cy)**2) / (2 * s*s))
                             for cx, cy, s, a in spec) for spec in specs])
    angles = torch.rand(n, generator=g) * 360
    images = torch.empty(n, b, b)
    for i in range(0, n, 512):
        j = slice(i, i + 512)
        rot = F.grid_sample(bases[labels[j], None], rot_grid(angles[j], b, b), align_corners=False)[:, 0]
        shift = (torch.rand(len(rot), 2, generator=g) - .5) * 4
        phase = torch.fft.fftfreq(b)[:, None] * shift[:, 1, None, None]
        phase = phase + torch.fft.rfftfreq(b)[None] * shift[:, 0, None, None]
        rot = torch.fft.irfft2(torch.fft.rfft2(rot) * torch.exp(-2j * torch.pi * phase), s=(b, b))
        images[j] = rot + 1.2 * torch.randn(rot.shape, generator=g)
    ctf = np.zeros((n, 6), np.float32)
    ctf[:, 5] = 1

    class Source:
        N, box, apix = n, b, 4.
        optics = Optics(300, 2.7, .1, no_ctf=True)
        polarity_hint = "white"

        def chunks(self, **kwargs):
            for i in range(0, n, 512):
                yield np.arange(i, min(i + 512, n)), images[i:i + 512].numpy()

    source = Source()
    source.ctf = ctf
    return source, labels.numpy(), angles.numpy()


def recovery(clf, labels, angles, period=360):
    """Majority class purity and angle consistency after each class's arbitrary frame."""
    pred, psi = clf.cls.numpy(), clf.psi.numpy()
    pure, aligned = 0, 0
    for k in np.unique(pred):
        sel = pred == k
        if labels is not None:
            dominant = np.bincount(labels[sel]).argmax()
            sel &= labels == dominant
            pure += sel.sum()
        d = (psi[sel] - angles[sel]) % period
        hist = np.histogram(d, bins=int(period), range=(0, period))[0]
        # Count the best +/- 10 degree window; the class frame has no fixed angle.
        aligned += np.convolve(np.r_[hist[-10:], hist, hist[:10]], np.ones(20), "valid").max()
    return dict(purity=float(pure / len(pred)) if labels is not None else None,
                angle_within_10deg=float(aligned / len(pred)))


def alignment_frc(clf):
    """Reconstruct half-averages from final poses, outside the classifier's Wiener filter.

    This measures alignment repeatability; references are shared during classification,
    so these are not gold-standard resolution estimates.
    """
    b, dev = clf.bmax, clf.dev
    fy, fx = freqs(b, dev)
    shell = torch.sqrt(fy[:, None]**2 + fx[None]**2).round().long().clamp_max(b // 2)
    weight = torch.ones(b // 2 + 1, device=dev)
    weight[0] = weight[-1] = .5
    resolutions, populations = [], []
    for k in range(clf.p.n_classes):
        idx = torch.nonzero(clf.cls == k).flatten()
        if len(idx) < 40 or any(int((idx % 2 == h).sum()) < 10 for h in (0, 1)):
            continue
        halves = []
        for h in (0, 1):
            sel = idx[idx % 2 == h]
            num = torch.zeros(b, b, device=dev)
            den = torch.zeros(b, b // 2 + 1, device=dev)
            for j in sel.split(128):
                angle, shift = clf.psi[j].to(dev), clf.offsets[j].to(dev)
                ct = clf.ctf_p[j].to(dev)
                c = clf._ctf(ct, fy, fx, clf.box_a)
                ramp = torch.exp(2j * torch.pi / clf.box_a * (
                    fy[None, :, None] * shift[:, 1, None, None] + fx[None, None] * shift[:, 0, None, None]))
                images = upsample2(clf._fetch(j, dev, b) * c * ramp, b)
                num += F.grid_sample(images[:, None], rot_grid(-angle, b, 2 * b), align_corners=False)[:, 0].sum(0)
                den += clf._ctf(ct, fy, fx, clf.box_a, ang_offset_deg=angle).square().sum(0)
            halves.append(torch.fft.rfft2(num, norm="forward") / (den + .1 * den.mean()).clamp_min(1e-30))
        fa, fb = halves
        def radial(v):
            return torch.bincount(shell.flatten(), weights=(v * weight).flatten(), minlength=b // 2 + 1)
        frc = radial((fa * fb.conj()).real) / (radial(fa.abs().square()).sqrt() * radial(fb.abs().square()).sqrt()).clamp_min(1e-30)
        below = torch.nonzero(frc[2:] < .143).flatten()
        cutoff = int(below[0]) + 2 if len(below) else b // 2
        resolutions.append(clf.box_a / cutoff)
        populations.append(len(idx))
    return dict(alignment_frc_classes=len(resolutions), alignment_frc_a=float(np.average(resolutions, weights=populations))
                if resolutions else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input")
    p.add_argument("--root")
    p.add_argument("--case", help="anonymous ID recorded for --input (the result file keeps no paths)")
    p.add_argument("--subset", type=int, default=12000)
    p.add_argument("--classes", type=int, default=20)
    p.add_argument("--diameter", type=float, default=200)
    p.add_argument("--resolution", type=float, default=12)
    p.add_argument("--iterations", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--soft", action="store_true")
    p.add_argument("--angle-period", type=int, choices=(180, 360), default=360,
                   help="equivalent in-plane angle period for real data (180 for D2 beta-gal)")
    p.add_argument("--baseline-engine")
    p.add_argument("--current-params", type=json.loads, default={}, help="JSON engine overrides, current variant only")
    p.add_argument("--profile")
    p.add_argument("--frc", action="store_true", help="independently reconstruct alignment half-averages after timing")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.input:
        from celeris.sources import open_source
        src = open_source(a.input, project_dir=a.root)
        if a.subset and a.subset < src.N:
            src.subset(np.sort(np.random.default_rng(0).choice(src.N, a.subset, replace=False)))
        poses = src.poses()
        labels, angles = None, None if poses is None else -np.asarray(poses["psi"])
    else:
        src, labels, angles = synthetic(a.subset)
    prm = Params(n_classes=a.classes, diameter_a=a.diameter, max_res_a=a.resolution,
                 n_iter=a.iterations, n_full_iter=3, hard_pose=not a.soft, polarity=1)
    clf = Classifier2D(src, prm, devices=(gpu.default(),), log=lambda *s: print(*s, flush=True))
    clf._wait_loaded(clf.N)
    # Dataset-level preprocessing otherwise consumes RNG samples only on the first run.
    clf.ensure_polarity()
    clf._find_notch()
    # Warm the FFT/GEMM libraries and allocator before comparing timed runs.
    clf.init_classes()
    clf.iterate(0)
    gpu.synchronize()
    original_params = asdict(prm)
    variants = [("current", Classifier2D, Params)]
    if a.baseline_engine:
        spec = importlib.util.spec_from_file_location("celeris._benchmark_baseline", a.baseline_engine)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        variants.insert(0, ("baseline", module.Classifier2D, module.Params))
    results = []
    for si, seed in enumerate(a.seeds):
        for name, classifier, params_type in variants[::(-1 if si % 2 else 1)]:
            # Compare the whole engine (including survival/scheduling), sharing
            # only the loaded spectra and preprocessing. Swapping batch methods
            # alone silently applies current reseeding to the baseline too.
            clf.__class__ = classifier
            allowed = {f.name for f in fields(params_type)}
            clf.p = params_type(**{k:v for k,v in original_params.items() if k in allowed})
            if name == "current":
                for key, value in a.current_params.items():
                    if key not in allowed:
                        raise ValueError(f"unknown engine parameter: {key}")
                    setattr(clf.p, key, value)
            torch.manual_seed(seed)
            gpu.synchronize()
            if gpu.kind() == "cuda":
                torch.cuda.reset_peak_memory_stats()
            profile = None
            if a.profile and not results:
                activities = [torch.profiler.ProfilerActivity.CPU]
                if gpu.kind() == "cuda":
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                profile = torch.profiler.profile(activities=activities)
                profile.__enter__()
            start = time.perf_counter()
            clf.run(seed=seed)
            gpu.synchronize()
            seconds = time.perf_counter() - start
            if profile:
                profile.__exit__(None, None, None)
                Path(a.profile).write_text(profile.key_averages().table(
                    sort_by="self_cuda_time_total" if gpu.kind() == "cuda" else "self_cpu_time_total", row_limit=40))
            row = dict(variant=name, seed=seed, seconds=seconds,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated() if gpu.kind() == "cuda" else None,
                       empty_classes=int((torch.bincount(clf.cls, minlength=a.classes) == 0).sum()),
                       estimated_resolution_a=clf.est_res, history=clf.history)
            if a.frc:
                row.update(alignment_frc(clf))
            if angles is not None:
                row.update(recovery(clf, labels, angles, period=360 if labels is not None else a.angle_period))
            results.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "history"}), flush=True)
    out = dict(arguments=public_arguments(a, a.case or ("private" if a.input else "synthetic")), particles=clf.N, device=gpu.name(0) if gpu.available() else "cpu",
               torch_version=torch.__version__, params=asdict(prm),
               baseline_sha256=hashlib.sha256(Path(a.baseline_engine).read_bytes()).hexdigest() if a.baseline_engine else None,
               engine_sha256=hashlib.sha256(Path(sys.modules[Classifier2D.__module__].__file__).read_bytes()).hexdigest(),
               results=results)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()

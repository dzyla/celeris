# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Compare checkouts on a small, fixed subset of an existing real refinement (read-only source project).

    CELERIS_DEVICE=cuda python scripts/soft_assignment_real_bench.py \
        --project PROJECT --particles 41 --poses 90 --subset 1024 \
        --source /path/to/checkout --out runs/soft-real/new

Run separately for each checkout, with the same arguments except --source and --out. Uses the ordinary particle
reader, CTF/optics corrections, pose matching and duplicate removal, keeps original half labels, and stores timing,
map, FSC, noise, scales, and UIDs. Source catalog connections are read-only; no jobs are created in the project.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


def load_real_subset(a):
    """Read the fixed subset through the ordinary source loader; return data and matching half-map inputs."""
    from types import SimpleNamespace
    from celeris import abinitio as ab, catalogdb, gpu, jobs
    from celeris.engine import Classifier2D, Params
    from celeris.maputil import read_mrc
    from celeris.project import Project

    class ReadOnlyProject(Project):
        def __init__(self, root):
            self.root = str(Path(root).resolve())
            self.db_path = str(Path(self.root) / 'project.db')
            self.remote = False

        @contextmanager
        def _db(self):
            c = catalogdb.connect(self.db_path, readonly=True)
            try:
                yield c
            finally:
                c.close()

    torch.set_num_threads(4)
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        raise SystemExit('This benchmark requires a GPU.')
    os.environ['CELERIS_PROFILE_3D'] = '1'
    os.environ.setdefault('CELERIS_GPU_LOCKS', 'off')
    project = ReadOnlyProject(a.project)
    pj, qj = project.job(a.particles), project.job(a.poses)
    load_start = time.perf_counter()
    # The normal source reader constructs Project internally: give it the same read-only catalog interface.
    with patch('celeris.export.Project', ReadOnlyProject):
        src, poses, shifts, half, _, _ = jobs._posed_particles(project, qj, pj, qj, log=print)
    if half is None:
        raise ValueError('The source poses need recorded gold-standard half labels.')
    rng = np.random.default_rng(a.seed)
    available = len(half)
    eligible = np.ones(available, dtype=bool)
    if getattr(a, 'exclude_state', None):
        with np.load(a.exclude_state) as excluded:
            eligible &= ~np.isin(poses['uid'], excluded['uid'])
    n = min(a.subset, int(eligible.sum()))
    by_half = [np.flatnonzero((half == h) & eligible) for h in (0, 1)]
    if n < 4 or any(len(rows) == 0 for rows in by_half):
        raise ValueError('Too few eligible particles in one or both original half sets.')
    n0 = int(np.clip(n // 2, max(0, n - len(by_half[1])), min(n, len(by_half[0]))))
    chosen = np.sort(np.concatenate([rng.choice(rows, count, replace=False)
                                     for rows, count in zip(by_half, (n0, n - n0))]))
    src.subset(chosen)
    poses = {k: v[chosen] for k, v in poses.items()}
    shifts, half = shifts[chosen], half[chosen]
    uid = src.parts['celUid'].to_numpy(np.int64)
    assert np.array_equal(uid, poses['uid'])
    diameter = float(getattr(src, 'mask_diameter_a', 225.0))
    prm = Params(diameter_a=diameter, max_res_a=2 * src.apix, seed=a.seed, image_mask_a=-1,
                 nyquist_margin=1, store_bits=jobs.STORE_BITS_3D, spill_dir=str(a.out.resolve()),
                 refocus_a=float(getattr(a, 'refocus_a', 0.0) or 0.0))
    clf = Classifier2D(src, prm, devices=[dev], log=print)
    clf._wait_loaded(clf.N)
    # Celeris particle jobs write white protein (the source handles an imported per-particle sign).
    clf.flip, clf._polarity_done = False, True
    A = ab.euler_to_matrix(*(torch.as_tensor(poses[k]) for k in ('rot', 'tilt', 'psi'))).float()
    t = torch.as_tensor(shifts).float()
    b, apix = clf.bmax, clf.box_a / clf.bmax
    halves = []
    for h in (1, 2):
        v, px = read_mrc(qj.find(f'half{h}_unfil.mrc'))
        halves.append(jobs.map_to_box(v, px, b, apix))
    merged = 0.5 * (halves[0] + halves[1])
    scale = jobs._scale_to_data(clf, torch.arange(len(A)), A, t, merged, b, max(a.start_res, 10.0))
    halves = [v * scale for v in halves]
    mask, px = read_mrc(qj.find('mask.mrc'))
    mask = jobs.map_to_box(mask, px, b, apix).clamp(0, 1)
    sym = qj.params.get('sym', 'C1')
    load_seconds = time.perf_counter() - load_start
    print(f'[real] {len(uid)} of {available} particles, halves '
          f'{np.bincount(half).tolist()}, box {b}, {apix:.6f} A/px, {sym}, map scale {scale:.6g}', flush=True)
    return SimpleNamespace(clf=clf, A=A, t=t, half=half, uid=uid, halves=halves, mask=mask,
                           project=project, pj=pj, qj=qj, sym=sym, available=available, diameter=diameter,
                           excluded_particles=int((~eligible).sum()),
                           movie=src.parts["celMovie"].to_numpy(np.int64),
                           map_scale=scale, load_seconds=load_seconds, box=b, apix=apix)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project', type=Path, required=True)
    ap.add_argument('--particles', type=int, required=True)
    ap.add_argument('--poses', type=int, required=True)
    ap.add_argument('--subset', type=int, default=1024)
    ap.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--iters', type=int, default=2)
    ap.add_argument('--soft-final', type=int, default=0)
    ap.add_argument('--soft-mass', type=float, default=0.99)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--start-res', type=float, default=4.0)
    ap.add_argument('--seed', type=int, default=17)
    a = ap.parse_args()
    if a.repeats < 1 or a.subset < 4 or a.iters < 1:
        ap.error('--repeats and --iters must be positive and --subset at least 4')
    if not 0 <= a.soft_mass <= 1:
        ap.error('--soft-mass must be between 0 and 1')
    a.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(a.source.resolve()))
    from celeris import abinitio as ab, gpu, splat
    from celeris.maputil import write_mrc

    inp = load_real_subset(a)
    clf, A, t, half, uid = inp.clf, inp.A, inp.t, inp.half, inp.uid
    halves, mask, sym, b, apix = inp.halves, inp.mask, inp.sym, inp.box, inp.apix
    settings = dict(n_iter=a.iters, res_start=a.start_res, step_start=0.5, step_min=0.5, rescue_frac=0,
                    particle_scale=True, noise_start=True, subpixel=True, sym=sym, pad=2,
                    soft_mass=0 if a.soft_final else a.soft_mass, soft_final=a.soft_final)
    measured = []
    for rep in range(a.repeats + 1):
        torch.manual_seed(a.seed)
        gpu.synchronize()
        gpu.reset_peak_memory_stats(clf.dev)
        start = time.perf_counter()
        out = ab.refine_particles(clf, torch.arange(len(A)), A.clone(), t.clone(),
                                 [(halves[0].clone(), halves[1].clone())], half=torch.as_tensor(half),
                                 solvent_mask=mask.clone(), log=lambda *args: None, **settings)
        gpu.synchronize()
        elapsed = time.perf_counter() - start
        profile = ab.refine_particles.last_profile
        peak_mb = max(gpu.max_memory_allocated(clf.dev) / 1e6,
                      max((p.get('peak_gb', 0) * 1000 for p in profile), default=0))
        row = dict(warmup=rep == 0, seconds=elapsed, peak_mb=peak_mb, profile=profile,
                   resolution_a=float(ab.refine_particles.last_res_reported[0]),
                   history=ab.refine_particles.last_history)
        print(json.dumps(row), flush=True)
        if rep:
            measured.append(row)
        if rep == a.repeats:
            support = ab.refine_particles.last_soft
            support_arrays = {} if support is None else {k: support[k].numpy() for k in ('j', 'w')}
            np.savez(a.out / 'result.npz', uid=uid, half=half, maps=out[0].cpu().numpy(),
                     A=out[1].cpu().numpy(), t=out[2].cpu().numpy(), fsc=out[4].cpu().numpy(),
                     sigma2=ab.refine_particles.last_sigma2.numpy(), scale=ab.refine_particles.last_scale.numpy(),
                     **support_arrays)
            write_mrc(str(a.out / 'map.mrc'), out[0][0], apix)
            for h in (0, 1):
                write_mrc(str(a.out / f'half{h + 1}.mrc'), out[6][0][h].real(), apix)
        del out
    result = dict(project=str(a.project.resolve()), particles_job=a.particles, poses_job=a.poses,
                  source=str(a.source.resolve()), module_path=str(Path(ab.__file__).resolve()), subset=len(uid),
                  available_particles=inp.available, seed=a.seed, half_counts=np.bincount(half).tolist(),
                  box=b, apix=apix, diameter_a=inp.diameter, settings=settings, load_seconds=inp.load_seconds, map_scale=inp.map_scale,
                  median_seconds=float(np.median([r['seconds'] for r in measured])),
                  device=torch.cuda.get_device_name() if torch.device(dev).type == 'cuda' else str(dev),
                  torch=torch.__version__, kernels=splat._STATE, runs=measured)
    (a.out / 'timings.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'runs'}), flush=True)


if __name__ == '__main__':
    main()

# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Compare default and centered final density modification using anonymous case IDs.

    python scripts/denmod_anonymous_eval.py --config /private/sources.json --out runs/anonymous_dm

Config: {"cases": [{"project": "/private/project", "reference_job": 1, "jobs": [2],
                    "bands": [[4.5, 3.8], [8, 4.5]]}]}

Source catalogs/maps are read-only. No source paths, labels, coordinate-file names or exception messages are
written to reports or logs. Cases receive numbered IDs. Imported comparison maps have unverified independence;
map agreement does not establish accuracy or an absolute resolution. Alignment is fitted only to the original
half-map average at 8 A and frozen across candidates. Existing modified halves are refused as input.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stderr, redirect_stdout
import gc
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from celeris import catalogdb, denmod, gpu, gpulock, voltools
from celeris.abinitio import fsc_maps
from celeris.maputil import read_mrc, write_mrc
from celeris.project import Job


def source_identity(path):
    """Content identity without a source path or filename."""
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def load_job(project, number):
    connection = catalogdb.connect(str(project / 'project.db'), readonly=True)
    try:
        connection.row_factory = sqlite3.Row
        row = connection.execute('SELECT * FROM jobs WHERE id=?', (int(number),)).fetchone()
        if row is None:
            raise ValueError('missing job')
        job = Job(id=row['id'], type=row['type'], name=row['name'], label='', params=json.loads(row['params']),
                  inputs=json.loads(row['inputs'] or '[]'), status=row['status'], root=str(project))
        summary = json.loads((Path(job.path) / 'summary.json').read_text())
        return job, summary
    finally:
        connection.close()


def band_mean(curve, box_a, band):
    low, high = int(np.ceil(box_a / band[0])), int(box_a / band[1]) + 1
    if not 0 <= low < high <= len(curve):
        raise ValueError('scoring band outside map sampling')
    return float(np.nanmean(curve[low:high]))


def finite(value):
    if isinstance(value, dict):
        return {key: finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def align_reference(reference, average, apix, reference_apix, mask):
    """Choose handedness by the final fit to the original input, before scoring either DM candidate.

    align_maps(check_hand=True) chooses its hand before its finest-grid refinement. Nearly symmetric coarse maps
    can select the wrong hand there. Fit both explicitly and compare their final 8 A scores instead.
    """
    fitted = []
    for flipped in (False, True):
        moving = voltools.flip_hand(torch.as_tensor(reference, device=average.device)) if flipped else reference
        result = voltools.align_maps(moving, average, apix, apix_mov=reference_apix, mask=mask,
                                      res_a=8, check_hand=False, log=lambda *a: None)
        result['flipped'] = flipped
        fitted.append(result)
    winner = max(fitted, key=lambda result: result['score'])
    winner['final_hand_scores'] = [result['score'] for result in fitted]
    return winner


def evaluate(config, out, repeats, emit, state):
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=False)
    code_root = Path(__file__).resolve().parents[1]
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=code_root, text=True).strip()
    branch = subprocess.check_output(['git', 'branch', '--show-current'], cwd=code_root, text=True).strip()
    if branch != 'main':
        raise ValueError('evaluation requires main')
    protocol = dict(revision=revision, branch='main', centers_a=[0, 16], repeats=repeats,
                    alignment_lowpass_a=8, hand_selection='Higher final 8 A fit score after fitting both hands separately',
                    reference_independence='unverified',
                    scoring='Unsharpened modified average versus a frozen imported comparison map; not map-model FSC',
                    selection='All specified jobs and both candidates; no tuning or job selection from the scores',
                    weak_region='Lower quartile of positive 8 A baseline density inside the input mask; '
                                'fixed before either candidate; amplitude proxy, not an anatomical domain',
                    identities={name: source_identity(code_root / 'celeris' / (name + '.py'))
                                for name in ('denmod', 'sharpen', 'voltools')},
                    evaluator=source_identity(__file__), cases=[])
    for index, case in enumerate(config['cases'], 1):
        jobs = [int(job) for job in case['jobs']]
        protocol['cases'].append(dict(case=f'case_{index:02d}', jobs=jobs, reference_job=int(case['reference_job']),
                                      bands=case['bands']))
    (out / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    dev = gpu.default()
    hold = gpulock.process_hold(candidates=[gpu.uuid(0) or '0'], label='anonymous density-modification comparisons',
                               timeout=30, log=lambda *a: None) if gpu.is_gpu(dev) else None
    report = dict(protocol=protocol, device_name=gpu.name(), comparisons=[])
    try:
        for index, case in enumerate(config['cases'], 1):
            alias = f'case_{index:02d}'
            project = Path(case['project'])
            reference_job, _ = load_job(project, case['reference_job'])
            if reference_job.type != 'ImportMap' or reference_job.status != 'finished':
                raise ValueError('comparison reference must be a finished imported map')
            reference_path = reference_job.find('map.mrc')
            reference, reference_apix = read_mrc(reference_path)
            reference_id = source_identity(reference_path)
            for number in case['jobs']:
                state.update(case=alias, job=int(number), phase='input')
                emit(dict(case=alias, job=int(number), phase='input'))
                job, summary = load_job(project, number)
                if job.type not in ('Refine3D', 'Reconstruct') or job.status != 'finished':
                    raise ValueError('use a finished raw reconstruction')
                paths = {key: job.find(name) for key, name in
                         [('half1', 'half1_unfil.mrc'), ('half2', 'half2_unfil.mrc'), ('mask', 'mask.mrc')]}
                arrays = {key: read_mrc(path) for key, path in paths.items()}
                h1, apix = arrays['half1']
                h2, apix2 = arrays['half2']
                mask, mask_apix = arrays['mask']
                if h1.shape != h2.shape or h1.shape != mask.shape or not np.allclose([apix2, mask_apix], apix, atol=1e-5, rtol=0):
                    raise ValueError('map grids disagree')
                if any(band[1] < 2 * apix for band in case['bands']):
                    raise ValueError('band exceeds Nyquist')
                status = summary.get('validation', {}).get('status', 'unknown')
                if status not in ('verified', 'unknown', 'compromised', 'not_assessed'):
                    status = 'unknown'
                if status == 'compromised':
                    raise ValueError('source half-set independence compromised')
                t1, t2, m = [torch.as_tensor(v, device=dev) for v in (h1, h2, mask)]
                average = (t1 + t2) * 0.5
                state['phase'] = 'reference_alignment'
                # Resampling and hand/orientation fitting see the original input only.
                aligned = align_reference(reference, average, apix, reference_apix, m)
                target = aligned['aligned']
                state['phase'] = 'fixed_regions'
                from celeris.masking import _lowpass
                smooth = _lowpass(average, apix, 8)
                core = (m > 0.5) & (smooth > 0.1 * smooth.max())
                if not bool(core.any()):
                    raise ValueError('no reliable fixed scoring region')
                threshold = torch.quantile(smooth[core], .25)
                weak = (core & (smooth <= threshold)).float()
                weak = denmod._gauss(weak, apix, 2).clamp(0, 1) * m
                regions = {'solvent_mask': m, 'low_amplitude': weak}
                targets = {name: target * region for name, region in regions.items()}
                outside = m < .01
                normalization = float(average[m > .5].square().mean().sqrt())

                def score(volume):
                    curves = {name: fsc_maps(volume * region, targets[name]).cpu().numpy()
                              for name, region in regions.items()}
                    return dict(bands={f'{band[0]:g}-{band[1]:g}': {name: band_mean(curve, len(h1) * apix, band)
                                                                       for name, curve in curves.items()}
                                       for band in case['bands']},
                                outside_mask_rms_relative=float(volume[outside].square().mean().sqrt()) / max(normalization, 1e-30)
                                if bool(outside.any()) else None)

                folder = out / alias / f'job_{int(number):03d}'
                folder.mkdir(parents=True)
                row = dict(case=alias, job=int(number), source_type=job.type, box=len(h1), apix=apix,
                           source_half_set_status=status, biological_asymmetry_not_established=job.params.get('sym') == 'C1',
                           inputs={key: source_identity(path) for key, path in paths.items()},
                           reference=dict(job=int(case['reference_job']), identity=reference_id,
                                          independence='unverified', alignment_resolution_a=8,
                                          score=aligned['score'], flipped=aligned['flipped'],
                                          final_hand_scores=aligned['final_hand_scores'],
                                          R=aligned['R'].tolist(), shift_a=aligned['t_a'].tolist()),
                           input_scores=score(average), samples={'default': [], 'center16': []})
                del aligned, smooth, core, weak
                state['phase'] = 'density_modification'
                for repeat in range(repeats):
                    for center in ([0, 16] if repeat % 2 == 0 else [16, 0]):
                        arm = 'default' if center == 0 else 'center16'
                        gpu.synchronize(dev)
                        start = time.perf_counter()
                        result = denmod.density_modify(t1, t2, m, apix,
                            denmod.DensityModifySettings(local_center_a=center), dev=dev, log=lambda *a: None)
                        gpu.synchronize(dev)
                        elapsed = time.perf_counter() - start
                        volume = torch.as_tensor(result['full'], device=dev)
                        scores = score(volume)
                        row['samples'][arm].append(dict(seconds=elapsed, scores=scores,
                            input_resolution_a=result['resolution_input_a'], cross_validated_a=result['resolution_a'],
                            modified_mutual_a=result['resolution_dm_a'], warning_count=len(result['warnings'])))
                        if repeat == 0:
                            arm_out = folder / arm
                            arm_out.mkdir()
                            for product in ('map', 'full'):
                                write_mrc(str(arm_out / (product + '.mrc')), result[product], apix)
                            (arm_out / 'fsc.json').write_text(json.dumps(finite({k: v.tolist() for k, v in result['fsc'].items()}), indent=2) + '\n')
                        del result, volume
                        gc.collect()
                        gpu.empty_cache()
                row['mean_scores'] = {}
                for arm, samples in row['samples'].items():
                    row['mean_scores'][arm] = {band: {region: float(np.mean([v['scores']['bands'][band][region] for v in samples]))
                                                      for region in regions}
                                                for band in samples[0]['scores']['bands']}
                row['center_minus_default'] = {band: {region: row['mean_scores']['center16'][band][region] - value
                                                      for region, value in scores.items()}
                                                for band, scores in row['mean_scores']['default'].items()}
                row['modified_products_independent'] = False
                report['comparisons'].append(row)
                (out / 'report.json').write_text(json.dumps(finite(report), indent=2, allow_nan=False) + '\n')
                emit(dict(case=alias, job=int(number), phase='complete', gains=row['center_minus_default']))
                del t1, t2, m, average, target, targets, regions
                gc.collect()
                gpu.empty_cache()
    finally:
        if hold is not None:
            gpulock.release_process_holds(hold)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('repeats must be positive')
    output = sys.stdout

    def emit(record):
        output.write(json.dumps(finite(record), allow_nan=False) + '\n')
        output.flush()

    state = dict(phase='configuration')
    try:
        # Third-party diagnostics and exceptions may include source paths. Emit only explicit safe records.
        with open(os.devnull, 'w') as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
            config = json.loads(args.config.read_text())
            evaluate(config, args.out, args.repeats, emit, state)
    except Exception as error:
        emit(dict(state, status='failed', error_type=type(error).__name__))
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

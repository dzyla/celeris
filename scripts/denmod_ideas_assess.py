# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Assess every case independently; a pooled gain cannot authorize a quality-change commit."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def quality_gate(report, primary_min=.0005, secondary_loss_max=.0005, reference='baseline', expected_cases=None):
    arms = sorted(({v['arm'] for case in report['cases'] for v in case['samples']}
                   | set(report.get('protocol', {}).get('arms', {}))) - {reference})
    result = {}
    for arm in arms:
        rows = []
        for case in report['cases']:
            values = {v['arm']: v for v in case['samples']}
            if reference not in values or arm not in values:
                rows.append(dict(case=case['case'], passed=False, reason='missing comparison'))
                continue
            a, b = values[reference]['scores'], values[arm]['scores']
            band, region = next(iter(a)), case['primary_region']
            if any(k not in b or r not in b[k] or b[k][r] is None or a[k][r] is None
                   or not math.isfinite(b[k][r]) or not math.isfinite(a[k][r]) for k in a for r in a[k]):
                rows.append(dict(case=case['case'], passed=False, reason='missing or non-finite score'))
                continue
            primary = b[band][region] - a[band][region]
            secondary = [b[k][r] - a[k][r] for k in a for r in a[k] if (k, r) != (band, region)]
            worst = min(secondary) if secondary else 0.
            record = dict(case=case['case'], primary_gain=primary, worst_secondary=worst,
                          passed=bool(primary >= primary_min and worst >= -secondary_loss_max))
            if case.get('kind') == 'synthetic_truth':
                old, new = values[reference], values[arm]
                mse_increase = max((new['mse'][r] - old['mse'][r]) / max(old['mse'][r], 1e-30) for r in old['mse'])
                error_increase = new['cv_truth_error'] - old['cv_truth_error']
                record.update(worst_relative_mse_increase=mse_increase, cv_truth_error_increase=error_increase)
                record['passed'] &= mse_increase <= .001 and error_increase <= .01
            rows.append(record)
        required = expected_cases if expected_cases is not None else report.get('protocol', {}).get('expected_cases', [])
        missing = set(required) - {case['case'] for case in report['cases']}
        rows.extend(dict(case=case, passed=False, reason='missing entire required case') for case in sorted(missing))
        result[arm] = dict(passed=bool(rows) and all(v['passed'] for v in rows), cases=rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--screen-cases', type=int, default=4)
    parser.add_argument('--confirm-cases', type=int, default=3)
    args = parser.parse_args()
    report = dict(commit_allowed=False,
                  required_reference_coverage='incomplete: one requested source lacks a trustworthy matching external reference',
                  expected_real_screen_cases=args.screen_cases, expected_real_confirmation_cases=args.confirm_cases,
                  reason='Uniform improvement must pass every required quality/guard case; no pooled compensation.', studies={})
    for folder in sorted(args.root.iterdir()):
        p = folder / 'report.json'
        if not p.exists():
            continue
        data = json.loads(p.read_text())
        if data.get('cases') and 'samples' in data['cases'][0]:
            synthetic = data['cases'][0].get('kind') == 'synthetic_truth'
            if synthetic:
                protocol = data['protocol']
                expected = [f'truth_{seed:02d}_base_r{ratio:g}' for seed in protocol['seeds'] for ratio in protocol['noise_ratios']]
                expected += [f'truth_{seed:02d}_{variant}_r1' for seed in protocol['seeds'] for variant in ('weak', 'peripheral')]
            else:
                count = args.screen_cases if data['protocol']['stage'] == 'screen' else args.confirm_cases
                expected = [f'panel_{index + 1:02d}' for index in range(count)]
            report['studies'][folder.name] = quality_gate(data, primary_min=-.0001 if synthetic else .0005, expected_cases=expected)
        elif 'omission' in data:
            report['omission'] = {k: v for k, v in data['omission'].items() if k != 'observations'}
        elif data.get('cases') and 'artifact_controls_passed' in data['cases'][0]:
            arms = {v['arm'] for v in data['cases']}
            controls = report.setdefault('artifact_controls', {})
            for arm in sorted(arms):
                observed = {v['seed'] for v in data['cases'] if v['arm'] == arm}
                complete = observed >= set(data['protocol']['seeds'])
                controls[arm] = (controls.get(arm, True) and complete
                                 and all(v['artifact_controls_passed'] for v in data['cases'] if v['arm'] == arm))
    report['recorded_failures'] = [json.loads(p.read_text()) for p in sorted(args.root.glob('*/failure.json'))]
    (args.root / 'assessment.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(commit_allowed=False, studies=len(report['studies']), required_reference_coverage='incomplete')))


if __name__ == '__main__':
    main()

# ref_denmod (rd) arm of the noise controls, at the release commit

What: the `rd` arm (Refine3D with ref_denmod, the within-half estimator) of the refine-controls noise controls, made
again at the release commit: per case the unrandomised run (orig), the run on images phase-randomised past c (phase,
criterion A1) and the run on pure-noise stacks (noise, criterion A2), cases H1-H5, E1-sir and E1-cnga1 (21 refinements),
then the controls' measurement (A1, A2, A3 with relion_postprocess) and the part-B map-model score of the H cases'
unrandomised maps. The earlier rd numbers came from code that is not the release's.

Code: 44a067e5b (release). Scripts: `<development scripts>/tierc/m17.sh` (driver),
`m17_tasks.py` (task list from the record's configuration, label prefix tc44a067), `taskq.py`,
`scripts/refine_controls.py` (refine / measure / score / collect / tables). Two GPUs of one cluster node (RTX A5000),
untimed. RELION 5.0.1 (commit f6d3ad) relion_postprocess for A3. Data file:
`records/data/tierc-m17-refdenmod-controls.json`.

## Summary, old -> new (rd arm only)

- A1 (phase-randomised): passed on 6 of 7 (E1-sir failed (c)) -> 7 of 7.
- A2 (pure noise): passed on 3 of 7 (H2, H3, H4) -> 3 of 7 (H2, H3, H4); H1 and H5 fail (b) against the structure,
  E1-sir and E1-cnga1 fail (a)-(c) (start 30 Å).
- A3 on the unrandomised maps (Celeris against relion_postprocess, one shell): 6 of 7 (E1-sir just over one shell)
  -> 7 of 7 (H2 one shell, the others equal).
- Unrandomised rd maps, reported resolution: H1 2.78 -> 2.78, H2 3.29 -> 3.32, H3 3.64 -> 3.64, H4 3.11 -> 3.11,
  H5 3.08 -> 3.08, E1-sir 3.18 -> 3.26, E1-cnga1 2.79 -> 2.83 Å.
- Map-model FSC, band 1 (model mask, fixed placement): H1 0.548 -> 0.547, H2 0.506 -> 0.509, H3 0.330 -> 0.329,
  H4 0.413 -> 0.413, H5 0.521 -> 0.522.

The counts over all three arms (on / off / rd: "19 of 21", "10 of 21", "20 of the 21 unrandomised maps") combine
this arm with the on / off arms of another run and are not recomputed here.

## Tables (as written by `refine_controls.py tables`)

### A1 noise substitution (phase-randomised past c)

| Case | Arm | c (Å) | reported (Å) | (a) | (b) mean / max, shells k_c+3..+12 | (c) share > 3 sigma | d_t (Å) | d_true (Å) | inflation (Å, shells) | A1 |
|---|---|--:|--:|---|---|--:|--:|--:|---|---|
| H1 | rd | 3.9 | 3.89 | pass | -0.028 / 0.006 pass | 0.000 (0.000) pass | 2.78 | 2.78 | -0.00, -0.0 | pass |
| H2 | rd | 5.0 | 5.06 | pass | -0.031 / -0.003 pass | 0.000 (0.000) pass | 3.32 | 3.32 | 0.00, 0.0 | pass |
| H3 | rd | 5.0 | 5.02 | pass | -0.019 / 0.011 pass | 0.000 (0.000) pass | 3.64 | 3.64 | 0.00, 0.2 | pass |
| H4 | rd | 4.0 | 4.02 | pass | -0.005 / 0.001 pass | 0.000 (0.000) pass | 3.11 | 3.11 | 0.00, 0.1 | pass |
| H5 | rd | 4.0 | 4.04 | pass | -0.079 / -0.017 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| E1-sir | rd | 3.5 | 3.55 | pass | -0.009 / 0.005 pass | 0.000 (0.037) pass | 3.26 | 3.22 | -0.04, -0.9 | pass |
| E1-cnga1 | rd | 3.3 | 3.28 | pass | 0.003 / 0.016 pass | 0.000 (0.017) pass | 2.83 | 2.83 | -0.00, -0.1 | pass |

### A2 pure noise

| Case | Arm | res_start (Å) | reported (Å) | (a) | vs structure: mean / max (b), share > 3 sigma (c) | vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected (descriptive) | half-set record | A2 |
|---|---|--:|--:|---|---|---|---|---|---|
| H1 | rd | 9.40 | 8.54 | FAIL | 0.053 / 0.085 FAIL, 0.000 pass | 18, -0.215 / -0.075 pass, pass | 0.144 / 0.168, 0.000 | verified (11.5 Å) | FAIL |
| H2 | rd | 8.00 | 11.38 | pass | -0.008 / 0.009 pass, 0.000 pass | 17, 0.022 / 0.054 pass, pass | -0.009 / 0.015, 0.000 | unknown (11.3 Å) | pass |
| H3 | rd | 8.00 | 14.78 | pass | -0.003 / 0.019 pass, 0.000 pass | 30, 0.001 / 0.025 pass, pass | 0.001 / 0.022, 0.000 | unknown (12.0 Å) | pass |
| H4 | rd | 8.00 | 16.08 | pass | 0.002 / 0.016 pass, 0.000 pass | 22, 0.002 / 0.016 pass, pass | 0.001 / 0.021, 0.000 | unknown (12.0 Å) | pass |
| H5 | rd | 8.70 | 21.18 | pass | 0.053 / 0.131 FAIL, 0.000 pass | 18, -0.005 / 0.124 pass, pass | 0.178 / 0.248, 0.000 | unknown (11.4 Å) | FAIL |
| E1-sir | rd | 30.00 | 17.49 | FAIL | 0.160 / 0.482 FAIL, 0.021 FAIL | 0, - / - pass, pass | -0.155 / 0.239, 0.014 | unknown (19.8 Å) | FAIL |
| E1-cnga1 | rd | 30.00 | 20.26 | FAIL | 0.050 / 0.182 FAIL, 0.024 FAIL | 0, - / - pass, pass | -0.092 / 0.023, 0.032 | unknown (19.7 Å) | FAIL |

### A3 corrected masked FSC 0.143 in the fixed mask: Celeris against relion_postprocess

| Case | Arm | Condition | Celeris (Å) | relion_postprocess (Å) | difference (shells) |
|---|---|---|--:|--:|--:|
| H1 | rd | orig | 2.78 | 2.78 | 0.0 |
| H1 | rd | phase | 3.89 | 3.85 | -1.0 (> 1) |
| H1 | rd | noise | 8.54 | 7.00 | -9.0 (> 1) |
| H2 | rd | orig | 3.32 | 3.29 | -1.0 |
| H2 | rd | phase | 5.06 | 4.90 | -2.0 (> 1) |
| H2 | rd | noise | 11.38 | 9.96 | -4.0 (> 1) |
| H3 | rd | orig | 3.64 | 3.64 | 0.0 |
| H3 | rd | phase | 5.02 | 4.97 | -1.0 (> 1) |
| H3 | rd | noise | 13.30 | 11.56 | -6.0 (> 1) |
| H4 | rd | orig | 3.11 | 3.11 | 0.0 |
| H4 | rd | phase | 4.02 | 3.99 | -1.0 |
| H4 | rd | noise | 22.97 | 16.08 | -9.0 (> 1) |
| H5 | rd | orig | 3.08 | 3.08 | 0.0 |
| H5 | rd | phase | 4.04 | 3.96 | -2.0 (> 1) |
| H5 | rd | noise | 30.00 | 21.18 | -5.0 (> 1) |
| E1-sir | rd | orig | 3.26 | 3.26 | 0.0 |
| E1-sir | rd | phase | 3.55 | 3.50 | -1.0 (> 1) |
| E1-sir | rd | noise | 17.49 | 17.49 | 0.0 |
| E1-cnga1 | rd | orig | 2.83 | 2.83 | 0.0 |
| E1-cnga1 | rd | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | rd | noise | 24.31 | 20.26 | -2.0 (> 1) |


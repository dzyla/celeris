# Helical: the half-map nulls with and without the lock, and the preprint's helical numbers rerun (2026-11-17)

Post-fix status (2026-11-27): the plain C1 Refine3D arm (H1b) predate the 2026-11-25 refinement mask fix (1767a42a); not
rerun (record postfix-rerun, section J).

Record `records/data/helical-rerun.json` (no paths). Code: main e90d2248;
`scripts/helical_null_control.py` gained `randomise --mode remove`, `tail`, `tailtable`, `refine --hold` and a
past-cut column in `fixed`; `scripts/helical_rerun_chain.py` reruns a chain of finished jobs with the current code
(settings through `jobspec.settings_of`, inputs through `jobspec.input_refs`; the reported chains used raw params, and a
check found no difference for any of their jobs: all settings version 2, no `input_job`, the same inputs);
`scripts/helical_screw_mechanism.py` is the synthetic below. GPUs: RTX 4500 Ada and RTX PRO 4500 Blackwell (one per
job).

Case IDs (public data cited by the preprint): H1 = EMPIAR-13339 (H1b: its segments binned), H2 = EMPIAR-10031,
H3 = EMPIAR-13411.

## 1. Null controls, H1b (13,186 segments, box 180 at 1.8272 A/px, cut 8 A = edge shell 42, 7.83 A)

Data: original; phase (phases past 8 A randomised, amplitudes kept); removed (content past 8 A replaced by
independent white noise with each image's own shell power: no signal amplitude or phase past the cut); noise (all
content replaced). Seeds 10-12. Starts: cylinder + lock 8 (defaults), map (the original data's 3.65 A helical map, no
joined iterations - itself a reference both halves share), cylinder lock 0, plain C1 Refine3D from the same map.
corrected = the job's reported curve; alone = plain FSC in the helical FSC mask of the halves' content past edge + 1
alone (high-passed BEFORE the mask: no spread from inside the band, no correction). Mean of 3 seeds, shells past the
cut:

| data | start | reported (A) | corrected +1..+7 | alone +2..+7 |
|---|---|---|---|---|
| phase | cyl + lock | 7.15 7.15 7.31 | 0.97 0.63 0.41 0.29 0.22 0.09 0.07 | 0.27 0.12 0.01 0.03 0.01 -0.02 |
| phase | map, no lock | 7.48 7.00 7.15 | 0.96 0.44 0.28 0.17 0.22 0.14 0.01 | 0.21 0.00 -0.06 0.05 0.06 -0.03 |
| phase | C1 (no screw) | 7.83 x 3 | 0.22 0.04 0.02 0.01 0.00 0.01 0.00 | 0.00 0.01 0.00 0.00 0.01 0.00 |
| removed | cyl + lock | 7.15 6.85 6.71 | 0.97 0.73 0.32 0.36 0.29 0.15 0.08 | 0.18 0.09 0.15 0.15 0.11 0.02 |
| removed | map, no lock | 7.15 7.00 7.15 | 0.96 0.59 0.25 0.21 0.26 0.15 -0.03 | 0.18 0.04 0.01 0.12 0.06 -0.08 |
| removed | C1 (no screw) | 7.83 x 3 | 0.22 0.04 0.02 0.00 0.01 0.00 0.00 | 0.00 0.00 -0.01 0.01 0.01 -0.01 |
| noise | cyl + lock | 8.89 8.66 8.89 | (crossing coarser than the cut; lock band 9.53 A: 2.4-3.4 shells past it) | |
| noise | map, no lock | 12.2 13.7 15.0 | | |

- Lock 0 from a cylinder never refined (22-55 A) for any data. The original data reach Nyquist (3.65 A) with lock or map.
- The effect appears without the lock (map start, no joined iterations) as far past the cut as with it; these
  controls do not isolate what the lock adds (the map start shares a reference too). The C1 refinement of the same
  data crosses at the edge shell in 6 / 6.
- Not only the mask correction's tail: with nothing past the cut in the data, the halves' past-cut content alone
  correlates (0.1-0.18 over 5 shells) after helical refinement, 0.00 after C1.
- Band-edge check (removed, lock): 7.83 / 7.83 / 6.71 A (misses in 1 of 3). Half-set record: "verified" for every
  phase / removed run (it checks provenance; the cut is unknown to it); pure-noise lock runs "unknown" (6-shell margin
  works there).

Fixed poses (Reconstruct C1 at each refinement's final poses, `fixed`), alone +2..+5: C1 halves 0.02 0.01 0.00 0.00
(rm10), 0.01 0.00 0.00 0.01 (rm11), -0.01 -0.01 -0.02 -0.01 (rm12), 0.04 0.03 0.01 -0.01 (ph10); the same halves
screw-averaged as reported 0.18 0.08 -0.01 0.00 / 0.00 -0.03 0.18 0.25 / 0.36 0.22 0.27 0.21 / 0.22 0.15 0.00 0.05 -
approximately equal with oversample 1 or 3 (within 0.01), larger with slab z 0.6. Alignment is not needed for it.

Mechanism (`scripts/helical_screw_mechanism.py`, CPU, box 96 at 1.2 A, cut 4 A; halves = S + c N + own noise 0.3,
S the band-limited synthetic helix, N shared band-limited not helical; input power past the cut S 0, N 0, noise 0.89;
alone +2..+5): no screw average 0.00; helix S only 0.33 0.14 0.03 0.01; c = 1: 0.82 0.67 0.47 0.35; 2 px edge 0.86 0.76
0.64 0.54; 16 px edge 0.77 0.54 0.30 0.16; oversample 3 0.82 0.66 0.43 0.30. The slab weights a(z - k rise) / sum vary
with z: each screw copy is modulated along z, which spreads the spectrum along kz, so the part of a map that is not
exactly helical under the imposed screw (and is shared: signal deviations, box ends, symmetry error) is carried shells
past a band edge, the same in both halves.

Verdict: with no information past 8 A in the data, the screw average makes the halves correlated there (fixed poses: C1
null, screw-averaged 0.1-0.36), on top of the mask-correction spread, and the reported resolution lies 3-8 shells past
the cut with and without the lock. The supplement's "no shared information past the cut" does not hold for the
reported curve: no data information passes, but the procedure puts correlated content there.

Tried, not a fix (not committed to celeris/): equal-weight screw copies from the whole box (no z-dependent weights in
the FSC region; `even_average` in the mechanism script). Synthetic S only 0.08 vs 0.33, c = 1 0.45 0.15 0.09 vs 0.82
0.67 0.47; fixed poses alone +2 0.17 / 0.07 / 0.22 / 0.20 vs 0.18 / 0.00 / 0.36 / 0.22; refinements with it still 7.15
7.15 7.31 (removed) and 7.48 7.00 7.48 (phase), pure-noise lock 7.65 A. A residual remains with exact 90 deg rotations
and at twist 0 (box 64 synthetic), so the slab weights are not the only source. Open: a band-preserving screw average
(or an estimator that reproduces this spread), then rerun these nulls.

## 2. Reruns with current main (filament halves, 8 px slab edge, halves kept)

| case | run | segments | half-map FSC 0.143 (shell / interp.) | band edge | FSC 0.5 | screw | time |
|---|---|---|---|---|---|---|---|
| H1 | chain 088-100 rerun (6 Refine3D, 4 CtfRefine, Ewald -1 in the last two) | 13,125 | 2.18 / 2.166 A | 2.178 A (same shell) | model 6SAE 2.193 A (FitModel placement); EMD-55006 2.08 A | 1.39842 A / -22.0362 deg C1 | 943.5 s for the chain (job timers 934 s), RTX PRO 4500 Blackwell |
| H2 | 009 -> 011 -> CtfRefine -> 013 (the preprint's 3.18 A) | 91,725 | 3.36 / 3.325 A | 3.287 A (2 finer) | model 3J6J 4.03 A; EMD-6428 4.2 A | 5.0586 A / -101.197 deg C1 | 4,114 s (cylinder 3,297 s), RTX 4500 Ada |
| H2 | + CtfRefine -> 015 | 91,715 | 3.29 / 3.28 A | 3.36 A (2 coarser: warning) | model 3J6J 4.03 A; EMD-6428 4.2 A | 5.0594 / -101.197 | +571 s |
| H3 | 278,161-segment selection, lattice 7.97 / 94.0, lock 8, n_iter 20 | 273,903 | 2.86 / 2.84 A | 2.865 A | EMD-60902 43 A | 8.1210 A / 92.154 deg (wrong lattice, cFAR 0.26) | 1,166 s, RTX 4500 Ada |
| H3 | start 7.971 / 93.61 | 273,903 | 2.97 / 2.955 A | 2.971 A | EMD-60902 43 A | 8.1830 / 91.793 | 944 s |
| H3 | 7.97 / 94.0, seed 1 | 273,903 | 2.97 / 2.936 A | 2.971 A | EMD-60902 43 A | 8.1223 / 92.058 | 994 s |
| H3 | 7.97 / 94.0 with e9f3698b (the preprint run's code) | 273,903 | 2.80 / 2.798 A | - | - | 8.1210 / 92.154 (trajectory within 0.0001) | 999 s |

- H1 reproduces (2.18 A, 6SAE 2.19 A). H2: the preprint's 3.18 A (before the 8 px edge) is 3.36 A now; map-model 4.03 A
  (was 4.09 A); the old jobs' band edge read-only 3.217 / 3.323 A.
- H3: not reproduced. Every start, current main and the preprint's code alike, drifts in the joined iterations
  (94.0 -> 92.6 by iteration 4) to the 92 deg lattice; the 8.001 A / 94.571 deg, 2.48 A run came from a project that no
  longer exists - different segments or settings, unknown. Drop the H3 numbers or rerun from that run's inputs.
- Side: `test_a_map_already_in_the_helical_frame_is_not_moved` fails on CPU on main e90d2248 (unrelated, pre-existing).

# Helical: the half-map nulls with and without the lock, and the preprint's helical numbers rerun (2026-11-17)

Post-fix status (2026-11-27): the plain C1 Refine3D arm (H1b) predate the 2026-11-25 refinement mask fix (1767a42a); not
rerun (record postfix-rerun-2026-11-27, section J).

Record `records/data/helical-rerun-2026-11-17.json` (no paths). Code: main e90d2248;
`scripts/helical_null_control.py` gained `randomise --mode remove`, `tail`, `tailtable`, `refine --hold` and a
past-cut column in `fixed`; `scripts/helical_rerun_chain.py` reruns a chain of finished jobs with the current code
(settings through `jobspec.settings_of`, inputs through `jobspec.input_refs`; the reported chains used raw params, and a
check found no difference for any of their jobs: all settings version 2, no `input_job`, the same inputs);
`scripts/helical_screw_mechanism.py` is the synthetic below. GPUs: RTX 4500 Ada and RTX PRO 4500 Blackwell (one per
job).

Case IDs (public data cited by the preprint): H1 = EMPIAR-13339 (H1b: its segments binned), H2 = EMPIAR-10031,
H3 = EMPIAR-13411.

## 1. Null controls, H1b (13,186 segments, 13,163 of them in the refinement as in helical-null case_02; box 180 at 1.8272 A/px, cut 8 A = edge shell 42, 7.83 A)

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

## Repeat at 1cfcef747: section 1 (records/data/helical-rerun-044.json, step1)

Row 72 at 1cfcef747 (0.4.4), cluster job 96789 (bundle TBC-maps, row72.sh): the binned TMV segments (H1b) with the content
past 8 Å removed (seeds 10-12, starts cyl_lock, map, spa_c1) or its phases randomised (seed 10, cyl_lock), and the
halves reconstructed at each refinement's final poses (five runs). The equal-weight screw average was not measured again.

| Statement | Value |
|---|---|
| C1 refinement (spa_c1), removed | reported 8.02 Å in each run (the last shell before the cut); content past the cut alone, mean of three runs per shell, at most 0.011 in absolute value |
| Screw average, removed, cylinder with the lock / map without it | reported 7.15 - 7.48 / 7.00 - 7.65 Å; content past the cut alone two shells past it 0.26 / 0.27 (means of three runs) |
| Phases randomised, cylinder with the lock | reported 7.31 Å, band-edge check 7.65 Å |
| Final poses, C1 halves | content past the cut alone within +-0.025 at shells +2 to +9 in all five runs |
| Final poses, screw-averaged halves | 0.16 - 0.37 at two shells past the cut in all five runs; down to -0.24 (five to eight shells past it) in three runs |

## Repeat at 1cfcef747: section 2 and the pilus (helical-rerun-044.json step2; pilus-vs-emd60902-044.json)

helical_rerun_chain.py remade each chain at 1cfcef747 (0.4.4) with the same settings and inputs; the jobs before each
chain (picking, extraction, 2D classes, initial model, and for TMV the first helical refinement) were not run again.

| Statement | Value |
|---|---|
| H1, TMV (cluster job 96786, one RTX 4500 Ada): six Refine3D and four CtfRefine from job 087's segments and job 036's poses and map (jobs 150-159) | 2.02 Å (interpolated 2.006) on 13,124 segments; band-edge check 2.005 Å, one shell finer; map-model FSC 0.5 against 6SAE 2.12 Å (FitModel's masked map-model FSC 0.5 2.15 Å, cc 0.705, mirrored hand); FSC 0.5 against EMD-55006 2.05 Å; rise 1.39848 Å, twist -22.03616 deg; 2,015 s for the ten jobs; job warning: references without padding (pad 1 at box 360, as the chain's settings ask) |
| H2, MAVS (cluster job 96787, one RTX 4500 Ada): cylinder start and chain (jobs 031-036) | cylinder 3.88 Å (91,845 segments, 1,673 s); 3.40 Å; after CtfRefine 3.25 Å (91,724; band-edge check in the same shell); after a second CtfRefine 3.32 Å (91,715; same shell); map-model FSC 0.5 against 3J6J 4.14 / 4.09 Å; FSC 0.5 against EMD-6428 4.2 Å for both |
| Pilus, EMPIAR-13411 (cluster job 96784, 4 x RTX 4500 Ada): final helical Refine3D (job 070) remade as job 071 from jobs 067-069 | 2.03 Å (interpolated 2.031; RELION's correction alone 2.032), unmasked 2.23 Å, 809,282 segments (136 duplicates removed); band-edge check in the same shell (148); rise 8.0023 / 8.0014 Å, twist 94.5760 / 94.5761 deg (half maps); FSC 0.5 against EMD-60902 2.09 Å in the job's mask, not crossed without a mask; same hand; half-set record "unknown"; 2,889 s |

Not repeated: section 2's H3 (lattice starts of the pilus at 7.97 Å, 94.0 deg; the 273,903-segment refinements). The
gallery cell of the pilus in Fig. 1b was rendered again from job 071's map (records/figures/fig1b/sources.json).

## Repeat at 1cfcef747 with padded references: H1 (records/data/helical-rerun-pad2-044.json)

The H1 chain above ran every Refine3D at pad 1 (the chain's own settings), and its final job carried the warning
"references without padding" with a half-set record "unknown" (filament_redone, pad1_references, helical_screw_shared).
The same chain at the same commit, in a fresh copy of the project, with pad 0 (automatic) for every Refine3D: the
automatic choice was pad 2 in all six (box 360). Cluster job 98406, one RTX PRO 4500 Blackwell (the pad-1 run: RTX 4500
Ada). FitModel, tmv_eval and the band-edge check as before. EMD-55006 is a map from the same EMPIAR images, not an
independent check; 6SAE is a model from another data set.

| Statement | pad 1 (cluster job 96786) | pad 2 (cluster job 98406) |
|---|---|---|
| Final half-map FSC 0.143, corrected (interpolated; RELION's correction alone) | 2.02 Å (2.006; 2.018) | 2.04 Å (2.041; 2.043) |
| Unmasked | 2.19 Å | 2.14 Å |
| Segments in the final map | 13,124 | 13,125 |
| Band-edge check | 2.005 Å, one shell finer | 2.043 Å, same shell (161) |
| Map-model FSC 0.5 against 6SAE (band means 3-2.3 / 2.3-2.0 Å) | 2.122 Å (0.671 / 0.502) | 2.122 Å (0.670 / 0.501) |
| FitModel: masked map-model FSC 0.5, cc, other hand | 2.15 Å, 0.705, 0.138 (mirrored hand) | 2.16 Å, 0.704, 0.137 (mirrored hand) |
| FSC 0.5 against EMD-55006 (same images) | 2.054 Å | 2.067 Å |
| Rise / twist | 1.39848 Å / -22.03616 deg | 1.3987 Å / -22.03617 deg |
| cFAR / about the axis | 0.63 / 0.94 | 0.60 / 0.94 |
| Ten jobs | 2,015 s | 1,195 s |
| Half-set record | unknown: filament_redone, pad1_references, helical_screw_shared | unknown: filament_redone, helical_screw_shared |

Half-map FSC, mean over 3-2.3 Å / 2.3-2.0 Å (reported corrected curve; unmasked in brackets): pad 2 0.705 / 0.305
(0.496 / 0.162); pad 1 0.699 / 0.308 (0.447 / 0.141). The project's own refinements on older code, read-only: job 100
(the chain's last job, first run, pad 1, 2.18 Å) 0.448 / 0.168; job 115 (the same at pad 2, 2.18 Å) 0.438 / 0.161; job
109 (an arm labelled leak in the project, 2.06 Å) 0.702 / 0.310.

Reading: padding the references did not change the half-map FSC (2.04 against 2.02 Å; band means within 0.006), and the
pad1_references reason left the record. The higher half-map FSC of the 1cfcef747 chain than of the first runs (2.18 Å)
is therefore not caused by pad 1. The map-model FSC against 6SAE, the independent measure, is the same at both
paddings (2.12 Å).

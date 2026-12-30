# Interoperability round trips with RELION 5 and cryoSPARC: the three real-data arms run again at the release code

The three real-data arms of `interop-roundtrip-2026-12.md` run again, unchanged, with the code of
commit 1cfcef747 (the 0.4.4 release code: ecf3711c9 with the RefineModel defaults and Class2D n_iter 25): same inputs,
same arguments, same pass rules (the amended reconstruction rule included). Script `scripts/interop_roundtrip.py` at
that commit; RELION 5.0.1 `relion_reconstruct` as the RELION oracle. One RTX PRO 4000 Blackwell (the arm c03 on the
CPU, as in the first run). Data: `records/data/interop-roundtrip-rc-2026-12-13.json` (the three records; paths not
kept, anonymous cases); the per-arm files `interop-roundtrip-{c03,i01-3d,i01-2d}-2026-12.json` hold the same records.
An earlier repeat at d69c56e0b and the first run are in the git history of these files.

## Results

c03 and i01 3D: every measured value equals the first run's (192 and 198 values, within 0.5 % / 1e-3). The checks all
pass as before. i01 2D runs Class2D, whose default number of iterations is now 25; its classes are rebuilt more
closely from both exports.

| Arm | Check | First run | Release code (1cfcef747) |
|---|---|---|---|
| c03 (RELION origin, 5,245 particles) | exports paired | 5,245 / 5,245 | 5,245 / 5,245 |
| | .star: rotation max, shift, defocus, images | 1.4e-5 deg, 0, 0, identical | 1.41e-5 deg, 0, 0, identical |
| | .cs: rotation max, shift max, defocus max | 2.8e-5 deg, 3e-7 A, 5e-7 A | 2.80e-5 deg, 2.8e-7 A, 5.0e-7 A |
| | relion_reconstruct of the export vs of the original | cc 0.99997, outer FSC 0.9999 | cc 0.99997 |
| | vs RELION's half-map sum: relion_reconstruct / Celeris Reconstruct | 0.888 / 0.895 | 0.888 / 0.895 |
| | Celeris vs relion_reconstruct; oracle mirrored | 0.945; 0.392 | 0.945; 0.392 |
| i01 3D (cryoSPARC origin, 4,000 of 47,846) | exports paired | 4,000 / 4,000 | 4,000 / 4,000 |
| | .star: rotation max, shift max, defocus max | 1.6e-5 deg, 2.4e-6 A, 5e-7 A | 1.56e-5 deg, 2.4e-6 A, 5.0e-7 A |
| | .cs: rotation max | 2.37e-5 deg | 2.43e-5 deg |
| | real-space cc vs the half-map sum: Celeris / relion_reconstruct of the export | 0.695 / 0.779 | 0.695 / 0.779 |
| i01 2D (49 cryoSPARC classes; Celeris K 20, 15,000 particles) | cryoSPARC's averages vs evaluate_cs rebuild, median cc | 0.778 | 0.778 |
| | Celeris classes vs rebuild of its .cs export, min / median cc | 0.497 / 0.850 | 0.646 / 0.854 |
| | Celeris classes vs rebuild of its .star export, min / median cc | 0.500 / 0.880 | 0.813 / 0.886 |
| | FRC 0.143 of the rebuilt halves: .cs weighted / median; .star weighted | 9.86 / 12.42; 8.17 A | 9.62 / 9.06; 8.18 A |

Times: the machine's load was not controlled (load average about 20-25), so the seconds in the records are not timings
and are not quoted.

## Reading

The round trips are unchanged at the release code: poses within 3e-5 deg, shifts and defocus within 5e-7 A
(the main text's bounds; largest values 2.80e-5 deg and 5.0e-7 A, c03's cryoSPARC export), images identical, and the
exported .star reconstructs in relion_reconstruct to the original's map (cc 0.99997).

## Per-shell FSC curves (added afterwards)

The record's maps summary holds the 0.5 / 0.143 crossings, the outer-half mean and the minimum of each FSC, not the
curves. `<paper campaign>/zl/add_r18_shells.py` recomputed the curves on the CPU from the half maps
that this run wrote (Celeris Reconstruct half maps; relion_reconstruct of the exported .star) and the original
refinements' half maps, with the run's own crop, soft sphere and FSC functions (the recorded fsc_min / fsc_outer are
reproduced exactly), and stored them in the data file under `arms.<arm>.per_shell`.

| Arm | Celeris minus relion_reconstruct, FSC with the original's half maps (half 1, half 2, sums) | FSC between the two reconstructions |
|---|---|---|
| i01 3D (96 px, 3.945 A/px, shells 1-48) | at most 0.033 in any shell; Celeris lower by at most 0.007 (shells 1, 3, 4, 7, 10: 38 A and coarser), higher in every shell at 34 A and finer, by more than 0.02 in shells finer than 22 A | min 0.924 (shell 48), 0.984 in shell 1 |
| c03 (128 px, 2.121 A/px, shells 1-64) | at most 0.022 in shells 1-61 (to 4.45 A); Celeris lower by up to 0.49 in shells 62-64 (4.38-4.24 A) | min 0.227 |

The first run's statements "every shell's FSC agrees within 0.01" and "Celeris against relion_reconstruct >= 0.984 in
every shell" (interop-roundtrip-2026-12.md) do not hold over all shells for these curves; under the amended per-shell
rule (within 0.02 of relion_reconstruct's in every shell to the compared Nyquist) neither arm passes in every shell.

## Diagnosis of the per-shell differences (added afterwards)

`records/data/interop-diag-044.json` reconstructs the record's own exports again on the CPU with Celeris at commit
1cfcef747 (the record's commit) and RELION 5.0.1 `relion_reconstruct`, varying one factor at a time: the insertion
limit, the padding, the interpolation envelope and the regulariser. Curves are FSCs with the original refinement's
half maps (half 1, half 2, half sums) in the record's crop and soft sphere; differences are maxima over the three.

| Arm | Comparison | Largest difference |
|---|---|---|
| c03 (RELION origin, 128 px, 2.121 A/px) | Celeris Reconstruct vs relion_reconstruct padding 1 (the record's pair), shells 1-61 (to 4.45 A) | 0.022 |
| | relion_reconstruct padding 1 vs padding 2, shells 1-61 | 0.024 |
| i01 3D (cryoSPARC origin, 96-px crop, 3.945 A/px) | Celeris padding 2 (the record's half maps) vs relion_reconstruct padding 1 (the record's pair) | 0.033 |
| | Celeris padding 2 vs relion_reconstruct padding 2 | 0.029 |
| | Celeris padding 2 with its trilinear envelope divided out vs relion_reconstruct padding 2 | 0.014 |
| | relion_reconstruct padding 1 vs padding 2 | 0.016 |

Celeris Reconstruct inserts frequencies to |k| <= b / 2 - 1 (`reconstruct.backproject`; refine_particles' last
reconstruction likewise), one Fourier pixel below Nyquist, and relion_reconstruct to r_max = b / 2. In c03 (128 px)
the half-sum FSC of shells 62 / 63 / 64 (4.38 / 4.31 / 4.24 A) reads 0.687 / 0.432 / 0.180 for Celeris and
0.719 / 0.712 / 0.665 for relion_reconstruct (padding 1, r_max 64); relion_reconstruct limited to r_max 63 reads
0.693 / 0.459 / 0.218, and Celeris with the limit patched to b / 2 (not the shipped code) 0.737 / 0.713 / 0.608. The
last two shells therefore hold little Celeris data, which is the "lower by up to 0.49" of the per-shell table above.

In i01 the remaining difference is the interpolation envelope: Celeris at padding 2 applies no gridding correction, so
its maps keep the trilinear kernel's real-space envelope sinc^2(pi x / (2 b)) per axis (0.81 at the box edge, 0.88 at
0.4 box), which acts as a slightly tighter mask; with that envelope divided out (or applied to relion_reconstruct's
maps: 0.009) the curves agree within 0.014, below the difference between relion_reconstruct at padding 1 and 2.
The FSC between the two reconstructions (half sums) has its minimum, in shell 48, at 0.955 (0.9549) when both are made
at padding 2 (relion_reconstruct padding 1 vs 2: 0.9549 as well) and 0.924 with relion_reconstruct at padding 1 (the
record's 0.924). A regulariser of 0.1 % instead of 2 % of each shell's mean weight changes Celeris's curves by at most
0.003 (0.032 against relion_reconstruct padding 1). Celeris's own half maps at padding 2 made on the CPU here equal the record's GPU half
maps in every curve to 4 decimals.

Runs: cluster job 97365 (reconstructions), 97387 (Celeris padding 2 arms of i01), 97385 / 97390 / 97392 (curves, envelope,
between-reconstruction FSCs), all on the CPU; scripts in the paper sources' campaign folder `interopdiag`.

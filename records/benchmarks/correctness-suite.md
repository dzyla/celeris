# Correctness suite for 0.4

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Release plan, Phase 1 item 4. Commit f0eb20292 unless stated; the freeze commit is later, so "What has to run again" names the
arms its changes touch. Cases of the movies-to-map part are anonymous (the mapping is in the private configuration); the FSC parity cases are named in their section.

| Part | Result |
|---|---|
| Movies to map on defaults | 3 of 3 correct |
| Round trips with RELION and cryoSPARC | 3 of 3 arms pass; the 3D cryoSPARC arm by a rule that was changed after its first result |
| FSC parity with relion_postprocess | 4 of 5 pass; the fifth has no defined crossing (RELION's own spread 6.85 - 8.66 A) |
| Noise controls | pass (nightly, 63d60c6c) |
| Regression guard | 6 of 6 not worse than the baseline (nightly, 63d60c6c) |

## Movies to map

Default chain, 100 movies each, symmetry and particle diameter stated, classes by the Live rule (<= 10 A; m2 relaxed to 15 A:
fewer than 3 classes passed). Correct = map-model FSC 0.5 within 2 x the reported resolution and finer than 12 A (the panel's
rule, written before the runs).

| Case | Symmetry | Particles | Reported (A) | Map-model FSC 0.5 (A) | Earlier run at b593e6df (A) | CC_mask | Wall time (s) |
|---|---|---|---|---|---|---|---|
| m1 | D7 | 47,540 | 2.69 | 2.79 | 2.79 | 0.82 | 2,183 |
| m2 | C1 | 7,972 | 4.19 | 4.41 | 4.46 | 0.78 | 2,353 |
| m3 | C3, tilted collection | 69,768 | 3.49 | 3.75 | 4.60 | 0.77 | 3,049 |

## Round trips

Method and rules: interop-roundtrip.md. Repeated here, every compared value as in that record's runs.

- c03, RELION 3D: 5,245 of 5,245 particles paired, rotation <= 1.4e-5 deg, shift 0; relion_reconstruct of the export against
  of the original cc 0.99997.
- i01, cryoSPARC 2D: cryoSPARC's averages against the rebuild of its alignments median cc 0.778; Celeris' classes against the
  rebuild of its exports 0.850 (.cs) and 0.880 (.star).
- i01, cryoSPARC 3D: 4,000 of 4,000 paired; the maps rebuilt from both exports equal the one from the original (cc 1.000). The
  first rule for this arm (real-space cc to cryoSPARC's map within 0.02 of relion_reconstruct's) FAILS: 0.695 against 0.783.
  It was replaced after that result was known, by FSC per shell within 0.02, which passes. The reason given
  then: the two reconstructions differ in their amplitude per shell, not in a convention.
  relion_reconstruct of the export against of the original (rule: cc > 0.999) read 0.977 in that record's run, put down to the original
  being cropped to 96 px first. Tested now: both at the full box cc 0.99991, pass; the original at the full box against itself
  cropped 0.977, with no export involved.

## FSC parity

Half maps and mask of five refinements, relion_postprocess with 3 random seeds against Celeris' RELION-style curve. Rule: within
one shell of RELION's resolution.

Cases (all public data): p1 and p2, two Refine3D jobs on EMPIAR-10204 (beta-galactosidase, the 24 movies of the RELION
tutorial, D2; box 256 at 1.2445 A); p3, a Refine3D job and p4, a reconstruction at fixed poses (Reconstruct), both on
EMPIAR-10081 (HCN1, C4; box 256 at 1.3 A); p5, a helical Refine3D job on EMPIAR-13339 (tobacco mosaic virus; box 180
at 1.8272 A). Each pair: the job's unfiltered half maps and its mask.

| Case | RELION, 3 seeds (A) | Celeris, RELION style (A) | Celeris, reported (A) | Mean difference of the curves | |
|---|---|---|---|---|---|
| p1 | 3.01 | 3.01 | 3.01 | 0.0013 | pass |
| p2 | 2.90 | 2.90 | 2.90 | 0.0019 | pass |
| p3 | 3.78 - 3.83 | 3.78 | 3.78 | 0.0014 | pass |
| p4 | 3.96 | 3.96 | 3.96 | 0.0016 | pass |
| p5 | 8.02 - 8.22 | 6.71 | 9.14 | 0.0194 | fail |

p5 is an older helical map with a small mask along the axis (8.7 % of the box), and phases randomised from 54.8 A. Its corrected
curve stays between 0.12 and 0.29 from 8.9 to 6.6 A, so noise decides where it first falls below 0.143. With ten seeds RELION
gives 6.85 - 8.66 A; the mean of its ten curves falls below 0.143 one shell from Celeris' (which averages 4 randomisations). No
defect was found. The case stays a fail under the rule as written; Celeris reports the coarser 9.14 A for it.

## Noise controls and regression guard

Nightly run on 63d60c6c. Noise controls: pure noise reports nothing past the start resolution (with and without the
dynamic mask), and known signal is reported at its resolution; all 15 passed. The checks of the opt-in hook for a third-party prior
(CELERIS_HONESTY_PRIOR) are not part of the nightly run; their last run, before this suite, failed. 0.4 ships no such prior.

Map-model FSC in a fixed band, baseline / this run: g1 0.529 / 0.545, g2 0.624 / 0.644, g3 0.671 / 0.694, g4 (local
refinement) 0.413 / 0.412, g5 0.584 / 0.609, g6 0.474 / 0.481.

## What has to run again on the freeze commit

- The regression guard and the noise controls (nightly, on main).
- A helical case from movies: the start search changed after f0eb20292. None of the three sets above is helical.
- The RELION round trip of a CtfRefine export: export.py changed (the refinement's poses, per symmetry copy).

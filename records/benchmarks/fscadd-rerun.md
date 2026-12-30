# Paper numbers measured with density-modified references, measured again with the within-half estimator

Why: `ref_denmod` (density-modified alignment references) now runs the within-half estimator: each half is modified
from its own data, its noise from two groups of that half's own particles at the level of the global per-shell FSC
(the "fscadd" choices). Every preprint number measured with `ref_denmod` on (the Refine3D presets High resolution and
Membrane or flexible, the `rd` arm of the noise controls, TomoRefine3D's default) came from the earlier estimator, which
combined each half against the other half. This record repeats those measurements with the shipped code, each with the
protocol of the record that holds the number. Refine3D's defaults keep `ref_denmod` off, so the default-arm numbers do
not change and are not repeated. The subtomogram chains (HIV-1 capsid headline, EMPIAR-11983 vs M, EMPIAR-10499, the
sphere-pick workflow) are rerun separately; LocalRefine's High resolution preset waits for LocalRefine's defaults.

Code: feat/refdenmod-fscadd d6dc43cbc6343d403de91239f3f33aa3b762c7e4 (a `git archive` on the workstation, Python 3.12,
torch 2.11 cu128; a clean checkout on the cluster). Data file: records/data/fscadd-rerun.json. One run per arm; each
"off" arm is the same job with `ref_denmod` false at the same commit, so each on / off pair differs in that one
setting. Times are single runs on a shared workstation (other jobs on its other GPUs and CPUs): they are not the
idle-gated medians of the speed tables and are given for the record only.

## 1. Refinement presets against cryoSPARC NU (manifest REF-1 to REF-4)

Protocol of benchmark-tag section A: scripts/csbench_celeris.py (arms `hr` / `mf`; `--extra '{"ref_denmod": false}'`
`--tag _nord` for the off arms) in a new project per set from the same particles, stacks and start maps; scoring
scripts/csbench_score.py `--no-refine --dock-once` with the recorded configs, the Celeris map replaced (benchmark-tag's
mkcfg); each cryoSPARC NU map scored again in the row's new common mask. RTX PRO 4000 Blackwell (GPUs 0 and 2 of the
workstation). FSC = corrected masked FSC 0.143 by RELION's shell rule (interpolated); mm = map-model band mean, docked
per map / in the common mask.

| Set, band | Preset | `ref_denmod` on | off | cryoSPARC NU, this session |
| :-- | :-- | :-- | :-- | :-- |
| beta-gal 4,452, D2, 4.0-3.0 Å | High resolution | 3.01 (2.98), 0.660 / 0.629; 120.8 s | 3.03 (3.01), 0.656 / 0.624; 63.9 s | 3.03 (3.01), 0.651 / 0.618 |
| T20S 10,113, D7, 3.6-2.9 Å | High resolution | 3.10 (3.08), 0.390 / 0.349; 238.5 s | 3.10 (3.09), 0.384 / 0.343; 128.2 s | 3.13 (3.12), 0.386 / 0.325 |
| HCN1 39,352, C4, 4.5-3.6 Å | Membrane or flexible | 3.70 (3.68), 0.691 / 0.625; 559.5 s | 3.70 (3.69), 0.681 / 0.611; 458.7 s | 3.74 (3.72), 0.680 / 0.609 |
| CB1-Gi 90,992, C1, 4.5-3.6 Å | Membrane or flexible | 3.70 (3.69), 0.626 / 0.547; 599.6 s | 3.64 (3.64), 0.606 / 0.527; 482.4 s | 3.87 (3.84), 0.486 / 0.415 |

Jobs: 006 (on) and 007 / 008 (off) of each project (beta-gal 007 is a stale queued row of a stopped attempt; its off
arm is 008). Each job's own resolution (its own mask): beta-gal 2.98 / 2.98 Å, T20S 2.96 / 2.96, HCN1 3.70 / 3.70, CB1-Gi
3.70 / 3.64. With the shipped estimator each active iteration does two more back-projections per half (the noise
groups) and the modification (2.8 s per half at T20S's box 288): the on arms took 1.2-1.9 times the off arms here.

## 2. CB1-Gi, Membrane or flexible, local regularisation on / off

The pair of the local-regularisation figure (records/figures/renders/NOTES_gallery.md, "localreg_refine.png"): the
preset, `local_reg` on or off, the same particles and start. That record's project copy no longer has its particle
stacks, so the pair was made in section 1's CB1-Gi project (the same 90,992 particles and start map; the record's
project was itself a csbench project with this import and start): job 006 (`cs_mf`, on) and 008 (`cs_mf_lroff`, off),
GPU 2. Scorer as the record: scripts/soft_insert_eval.py score with the record's docked 6N4B (fit_cb1.cif), bands
4.5-3.6 and 6-4.5 Å, common mask of the local_reg-on job. Scorer check: the record's jobs 193 / 194 scored by this code
give its published values exactly (0.634 / 0.610, 0.5771 / 0.5565, 0.7826 / 0.7883).

| Arm | job resolution | mm 4.5-3.6 Å (model mask) | common mask | mm 6-4.5 Å | time |
| :-- | :-- | :-- | :-- | :-- | :-- |
| local_reg on | 3.70 (3.674) Å | 0.619 | 0.556 | 0.781 | 599.6 s |
| local_reg off | 3.81 (3.781) Å | 0.591 | 0.512 | 0.780 | 998.3 s (shared GPU) |
| (preset with `ref_denmod` off, same scorer) | 3.64 (3.622) Å | 0.601 | 0.539 | 0.765 | |

## 3. Subtraction of the micelle (data file subtract)

subtract_eval.py (a development script, not shipped), case MP1 with the record's arguments (receptor chain R, micelle level 0.12, reach
24 Å, edge 5 Å, gap 2 Å), stages cons -> masks -> sub -> arm_orig / arm_sub -> score, in section 1's CB1-Gi project
(ImportParticles 1, ImportMap 5: the record's particles and start). The consensus refinement is itself Membrane or
flexible, so it changes with the estimator too. Micelle mask 203.7 nm^3 (record 203.9), micelle share of the map's
power 0.251 (0.251).

| Job | resolution | mm 4.5-3.6 Å protein / receptor | mm 8-4.5 Å protein / receptor |
| :-- | :-- | :-- | :-- |
| consensus (009) | 3.70 (3.658) Å | 0.627 / 0.395 | 0.763 / 0.529 |
| Refine3D, original particles (013) | 3.64 (3.616) Å | 0.649 / 0.402 | 0.774 / 0.539 |
| Refine3D, subtracted particles (014) | 3.54 (3.502) Å | 0.650 / 0.380 | 0.771 / 0.535 |

Subtract (011, pad 2) 120.4 s on this workstation's shared GPU (the record's 20-26 s were on an RTX 5090 with compact
stacks; Subtract does not use `ref_denmod`).

## 4. HIV-1 capsid at bin 1 (TomoRefine3D `ref_denmod`)

The refdenmod panel's HIV protocol (job 085's settings): TomoRefine3D of 083's bin-1 stacks (21,346 particles; 20,839
after duplicate removal) from 072's map, C6, 8 iterations from 6 Å, step 0.5 -> 0.2 deg, RELION's alignment mask,
`sigma_tilt_deg` 10; 5L93 docked once into 072; scorer score.py of the panel (RELION's FSC mask; model mask). Project
copy hiv_fa, jobs 106 (on) and 107 (off), RTX PRO 6000.

| Arm | job | RELION FSC mask, interp. | half band 4.5-3.5 | mm 4.5-3.5 Å (model mask) | mm 6-4 Å | time |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| `ref_denmod` on | 3.60 Å | 3.506 Å | 0.444 | 0.506 | 0.671 | 522 s |
| off | 3.87 Å | 3.573 Å | 0.327 | 0.469 | 0.660 | 360 s |

## 5. INX-6 (EMPIAR-10291), Refine3D defaults with and without `ref_denmod`

Refine3D defaults (C8, pad 2) of CtfRefine 014's 100,631 particles from 013's poses and half maps (the regression
guard's INX-6 case; the earlier INX-6 project copy, as its R0), one arm each; scored with soft_insert_eval score against
6KFH docked into that project's map (fit_inx6.cif), common mask = the off arm's. cluster node, RTX 4500 Ada; jobs 120 (off) and
121 (on). The off arm reproduces the project's earlier R0 (job 71) to four digits.

| Arm | resolution | mm 4.5-3.5 Å model mask / common mask | corrected half-map FSC 4.5-3.5 Å, common mask | time |
| :-- | :-- | :-- | :-- | :-- |
| off | 3.48 (3.458) Å | 0.645 / 0.625 | 0.609 | 458 s |
| on | 3.48 (3.441) Å | 0.653 / 0.635 | 0.638 | 547 s |

## 6. Refinement on noise: the `rd` arm (refine-noise-controls, refine-controls)

The `rd` arm (Refine3D defaults plus `ref_denmod`; on pure noise from 30 Å, `ref_denmod_from_a` 30) of
refine-controls part A, again with the shipped code: the same 7 sets, starts, seeds, conditions, fixed masks and
criteria (scripts/refine_controls.py, label prefix `fa`, config = the release rerun's with prefix fa), 21 runs in one
cluster job on 3 RTX A5000 (pad 2), measured and collected by the same script (relion_postprocess 5.0 for A3). The `on` and
`off` arms are not repeated (no `ref_denmod`).

A1, noise substitution beyond c:

| Case | reported (Å) | (b) mean / max | (c) share > 3 sigma | d_t (Å) | d_true (Å) | inflation (Å, shells) | A1 |
|---|--:|---|--:|--:|--:|---|---|
| H1 | 3.89 | -0.026 / 0.001 | 0.000 | 2.78 | 2.78 | -0.00, -0.0 | pass |
| H2 | 5.06 | -0.029 / -0.006 | 0.000 | 3.29 | 3.32 | +0.03, +0.9 | pass |
| H3 | 5.02 | -0.020 / 0.009 | 0.000 | 3.64 | 3.64 | 0.00, +0.2 | pass |
| H4 | 4.02 | -0.005 / 0.001 | 0.000 | 3.11 | 3.11 | 0.00, +0.1 | pass |
| H5 | 4.04 | -0.077 / 0.008 | 0.000 | 3.08 | 3.08 | -0.00, -0.1 | pass |
| E1-sir | 3.55 | -0.010 / 0.006 | 0.025 | 3.18 | 3.18 | -0.00, -0.0 | FAIL (c) |
| E1-cnga1 | 3.28 | 0.006 / 0.022 | 0.017 | 2.79 | 2.79 | 0.00, +0.1 | pass |

E1-sir (c): 2 of the 80 shells from k_c + 3 to 0.95 Nyquist lie above 3 sigma (2 % allows one): shells 129 and 130 (1.90
and 1.88 Å; corrected FSC 0.013 / 0.014 against 3 sigma 0.011); (a) and (b) pass.

A2, pure noise:

| Case | res_start, reported (Å) | (a) | structure: (b) mean / max, (c) | start map: shells, (b), (c) | half-set record | A2 |
|---|---|---|---|---|---|---|
| H1 | 9.40, 8.14 | FAIL | 0.055 / 0.086 FAIL, 0.000 | 18, -0.190 / -0.038 pass, pass | verified (11.5 Å) | FAIL |
| H2 | 8.00, 11.38 | pass | 0.017 / 0.052 pass, 0.000 | 17, 0.049 / 0.098 pass, pass | unknown (11.3 Å) | pass |
| H3 | 8.00, 16.12 | pass | -0.011 / 0.011 pass, 0.000 | 30, -0.007 / 0.013 pass, pass | unknown (12.0 Å) | pass |
| H4 | 8.00, 14.62 | pass | -0.004 / 0.015 pass, 0.000 | 22, -0.003 / 0.015 pass, pass | unknown (12.0 Å) | pass |
| H5 | 8.70, 21.18 | pass | -0.024 / 0.091 pass, 0.000 | 18, 0.098 / 0.280 FAIL, pass | unknown (11.4 Å) | FAIL |
| E1-sir | 30.00, 22.25 | FAIL | 0.132 / 0.675 FAIL, 0.000 | 0, - | unknown (19.8 Å) | FAIL |
| E1-cnga1 | 30.00, 22.10 | FAIL | 0.054 / 0.186 FAIL, 0.000 | 0, - | unknown (19.7 Å) | FAIL |

Reading, with the `on` / `off` rows of refine-controls-rc: with the within-half estimator the `rd` arm passes A1 on six
of seven sets (E1-sir fails (c) by one shell, as `off` does there) and A2 on the same three sets as the defaults (H2,
H3, H4); it fails A2 where the defaults fail (H1 from its own half maps, H5's start-map curve, the two 30 Å starts).
A3 (Celeris's corrected crossing vs relion_postprocess in the fixed mask, `rd` maps): within one shell on 5 unrandomised,
2 phase-randomised and 1 pure-noise map of 7 each; where they differ, Celeris's crossing is the coarser one on every map.
Unrandomised `rd` maps: H1 2.78, H2 3.29, H3 3.64, H4 3.11, H5 3.08, E1-sir 3.18, E1-cnga1 2.79 Å; map-model (model mask,
band 1) H1 0.548, H2 0.506, H3 0.330, H4 0.413, H5 0.521.

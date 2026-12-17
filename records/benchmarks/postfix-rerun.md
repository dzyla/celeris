# Post-fix rerun of the published refinement numbers (2026-11-27)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

The numbers the preprint and README cite come from the rerun of these rows at the benchmark tag bench-2026-11-27
(348ada74): benchmark-tag.md. This record stays as the bf535b1b run.

Why: commit 1767a42a (2026-11-25, follow-up 73a1a5be) changed `abinitio.refine_particles` with the dynamic solvent
mask (`mask` auto: Refine3D, LocalRefine, HeteroRefine, InitialModel's refinement stage, Subtract's dynamic mask;
Class3D classifies at fixed poses and does not call it). Before it, ONE mask made from the average of the two halves multiplied both half references (pure-noise
particles then reported 9.2 A from a 15 A start); each half reference now has the mask of its own map. The same commit
added a second phase randomisation to `corrected_masked_fsc`, from the unmasked FSC's 0.143 crossing (`LEAK_TH`), so
every corrected masked resolution can move. Not touched by the mask part: helical refinements, the tomography
refinement engine, static or user masks, mask sphere / none. An audit on 2026-11-27 found that every published
refinement number (README, preprint, docs, records/benchmarks) came from code before 1767a42a. This record holds the
reruns of those numbers. Data: records/data/postfix-rerun.json (both machines' result rows, no paths).

Code: every Celeris quality run here is origin/main **bf535b1b** (contains 1767a42a): a `git archive` on a workstation
(Python 3.12.16, torch 2.11.0+cu128) and a fresh clone on the cluster. Quality only. The runs give no time: the
published Celeris times stay as recorded; they were not re-measured on current code. cryoSPARC maps are unchanged and
are re-scored in each new common mask; cryoSPARC times are the idle medians of section C.

FSC = corrected masked FSC 0.143 by RELION's shell rule, the interpolated crossing in brackets, unless a row says
otherwise. mm = map-model mean FSC over the set's band, model mask (/ common mask where two values are given).

## Hardware

| Rows | Rerun | Record |
| :-- | :-- | :-- |
| A (Celeris vs cryoSPARC) | one RTX PRO 4000 Blackwell of a workstation per run; a step started only on a card with no other compute process; the CB1-Gi default run shared its card with another job for part of its run (quality only) | RTX PRO 4000 Blackwell |
| B (RELION comparison) | Celeris RTX PRO 6000 Blackwell Max-Q (HCN1 also on an RTX PRO 4000 as a control); RELION reruns RTX PRO 4000 | RTX PRO 4000 |
| D (one-machine chain), E (BGALFIT) | RTX PRO 6000 Blackwell Max-Q | D: RTX 5090 of another workstation; E: RTX PRO 4000 / 6000 |
| F (e2e_bench) | RTX PRO 4000 | RTX PRO 4000 |
| G (panel) | the cluster: RTX 4500 Ada (10025, 10216, 10028, 10097), RTX PRO 4500 Blackwell 32 GB (10671, 10345, 10444, 10031) | RTX 4500 Ada |
| H (local_reg) | the cluster: RTX 4500 Ada (H1, H3, H4, X1), RTX PRO 4500 Blackwell (H2, H5), RTX A5000 (D1-D5) | RTX 4500 Ada; RTX A5000 (D1-D5) |

## Deviations from the protocols

1. Stack copies (A). The stack folders that the cryoSPARC imports of beta-gal 4,452 and HCN1 39,352 used are deleted;
   complete, identical copies were used (every slice of the .star present). Check: the pre-fix code (02a07ebf and
   1ca9d6be) on the copies gives the recorded beta-gal maps exactly (every score equal to the recorded median run to the
   printed digit); HCN1 controls land within run-to-run spread (Membrane or flexible 0.6998 vs 0.6999, defaults 0.655 vs
   0.652). T20S, CB1-Gi and 153k use the original stacks; stars and start maps md5-identical to the recorded ones.
2. One Celeris run per arm in A (the record's values are medians of three idle runs; B: two runs per set, as
   recorded). The record's own repeats spread by 0.0003 in mm (CB1-Gi Membrane or flexible) and were not bit-identical
   on HCN1 / T20S.
3. RELION-comparison maps deleted (B). The study's RELION and Celeris maps and scores were removed in a 2026-11-26
   cleanup and not archived.
   - beta-gal, T20S: RELION's default Refine3D was run again with the study's harness (`scripts/relion_compare.py
     relion SET refine3d`, RELION 5.0.1 d476e6, the recorded command) on the particles and half split exported from
     this rerun's Celeris refinement, then `relion_compare.py score` as recorded. It reproduces its published values to
     about 0.003 (table B). Blush arms not rerun (`mask_from` excludes them, so they do not enter the mask).
   - HCN1 8,000: only RELION's three idle-machine default runs and the halves of the mask and Blush arms remain; the
     first-session default and repeat maps, part of the published mask, are gone. RELION idle runs 1 and 2 take their
     place in the mask. Mask "old" = that composition with the pre-fix Celeris idle runs 1 and 2: it reproduces the
     published Celeris values (0.353 / 0.234). Mask "new" = the same with this rerun's two Celeris runs: the values
     in table B.
4. Row D, RELION side: R2's final halves, PostProcess, Refine3D 2 half 1 and Polish output (about 850 MB) were copied
   from the record's workstation to the rerun workstation. Scored with `--no-refine --dock-once` (the record scored
   without `--no-refine`): the per-map map-model values do not depend on it; the refined-model scores (CC_mask, Q,
   Ramachandran) were not redone. Row D is not like-for-like: the chain does not reproduce across machines even at the
   record's code (2397d412 on the rerun card: Select 4,645 vs 4,916 on the RTX 5090, Sharpen 2.98 A, common tool
   2.98 (2.969), mm 0.676 / 0.678). The fix's own effect is 1ca9d6be vs bf535b1b on the same card with identical
   upstream steps (Select 5,199; 4,646 extracted; 4,638 polished).
5. Row E (BGALFIT): the recorded driver. Q window rule of NOTES_bgal2 round 5 (`modelval.q_scores`, heavy atoms, mean
   of per-residue means, chain A 684-693); on the recorded files it gives 0.4416 / 0.4815 (published 0.442 / 0.481).
   The new map came out in the other hand (FitModel `hand_flipped`; the ab initio hand is arbitrary): Q in the mirrored
   maps (the mirrored DM map equals FitModel's `map_fitted_into` to 4 digits of Q). Upstream steps changed since
   2397d412 (Select 5,199 vs 5,753); a 1ca9d6be control on an RTX PRO 4000 gave Select 5,439 / 4,841 particles, so the
   chain's particle count also depends on the card and run.
6. Row F (e2e_bench): 3 runs instead of 9.
7. Row G (panel), full route: `scripts/panel_run.py run panel.json ID --arms default`, one LSF job per entry, same
   panel.json, 100 movies and stated inputs, no purge, fresh projects (the 11-13 and 11-21 projects unchanged except
   the fix-only jobs below). Differences: GPU (above); since 8328b63c the harness's Select also leaves out classes at
   one detector position (07a8f28c, the Live rule); every upstream stage (MotionCtf, Pick, Extract, Class2D,
   InitialModel) reruns, so old -> new holds every change merged between 8328b63c and bf535b1b, not the fix alone
   (10097: Select kept 68.6k particles vs 54.0k, InitialModel 5.88 vs 8.18 A). 10345: select rule relaxed to 20 A (27
   classes; 11-21: 3 classes at 10 A).
   Fix-only arm (not in the record): one Refine3D per non-helical entry at bf535b1b in the 11-21 project, same input
   (InitialModel job 8) and settings (symmetry only), labels `fix1127`. Scoring (`panel_run.py score`) ran as separate
   jobs: the in-job scoring child failed with "CUDA device busy" while the refinement held the Exclusive_Process GPU.
8. Row H (local_reg, C6): same harness (`scripts/localreg_heldout.py` at bf535b1b, unchanged since 407d253e except a
   docstring path), cfg, bands, arms off / on / lr, seeds 0-2, rotating order, one LSF job per case.
   - Job labels `lrr_<arm>_s<seed>` instead of `lrh_*`, through a 6-line wrapper that patches `label()` (the harness
     reuses a finished job of the same label and would have returned the 11-17 jobs); harness otherwise unchanged.
   - Held-out placements (dock.json / fit.cif) copied from the 11-17 run (the protocol fixes the placement once per
     set, in the unchanged reference refinement).
   - Development sets: the 11-17 copies of the regression-guard projects are gone; fresh copies of the five guard
     projects were made. D common mask = the new `lrr_off_s0` job, as the protocol prescribes. The first D1-D5
     submissions failed on the missing projects; each was resubmitted once after the copy.
   - Effective settings identical to 11-17 in every arm and case; `membrane` auto detected in the same cases (H2, H3,
     D1, D2, D5) on 3 of 3 seeds. 99 refinements + 9 of X1 finished, none failed; largest map-model FSC 0.5 5.89 A
     (H2): no wrong map.

## The scorer alone (pre-fix maps scored by bf535b1b, same configs)

Resolution and mm columns unchanged to 0.001-0.003 (both programs); interpolated crossings move by at most 0.005 A.
The mean FSC over a band drops by 0.003-0.015; on cryoSPARC NU halves by 0.007-0.012 (beta-gal NU 0.426 -> 0.419,
CB1-Gi NU 0.290 -> 0.278, T20S NU 0.274 -> 0.265). So every band-FSC number of either program moves by this much from
the scorer alone, even where the map does not.

## What the fix itself moves (same RTX PRO 4000, same inputs, bf535b1b scorer)

1ca9d6be = parent of 1767a42a (pre-fix main).

| Arm | 1ca9d6be | 1767a42a | bf535b1b |
| :-- | :-- | :-- | :-- |
| beta-gal 4,452 defaults, mm (per map) | 0.669 | 0.650 | 0.649 (one placement 0.648 -> 0.647: the per-map docking moved, the one-placement value did not) |
| beta-gal 4,452 High resolution | 3.01 (2.979), 0.661 | 2.98 (2.976), 0.674 | 2.98 (2.975), 0.660 (one placement 0.675) |
| HCN1 39k defaults | 3.83 (3.783), 0.652 | 3.74 (3.734), 0.660 | 3.78 (3.761), 0.661 |
| HCN1 39k Membrane or flexible | 3.66 (3.632), 0.700 | 3.70 (3.679), 0.702 | 3.70 (3.670), 0.699 |
| RELION-comparison HCN1 8,000, mm model / common mask | 0.353 / 0.233 | 0.343 / 0.227 | 0.335 / 0.221 (0.333 / 0.220 and 0.334 / 0.220 on the RTX PRO 6000) |

Pre-fix controls (pre-fix code on the rerun's inputs):

| Control | Result |
| :-- | :-- |
| A, beta-gal (02a07ebf, 1ca9d6be) on the stack copies | the recorded maps exactly |
| A, HCN1 (02a07ebf) on the stack copies | within run-to-run spread: MF 0.6998 vs 0.6999, defaults 0.655 vs 0.652 |
| D, 1ca9d6be, same card and upstream as the rerun | 2.95 (2.94), mm 0.704 (Celeris frame) / 0.714 (RELION frame) |
| D, 2397d412 (the record's code) on the rerun card | Select 4,645, Sharpen 2.98 A, common tool 2.98 (2.969), mm 0.676 / 0.678 |
| E, 1ca9d6be (RTX PRO 4000) | 4,841 particles, Refine3D 2.92 (2.914), DM 2.66 A, Q 0.459 (DM) / 0.415 (sharpened) |
| F, 1ca9d6be once | final 2.99 (2.983), 3.5-3.0 A band 0.648, first Refine3D band 0.586: the F change predates the fix (between 40d947af and 1ca9d6be) |
| G, fix-only arm (bf535b1b Refine3D from the 11-21 InitialModel) | all seven non-helical verdicts as on 11-21 (table G) |

## A. Celeris vs cryoSPARC, same particles and start map (manifest REF-1 to REF-4, DEF-1 to DEF-3, REF-L)

Old Celeris = median of three idle runs: 40d947af (beta-gal, T20S, HCN1), e90d2248 (CB1-Gi), 3875d516 (153k).
Scoring: `scripts/csbench_score.py --no-refine` with each recorded config, the Celeris map replaced; mm with the model
docked per map (the published summary value) except the 153k row (one placement). cryoSPARC maps unchanged, re-scored
in the new common mask.

| Set, band | Arm | Celeris old | Celeris new | cryoSPARC arm: old -> new |
| :-- | :-- | :-- | :-- | :-- |
| beta-gal 4,452, D2, 4.0-3.0 A | defaults | 3.15 (3.13), 0.669 | 3.15 (3.13), 0.649 | homogeneous 3.03 (3.03), 0.652 -> 0.652 |
| | High resolution | 3.01 (2.98), 0.661 | 2.98 (2.98), 0.660 | NU 3.03 (3.01), 0.651 -> 0.651 |
| T20S 10,113, D7, 3.6-2.9 A | defaults | 3.16 (3.13), 0.375 | 3.13 (3.13), 0.376 | homogeneous 3.16 (3.15), 0.381 -> 0.381 |
| | High resolution | 3.10 (3.08), 0.391 | 3.10 (3.08), 0.390 | NU 3.13 (3.12), 0.386 -> 0.386 |
| HCN1 39,352, C4, 4.5-3.6 A | defaults | 3.83 (3.78), 0.652 | 3.78 (3.76), 0.661 | homogeneous 4.27 (4.25), 0.509 -> 0.510 |
| | Membrane or flexible | 3.66 (3.63), 0.700 | 3.70 (3.67), 0.699 | NU 3.74 (3.73), 0.680 -> 3.74 (3.72), 0.680 |
| CB1-Gi 90,992, C1, 4.5-3.6 A | defaults | 3.81 (3.79), 0.596 / 0.510 | 3.81 (3.76), 0.593 / 0.508 | homogeneous 4.20 (4.17), 0.358 / 0.253 -> 0.357 / 0.252 |
| | Membrane or flexible | 3.64 (3.60), 0.643 / 0.569 | 3.64 (3.61), 0.640 / 0.565 | NU 3.87 (3.83), 0.486 / 0.415 -> 3.87 (3.84), 0.486 / 0.415 |
| beta-gal 153,345 at 320 px, D2, 3.2-2.6 A, one placement | defaults (large_set auto) | 2.67 (2.665), 0.596 / 0.5615 | 2.67 (2.664), 0.596 / 0.562 | homogeneous 2.69 (2.689), 0.590 / 0.549 -> 2.69 (2.691), 0.591 / 0.549 |

One-placement values (beta-gal 4,452): defaults 0.648 -> 0.647; High resolution 0.663 -> 0.675 (cryoSPARC NU 0.651 ->
0.663 in the new mask). The 153k row without large_set (2.66 A interpolated, 0.597 / 0.563) was not rerun.

Each job's own resolution (its own dynamic mask), old -> new: beta-gal defaults 3.046 -> 3.035, High resolution 2.949
-> 2.951; T20S defaults 3.063 -> 2.957, High resolution 2.929 -> 2.942; HCN1 defaults 3.781 -> 3.767, Membrane or
flexible 3.617 -> 3.662; CB1-Gi defaults 3.766 -> 3.75, Membrane or flexible 3.545 -> 3.567; 153k 2.663 -> 2.662.

Reading: beta-gal defaults 0.649 against cryoSPARC homogeneous 0.652 (was 0.669 against 0.652). Presets
vs NU, half maps (interpolated): beta-gal 2.98 vs 3.01, T20S 3.08 vs 3.12, HCN1 3.67 vs 3.72, CB1-Gi 3.61 vs 3.84 A.
Defaults: HCN1 3.76 vs 4.25 A, CB1-Gi 3.76 vs 4.17 A. The earlier sentence "with the version first compared, the HCN1
map-model FSC at Celeris's defaults was 0.477, against 0.652 in the table" reads 0.661 for the table value.

## B. RELION comparison (record relion-compare; relion_postprocess in one common mask, one placement)

| Set, band | Celeris old | Celeris new | RELION old -> rerun / same map re-scored |
| :-- | :-- | :-- | :-- |
| beta-gal 4,452, 4.0-3.0 A | 3.15 (3.12), 0.652 / 0.618 | 3.12 (3.12), 0.651 / 0.617 (2 runs identical; own 3.06 A as before) | rerun 3.19 (3.17), 0.615 / 0.576 -> 3.19 (3.18), 0.612 / 0.573 |
| T20S 10,074, 3.6-2.9 A | 3.13 (3.12), 0.375 / 0.311 | 3.13 (3.12), 0.375 / 0.311 (own 2.96 A as before) | rerun 3.18 (3.16), 0.344 / 0.277 -> 3.18 (3.16), 0.343 / 0.276 |
| HCN1 8,000, 4.5-3.6 A | 4.56 (4.555), 0.353 / 0.234 | 4.56 (4.543 / 4.557), 0.335 / 0.221 (RTX PRO 4000; 0.333 / 0.220 and 0.334 / 0.220 on the RTX PRO 6000); own 4.56 A | default, idle median: same maps, new mask 7.08 (6.97), 0.127 / 0.069 -> 7.08 (6.99), 0.127 / 0.069 |

HCN1 RELION arms, same maps in the new mask: solvent mask from the start 6.93 (6.84), 0.215 / 0.133 (unchanged);
solvent mask from its first map 6.93 (6.80), 0.225 / 0.138 (unchanged); Blush 5.84 (5.78), 0.273 / 0.173 (unchanged);
solvent mask + Blush 4.69 (4.68), 0.320 / 0.210 -> 4.69 (4.68), 0.321 / 0.210. The closest result of the study (RELION
with Blush and a solvent mask on HCN1) stays 0.13 A coarser by the shared rule (4.69 vs 4.56 A) and is 0.014 lower in
mm (0.321 vs 0.335; was 0.033).
Celeris and RELION times: unchanged (speed rows, not rerun). New-mask composition: deviation 3.

## C. cryoSPARC idle times

cryoSPARC v5.0.6, one RTX PRO 4000 Blackwell, 2026-11-26/27: each recorded paper job made again with its own type,
inputs and user-set parameters; idle gate before and during every run (the last 5 min >= 28 samples 10 s apart, 1-min
load < 8, no compute process on any GPU; a run counts only if no other compute process appeared and other processes
used < 1 core whenever the load reached 8); particle cache warm (an untimed cache job first, no cache misses in a timed
job); median of random_seed 1-3 (range in the data file, `cryosparc_idle_times`). Source: the program-comparison
record records/benchmarks/program-compare.md, section 3 (Window 1; protocol in its section 2), data
records/data/program-compare.json, scripts/cs_paper_rerun.py (the reruns) and scripts/idle_gate.py (gate,
sampler, run wrapper). "Recorded" = the single job of 2026-11-04, run while other jobs used
the workstation's other cards.

| Job | Idle median s (recorded) |
| :-- | :-- |
| 2D: beta-gal 4,452 K 20 / HCN1 K 50 / T20S K 50 / beta-gal 348k K 100 | 125.7 (123.4) / 146.2 (136.4) / 138.0 (132.4) / 442.2 (431.6) |
| Ab initio: beta-gal D2 / HCN1 C4 / T20S D7 | 207.2 (193.8) / 238.9 (218.0) / 569.1 (1,370.8; seeds 380-1,029 s) |
| NU: beta-gal / T20S / HCN1 / CB1-Gi | 199.0 (195.8) / 349.9 (342.1) / 412.2 (431.0) / 361.9 (312.2) |
| Homogeneous: beta-gal / T20S / HCN1 / CB1-Gi | 109.5 (100.7) / 127.1 (127.4) / 203.4 (210.8) / 209.2 (194.8) |

Not re-timed: beta-gal 153k homogeneous (374 s) and NU (1,456 s), single runs. Ratios of a Celeris time to a cryoSPARC
time use the kept Celeris time and these idle cryoSPARC times.

## D. One-machine beta-gal chain (record speed-controlled; rerun on an RTX PRO 6000, the record's on an RTX 5090)

| Value | Old (2397d412) | New (bf535b1b) |
| :-- | :-- | :-- |
| Select auto / final particles | 4,916 / 4,383 | 5,199 / 4,638 |
| Refine3D 1 / 2 / 3, own | 3.03 / 2.95 / 2.87 A | 3.03 / 2.98 / 2.92 A |
| Sharpen | 2.92 A (2.91), B -50 | 2.92 A, B -51 |
| Common tool, Celeris frame: Celeris FSC, mm | 2.92 (2.91), 0.701 | 2.98 (2.96), 0.690 |
| Common tool, Celeris frame: RELION mm | 0.700 | 0.674 |
| Common tool, RELION frame: Celeris / RELION mm | 0.708 / 0.675 | 0.715 / 0.675 |
| Matched particles (R2's 4,501): Celeris own | 2.90 (2.88) | 2.90 (2.886) |
| Matched particles, common tool: Celeris / RELION | 2.92 (2.90), 0.690 / 2.95 (2.93), 0.683 | unchanged: 2.92 (2.90), 0.690 / 2.95 (2.92), 0.683 |

The 1ca9d6be control on the same card and upstream (2.95 (2.94), 0.704 / 0.714) shows that most of this row's change
is the card and upstream steps, not the fix. README "0.70 / 0.71" -> 0.69 / 0.72; "both 2.92 A" in the common tool ->
Celeris 2.98 A, RELION 2.92 A.

## E. BGALFIT chain (records/figures/renders/NOTES_bgal2.md)

| Value | Old (2026-11-17 run) | New (bf535b1b) |
| :-- | :-- | :-- |
| Refine3D final | 2.90 A (2.882), 5,105 particles | 2.92 A (2.914), 4,637 particles |
| DensityModify (cross-validated) | 2.63 A | 2.68 A |
| Q, chain A Glu684-Gln693, DM / sharpened | 0.481 / 0.442 | 0.460 / 0.437 (mirrored maps) |
| FitModel cc / CC_mask after morph | 0.776 / 0.870 | 0.769 / 0.877 |

The figures and captions show the 2026-11-17 run and keep its numbers.

## F. e2e_bench beta-gal (record benchmark-e2e, "Run 2 again"; 3 runs on an RTX PRO 4000 instead of 9)

| Value | Old (9 runs, 40d947af) | New (3 runs) |
| :-- | :-- | :-- |
| Final FSC | 2.97 A (2.965) | 2.99 A (2.975-2.983) |
| Map-model FSC 0.5 | 2.988 A | 2.989-2.991 A |
| Bands 8-5 / 5-4 / 4-3.5 / 3.5-3.0 A | 0.882 / 0.912 / 0.833 / 0.657 | 0.882 / 0.910 / 0.833 / 0.652 (0.651-0.653) |
| First Refine3D; its 3.5-3.0 A band | 3.09 A; 0.596-0.599 | 3.09 A (3.075-3.086); 0.588-0.589 |

1ca9d6be control: 2.99 (2.983), 0.648: the change predates the fix.

## G. Default-route panel (record panel-rerun, Phase 1)

Resolution / map-model FSC 0.5 (A); correct = map-model within 2 x the resolution and finer than 12 A.

| EMPIAR | Old (11-21, 8328b63c) | New, full route (bf535b1b) | Fix-only Refine3D (bf535b1b) |
| :-- | :-- | :-- | :-- |
| 10025 T20S | 2.69 / 2.78 correct | 2.71 / 2.78 correct (CC_mask 0.83, 37 classes) | 2.69 / 2.78 correct |
| 10216 apoferritin | 2.12 / 2.11 correct | 2.15 / 2.15 correct (0.83) | 2.12 / 2.11 correct |
| 10028 80S | 4.16 / 4.43 correct | 4.16 / 4.44 correct (0.77) | 4.16 / 4.40 correct |
| 10097 HA, tilted | 7.45 / 7.77 correct | 3.42 / 4.55 correct (0.73; Select 68.6k vs 54.0k particles, InitialModel 5.88 vs 8.18 A) | 7.29 / 8.39 correct |
| 10671 CGRP receptor | 11.95 / 14.0 poor | 12.45 / 14.1 poor (fit cc 0.39 vs 0.35) | 11.95 / 14.06 poor |
| 10345 integrin + 2 Fabs | 9.22 / 31.4 wrong | 19.37 / 20.7 poor (2 x rule passed, 12 A bound not; select rule at 20 A, 27 classes) | 9.68 / 31.0 wrong |
| 10444 CALHM1 | 3.54 / 21.2 wrong | 3.43 / 7.21 wrong by the 2 x rule (7.21 > 6.86; fit cc 0.60 vs 0.36 other hand, 8-5 A band 0.45; one run, near the line) | 3.43 / 21.2 wrong |
| 10031 MAVS (helical) | 4.26 / 7.16 correct | 4.38 / 7.04 correct | - |

Still 5 of 8 correct. The fix alone moves the reported resolution by -0.16..+0.46 A and the map-model FSC 0.5 by
-0.36..+0.62 A, with every verdict unchanged.

Warnings (InitialModel / Refine3D / Sharpen of each entry): each of the three maps that are not correct carries a
warning that says "the map may be wrong": 10345 from the check of the 2D classes against the map's projections
(InitialModel and Refine3D), 10444 from the anisotropy clause of the directional FSC (Refine3D; sphericity 0.81, 4.2 x),
10671 from the same clause (InitialModel and Refine3D). On 11-21 none of the three had such a warning (their
anisotropy warnings then had no such clause). By the record's original S2 rule (class check or duplicates warning
only): 1 of 3 (10345). Correct maps: 10031 (helical) carries "the helical symmetry may be wrong" (cFAR 0.33), a false
alarm on a correct map; 10097 a tilted-data note; 10028 anisotropy / view warnings without the "may be wrong" clause.
Fix-only arm: 10345's Refine3D says "narrow range of views: the map may be wrong", 10671's "anisotropic resolution:
the map may be wrong"; 10444's anisotropy warning carries the same clause ("the map may be wrong - its resolution differs 4.4 x between directions").

Not rerun: Phase 2 (engine values, S2 feature counts 96 / 245, 0 / 207 and the AUCs), the stress cases. Panel times
(24-37 min) are not a speed protocol and were not re-measured.

## H. Local regularisation, held-out and development (record localreg-heldout, C6 protocol at bf535b1b)

D = mean paired difference on - off over 3 seeds; s its sd; T = max(0.004, 2 s / sqrt(3)). Arm values: mean band mm
of 3 seeds.

| Case | off / on / lr, old | off / on / lr, new | D old -> new | Reading old -> new |
| :-- | :-- | :-- | :-- | :-- |
| H1 TRPV1 EMPIAR-10059 | 0.4844 / 0.5219 / 0.5222 | 0.4857 / 0.5218 / 0.5217 | +0.0375 -> +0.0361 | improved |
| H2 GLP-1R-Gs EMPIAR-10673 | 0.3584 / 0.4521 / 0.4312 | 0.3514 / 0.4518 / 0.4323 | +0.0937 -> +0.1004 | improved |
| H3 tri-snRNP EMPIAR-10073 | 0.2713 / 0.3078 / 0.3023 | 0.2717 / 0.3084 / 0.3024 | +0.0365 -> +0.0367 | improved |
| H4 Pf80S EMPIAR-10028 | 0.3791 / 0.3904 / 0.3904 | 0.3872 / 0.3979 / 0.3979 | +0.0113 -> +0.0108 | improved |
| H5 apoferritin EMPIAR-10146 | 0.4791 / 0.4902 / 0.4902 | 0.4780 / 0.4916 / 0.4905 | +0.0111 -> +0.0136 (s 0.0154 -> 0.0058, T 0.0178 -> 0.0066) | unchanged -> improved |
| X1 PfCRT EMPIAR-10330 (apart) | 0.6366 / 0.6880 / 0.6879 | 0.6373 / 0.6881 / 0.6881 | +0.0514 -> +0.0507 | improved |
| D1 HCN1 EMPIAR-10081 | 0.5258 / 0.6667 / 0.6440 | 0.5259 / 0.6680 / 0.6497 | +0.1409 -> +0.1421 | improved |
| D2 CB1-Gi EMPIAR-10288 | 0.4864 / 0.5869 / 0.5750 | 0.4892 / 0.5943 / 0.5803 | +0.1005 -> +0.1050 | improved |
| D3 beta-gal EMPIAR-10204 | 0.5223 / 0.5270 / 0.5270 | 0.5223 / 0.5271 / 0.5271 | +0.0047 -> +0.0048 | improved |
| D4 T20S EMPIAR-10025 | 0.6153 / 0.6267 / 0.6267 | 0.6148 / 0.6267 / 0.6267 | +0.0114 -> +0.0120 | improved |
| D5 INX-6 EMPIAR-10291 | 0.4694 / 0.4847 / 0.4820 | 0.4756 / 0.4910 / 0.4878 | +0.0153 -> +0.0153 | improved |

Held-out verdict: 4 improved + 1 unchanged -> 5 of 5 improved, 0 worse; median D 0.0365 -> 0.0361. Development: 5 of
5 improved as before, median 0.0153. H5 per seed +0.0132 / +0.0195 / +0.0080 (was -0.0037 / +0.0271 / +0.0099).
lr - off: H1 0.0379 -> 0.0360, H2 0.0728 -> 0.0809, H3 0.0310 -> 0.0307, H4 0.0113 -> 0.0107, H5 0.0112 -> 0.0125
(unchanged -> improved). Half-map FSC 0.143 in the common mask within 0.05 A of 11-17 except D4 on / lr 3.079 ->
3.006 A. Not rerun: DensityModify on these maps and the Phenix comparison (inputs = the 11-17 `on` seed 0 maps);
the seconds per job (shared nodes; not re-measured).

## J. Not rerun

| Item | Why |
| :-- | :-- |
| Every Celeris time and every speed ratio | needs the idle timing protocol; not re-measured in this record |
| 153k without large_set (README REF-L row) | not in this rerun |
| gain-estimate, packed-store, im-start-choice, heterogeneity (Class3D / HeteroRefine), picking-vs-topaz-3d, refine-scaling, large-refine-speed lever arms, tm2d-audit, helical-null SPA control, helical-rerun C1 arm, cb1-end-to-end, live-sim (Live 2.95 A), benchmark-e2e rows other than "Run 2 again" | outside the brief; their records say "not rerun" |
| DensityModify on Celeris half maps (localreg-heldout DM rows, denmod-vs-phenix CB1-Gi, ref_denmod) | inputs are the pre-fix maps |
| Ab initio FSC 0.5 rows, soft-insertion rows, CB1-Gi gallery 3.75 A, Apple M4 Pro 3.16 A, the tutorial chains of docs/benchmarks.html | outside the brief |
| RELION's Blush and mask arms on beta-gal / T20S; row D's RELION side; refined-model (modelval) tables | deleted and not needed for the mask; R2 maps used as recorded; `--no-refine` throughout |
| Panel Phase 2, S2 feature counts and AUCs | outside the brief |
| BGALFIT and gallery renders, figures | they show the run drawn |

Tomography (TomoRefine3D / SubtomoRefine / STA) and helical refinements are outside the mask part of the fix; only the
`LEAK_TH` part can move their corrected masked resolutions.

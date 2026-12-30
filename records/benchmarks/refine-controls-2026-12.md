# Refine3D FSC-inflation controls and local regularisation against other methods

Protocol fixed before any run of this experiment and pushed on branch `records/refine-controls-2026-12`
(the commit that adds this file is the registration; its hash and time are in the branch history). Nothing below is
changed after a result is seen. A change made later is an amendment: numbered in order, stating whether any result had
been seen and what it changes. A run that cannot be done stays listed with its reason.

Why: the referee reports on the preprint (long version, section 2.9 and change 10; short version, M4 - M6)
ask for (A) noise-substitution and pure-noise controls of the Refine3D defaults that shipped after the held-out tests
(local regularisation, the soft final insertion, the late rescues) and of `ref_denmod`, which has no null control yet;
and (B) a comparison of local regularisation with non-uniform refinement, Blush and SIDESPLITTER on the five sets of
its held-out test (records/benchmarks/localreg-heldout.md, "C6").

## Code

- Celeris: the `celeris` package at origin/main 52fe4d45 (the parent of this file's commit; this branch adds only
  records and scripts), cloned once on each compute host and used unchanged for every Celeris run. No setting or default
  is changed after a result is seen; nothing is tuned.
- Harness: `scripts/refine_controls.py` (stacks, project copies, runs of every program, measurements, scores, record).
  It is committed on this branch before the first run; its commit hash and SHA-256 go into the run notes. A bug in the
  harness may be fixed during the experiment; the fix, the file's new SHA-256 and the runs it affected (run again) go
  into the run notes. A problem in the package is a recorded failure, not a fix.
- Scorer: `scripts/soft_insert_eval.py score` (the scorer of the C6 test and of `scripts/regression_guard.py`) for Celeris
  jobs, and the same function body (`modelval.validate` on the half-map average, model mask, band mean) on half-map
  files for maps of other programs.
- Other programs: cryoSPARC v5.0.6 (the workstation instance), RELION 5.0.1 (the cluster's build, `relion-5.0.sh`),
  SIDESPLITTER 1.3 (github.com/StructuralBiology-ICLMedicine/SIDESPLITTER, commit 4978ea3, built with its `compile.sh`
  against the cluster's FFTW 3.3; its `sidesplitter_wrapper.sh` 1.3 unchanged). Exact version strings go into the record.

## Sets

| Case | Data set | Specimen | Particles | Sym | Box, Å/px | d (Å) | Band 1 (Å) | Cutoff c (Å) | Start |
|---|---|---|--:|---|---|--:|---|--:|---|
| H1 | EMPIAR-10059 | TRPV1 + DkTx, nanodisc | 311,298 | C4 | 288, 1.2156 | 3.10 | 3.6 - 2.8 | 3.9 | ab initio map + poses |
| H2 | EMPIAR-10673, 300 movies | GLP-1R-Gs, micelle | 29,619 | C1 | 320, 0.996 | 3.98 | 4.6 - 3.6 | 5.0 | ab initio map + poses |
| H3 | EMPIAR-10073 | U4/U6.U5 tri-snRNP | 138,899 | C1 | 380, 1.40 | 3.97 | 4.6 - 3.6 | 5.0 | ab initio map + poses |
| H4 | EMPIAR-10028 | Pf80S ribosome | 105,246 | C1 | 360, 1.34 | 3.17 | 3.6 - 2.9 | 4.0 | ab initio map + poses |
| H5 | EMPIAR-10146, 20 movies | apoferritin | 2,384 | O | 240, 1.50 | 3.19 | 3.7 - 3.2 | 4.0 | ab initio map + poses |
| E1-sir | EMPIAR-12180 | sulfite reductase dimer, 124 kDa | 99,886 | C1 | 320, 0.765 | 2.78 | - | 3.5 | deposited map at 30 Å |
| E1-cnga1 | EMPIAR-10722 | CNGA1 channel | 99,937 | C4 | 288, 0.844 | 2.60 | - | 3.3 | deposited map at 30 Å |

- H1 - H5: the five sets of the C6 test, with its inputs (the tutorial benchmark's Extract and InitialModel jobs), its
  bands, its common masks and its placed models (fixed once per set for C6, mirrored hand for H1 - H4). These sets
  are not held out from Celeris's development in general (the short-version referee, M4): they were not used to choose
  the `local_reg` settings, they had been processed in the tutorial benchmark, and four of them measured the soft
  insertion. Their starts are Celeris's own ab initio maps and poses.
- E1-sir, E1-cnga1: two sets of the E1 held-out comparison (records/benchmarks/heldout-refine-2026-11.md), with E1's
  prepared inputs (deposited particles, 100,000-row subset, E1's degenerate-row rule, the deposited EMDB map resampled
  and low-passed to 30 Å). Chosen because Refine3D started from a map alone runs the late rescues (`late_rescue_auto`),
  which a start from poses never does, and because Celeris gave right maps on both in E1 (a small soluble C1 particle;
  a C4 membrane channel). Used in part A only.
- Cutoff c = 1.25 d rounded to 0.1 Å (d: the C6 reference resolution, or the EMDB resolution of E1): coarse enough
  that the unrandomised FSC is high there, fine enough that every refinement passes 6 Å (the `membrane` switch and
  `ref_denmod_from_a`) before the cutoff stops it.

## Part A: FSC-inflation controls

### Arms (Celeris Refine3D, one run each per set and condition)

- `on`: the defaults (`local_reg` on, `membrane` auto, `insertion` final, `late_rescue_auto` on).
- `off`: `local_reg` false, `membrane` off; everything else default (the C6 `off` arm with the current defaults).
- `rd`: the defaults plus `ref_denmod` true (`ref_denmod_from_a` 6 Å, default). In the pure-noise condition only,
  `ref_denmod_from_a` is 30 Å so that the modification runs from the first iteration (at 6 Å it would never engage on
  noise and the control would not test it).
- H1 - H5: inputs as in C6 (`particles` = the Extract job, `poses` and `reference` = the InitialModel job, the set's
  symmetry), start jitter seed 0 of C6 (1 deg / 0.5 Å). The half split is the poses' own (fixed). E1 sets: ImportParticles
  of E1's star and ImportMap of E1's start map, `split_seed` 1, as E1's Celeris arm.
- Conditional (decided now): if `on` fails a criterion below on a set, the defaults with `insertion` "best" and, on an
  E1 set, with `late_rescue_auto` off, are run on that set's failing condition to locate the cause (descriptive).

### Conditions

1. **Unrandomised**: the original particle images. For H1 - H5 the `on` and `off` runs are seed 0 of part B's
   start-from-poses arms (labels `rc_on_s0`, `rc_off_s0`).
2. **Phase-randomised** (Chen et al. 2013, noise substitution): every particle image's Fourier phases beyond c replaced
   by those of white noise (Hermitian-consistent), amplitudes kept, in a copy of the stacks with the same dtype, names
   and order (`refine_controls.py stacks --mode phase`, numpy seed fixed per set). The images keep their CTF
   parameters, uids, half assignment and start.
3. **Pure noise**: every image replaced by white noise scaled to that image's own radially averaged power spectrum
   (the CTF's rings included), all frequencies (`--mode noise`); CTF parameters, uids, halves and the start (the
   structured map, and for H1 - H5 the ab initio poses) kept.

Copies: H1 - H5 run in project copies (the catalog and the jobs the run reads copied, every other job folder and data
folder linked read-only, the Extract job's stacks or its `stacks.json` pointing to the replaced stacks); E1 sets in new
projects as E1 made them. The original projects get only the new unrandomised jobs (H1 - H5, labels `rc_*`); no
existing job is changed.

### Measurements (per run)

- The job's own corrected masked FSC (its mask, its resolution rule) and the reported resolution.
- In one fixed mask per set (H1 - H5: the C6 common mask; E1 sets: the mask of the unrandomised `on` run): the
  corrected masked FSC (`abinitio.corrected_masked_fscs`, the leakage correction in force), the plain masked FSC, the
  unmasked FSC, and the null curve the same function returns (FSC of the masked half-map difference against the masked
  sum, which carries the symmetry and the mask). Null spread sigma_k = RMS of the null curve over shells k - 5 .. k + 5.
- relion_postprocess (RELION 5.0.1, `--auto_bfac --autob_lowres 10`, randomisation from FSC 0.8 as default) of the
  same half maps in the same mask: rlnFinalResolution and the shell where it randomised; beside it Celeris's corrected
  masked FSC 0.143 in that mask and its randomisation shells (k_r, and the leakage shell). This is the cross-check of
  the corrected masked FSC that the long-version referee asks for (2.9, item 3).
- Noise substitution (condition 2): FSC_true(k) = (FSC_t(k) - FSC_n(k)) / (1 - FSC_n(k)) for shells k > k_c, with FSC_t
  and FSC_n the plain masked FSCs in the fixed mask of the unrandomised and the phase-randomised run of the same arm
  (FSC_t below k_c); its 0.143 crossing d_true against the unrandomised run's reported resolution d_t.
- Pure noise (condition 3): the FSC between the half-map average and the start map (the map the run was given,
  resampled to the box; for H1 - H5 the InitialModel map) in the fixed mask; the start's low-pass res_start (the job's
  `res_start_a`) and the half-set record of the job (status, declared shared band).

### Criteria (fixed now; each run reads pass or fail on each)

Shells are integer FSC shells of the set's box; k_c = the shell of c, k_s = the shell of res_start.

- A1 (phase-randomised, "signal beyond the cutoff vanishes"): (a) the job's reported resolution is not finer than
  shell k_c + 2; (b) the corrected masked FSC in the fixed mask, over the ten shells k_c + 3 .. k_c + 12, has mean
  <= 0.05 and no shell >= 0.143; (c) over all shells from k_c + 3 to 0.95 Nyquist, at most 2 % of shells are above
  3 sigma_k. The two shells after k_c are excluded: interpolation, shell binning and the mask's spread put part of the
  edge shell's content there (the helical controls, records/benchmarks/helical-null.md).
- A2 (pure noise, "resolution stays at noise; the start is not reproduced past its low-pass"): (a) the job's reported
  resolution is not finer than shell k_s + 2; (b) the FSC of the half-map average with the start map in the fixed mask,
  over k_s + 3 .. k_s + 12, has mean <= 0.05 and no shell >= 0.143; (c) from k_s + 3 to 0.95 Nyquist at most 2 % of
  shells above 3 sigma_k (sigma_k of that run's own null curve).
- A3 (the corrected masked FSC itself): Celeris's and relion_postprocess's 0.143 crossings in the same mask on the same
  half maps differ by at most one shell. A larger difference is reported with both randomisation shells; it is a
  property of the measurement, not of the refinement.
- Inflation reported for every arm and set with unrandomised and randomised runs: d_true - d_t (Å) and in shells.
- Reading: a workflow (arm) **passes the null controls** if every set passes A1 and A2. Any failure is reported with
  its numbers in the main table; nothing is dropped.

## Part B: local regularisation against non-uniform refinement, Blush and SIDESPLITTER (H1 - H5)

### Arms (three seeds each)

| Arm | Program | Start | Seeds |
|---|---|---|---|
| `rc_on_s*` | Celeris Refine3D, defaults | C6: ab initio poses + map, start jitter | 0, 1, 2 |
| `rc_off_s*` | Celeris Refine3D, `local_reg` off, `membrane` off | as above | 0, 1, 2 |
| `rc_onmap_s*` | Celeris Refine3D, defaults | the start map alone (below) | `split_seed` 1, 2, 3 |
| `rc_offmap_s*` | Celeris Refine3D, `local_reg` off, `membrane` off | the start map alone | `split_seed` 1, 2, 3 |
| NU | cryoSPARC v5.0.6 Non-Uniform Refinement (new), defaults, the set's symmetry, `random_seed` | the start map | 1, 2, 3 |
| Blush | RELION 5.0.1 auto-refine with `--blush`, solvent mask, `--solvent_correct_fsc` | the start map | `--random_seed` 1, 2, 3 |
| SIDESPLITTER | RELION 5.0.1 auto-refine with `--external_reconstruct` through `sidesplitter_wrapper.sh`, solvent mask, `--solvent_correct_fsc` | the start map | `--random_seed` 1, 2, 3 |

- The start map for every arm that starts from a map: the InitialModel job's map of the set (the reference Celeris's
  C6 arms start from), resampled once to the particles' box and pixel size (`voltools.resample`, exact Fourier padding),
  as one file. Each program applies its own initial low-pass: Celeris 30 Å for an imported map, RELION `--ini_high 30
  --firstiter_cc`, cryoSPARC its default 30 Å. The `*map` Celeris arms give Celeris the same start as the other programs;
  the `rc_on` / `rc_off` arms continue the C6 series (its start).
- Particles for the other programs: the rows of the set's `rc_on_s0` refinement (Celeris's duplicate rule applied
  before its split), exported by Celeris's ExportParticles code to a RELION .star (optics and CTF kept, poses, classes
  and half assignment removed) with the stacks as stored (float16 MRC for H1, H2, H5, the deposited float32 stacks for
  H3, H4). A program that cannot read float16 gets float32 copies (same values; recorded). Copies for cryoSPARC are
  made on the workstation from these files.
- RELION, both arms: the settings of E1's RELION arm (`--pool 30 --pad 2 --ctf --flatten_solvent --zero_mask
  --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2
  --low_resol_join_halves 40 --norm --scale`, 3 MPI ranks, 4 threads, `--dont_combine_weights_via_disc`, one GPU per
  follower) plus `--solvent_mask` = the set's C6 common mask (made from the set's reference refinement before C6) and
  `--solvent_correct_fsc`; `--particle_diameter` = the Extract job's particle diameter (H1 182, H2 143, H3 330, H4 330,
  H5 156 Å). Blush runs on a third GPU of the node (the cluster's GPUs are exclusive-process). `--preread_images` for
  stacks of at most 16 GB as float32 (H2, H5), else `--scratch_dir` on the node's local disk (E1, amendment 1).
  SIDESPLITTER: the wrapper reads the mask from a job.star written beside the run (`fn_mask` = the same mask,
  `nr_threads` 4).
- cryoSPARC: Import Particles (the .star and the stacks' folder) and Import Volume (the start map) once per set, then
  NU refinement at defaults with the symmetry and `random_seed`. At most two cryoSPARC jobs run or wait on the
  workstation instance at any time, counted over every project and user; a job is queued only when fewer than two are
  running or queued. GPUs of the workstation are held through its GPU ledger.

### Scoring

- The C6 scorer and placement: each set's deposited model as placed once for C6 (`fit.cif`, the C6 hand flag),
  mean map-model FSC of the half-map average in the model's mask over band 1 (primary), also band 2 (6 Å to 1.15 d),
  map-model FSC 0.5, and the half-map corrected masked FSC 0.143 in the set's common mask (Celeris's rule) with
  relion_postprocess in the same mask.
- Every map in the reference frame: maps of other programs are aligned to the set's `rc_on_s0` map by a rigid search
  (global when the local alignment's normalised correlation is below 0.6, as E1's amendment 9b); a rotation over 2 deg or
  a shift over 1 Å is recorded and applied before scoring (rotation by `voltools`, a whole-voxel shift exactly).
  Celeris maps are scored as they are, as in C6.
- Secondary: each map's own placement (the fixed placement refined as one rigid body against that map), scored the
  same way (E1 amendment 11's concern: a map a fraction of a degree from the fixed placement scores lower for that
  reason alone).

### Reading (fixed now)

- Per set and pair of arms X, Y: D = median(X) - median(Y) of the band-1 score over the three seeds; spread = max - min
  over the seeds of each arm; floor F = max(2 x the larger of the two spreads, 0.004). X is **ahead** if D > F,
  **behind** if D < -F, otherwise **within the floor**. E1's rule (worst seed above the other's best seed) is reported
  beside it.
- Pairs read: `rc_onmap` against NU, Blush, SIDESPLITTER and `rc_offmap` (same start: the primary comparison of local
  regularisation with the alternatives); `rc_on` against `rc_off` (the C6 question at the current code); `rc_on`
  against `rc_onmap` (descriptive: what the ab initio poses add). Counts over the five sets are given; with five sets
  no significance test is made.
- Every earlier run of these sets is tabled beside the new ones: C6 (407d253e, `lrh_*`), the post-fix
  rerun (bf535b1b, `lrr_*`), and the benchmark-tag run (348ada74, `lrb_*`), with their own readings.
- Also recorded per run: seconds, the card, the half-set record (Celeris), the program's own reported resolution.

## Limits fixed now

- Compute: the cluster (LSF, one GPU per Celeris run, `bsub -M` memory limits, no `rusage[mem]`) and the
  workstation (cryoSPARC; Celeris only through its GPU ledger and under 15 GB of host memory per job). No project outside
  this study is read or written.
- A run that fails is run again once (same seed); a second failure is reported as failed. A run that has not finished
  by a deadline fixed here in advance is reported as not finished, with its state. The record is written whatever the
  results show.

## Amendments

1. (One pure-noise measurement seen: H5 `on`, in a test of the `measure` step) The start maps as
   given hold no power past their own band: the H cases' ab initio maps end at their Nyquist (box 64 or 166 - 182 px,
   8.4 - 9.1 Å for H1, H2, H5; 5.8 Å for H3, H4) and E1's prepared start maps are low-passed to 30 Å with a one-shell
   edge. The FSC of a noise map with them is 0 / 0 past there, so criteria A2 (b) and (c) as written cannot be
   measured on those shells. Change: shells where the start map's power is below 1e-8 of its maximum are not counted
   (recorded as empty), and A2 (b) and (c) are evaluated in the same form also on the FSC with the high-resolution
   structure the start stands for: for H1 - H5 the half-map average of the C6 reference refinement (the set's mask
   job), for the E1 sets the deposited EMDB map (EMD-45359, EMD-23306) resampled to the box. A run passes A2 only if
   it passes on both curves. This is stricter than the protocol (one more curve must vanish), not looser. The
   1e-8 threshold was set after the H5 measurement was seen: with it, H5 `on` keeps 18 measurable shells of the
   start curve past k_s + 3 (the start's faint content past the ab initio map's Nyquist, relative power 1e-7 to
   1e-6, from resampling it into the larger box), and on them reads mean 0.16, max 0.44 over k_s + 3 .. k_s + 12:
   a fail of A2 (b) on the start curve, reported as such.
2. (Made together with amendment 1, same measurement) The null spread sigma_k (RMS of the FSC of the masked half-map difference
   against the masked sum) assumes halves of equal noise power. The H5 pure-noise halves do not have it (that curve
   reads -0.1 to -0.36 at 85 - 100 shells), which widens sigma_k and makes criterion (c) more lenient there. The
   criterion stays as registered; beside it every run gets the same count with sigma_k taken as the RMS of that curve
   about its own running mean (its scatter only), descriptive.

3. (Seen: every cryoSPARC NU run of H3 and H4 failed, twice each) NU refinement stopped in its
   first iteration on both sets: "Detected NaN values in newengine.compute_error ... 1 particles with NaNs". The
   deposited stacks of H3 (EMPIAR-10073) and H4 (EMPIAR-10028) hold degenerate images: 16 of 138,899 and 15 of
   105,246 referenced images have values beyond 1e4 x the median image sd (E1's amendment-5 rule, the same test;
   none non-finite, none without variance). Change: for cryoSPARC and both RELION arms of H3 / H4 those rows are left
   out (138,883 and 105,231 particles; lists in each set's `degenerate.json`); RELION had not started on either set.
   The Celeris runs of these sets were made with all rows (its image normalisation took them; they were done before
   this was found) and are not run again: a difference of 0.012 % / 0.014 % of the particles between programs,
   reported with the results. The failed NU jobs are reported; the reruns use new imports of the reduced star.

4. (Seen: the pure-noise measurements of H2, H5 and both E1 sets) A2 (b) / (c) compare the noise
   map with the structure through one tight mask. Two maps multiplied by the same tight mask correlate at the mask's
   own frequencies whatever they hold (the reason for the corrected masked FSC), so part of what A2 (b) reads on the
   E1 sets may be the mask rather than reproduced structure. A2 stays as registered and is the reading. Beside it,
   descriptive: the same FSC with the phases of both maps randomised from the start's shell k_s (Chen et al. 2013,
   `corrected_masked_fsc` with k_r = k_s), evaluated by the same (b) / (c) numbers. Nothing is re-graded by it.
   Also (not an amendment, the protocol's own rule): `on` failed A2 on E1-sir, E1-cnga1 and H5, so the conditional
   arms run on their pure-noise particles: insertion "best" (all three) and late_rescue_auto off (E1 sets).

5. (A question raised after the A2 results of the E1 sets were seen) Descriptive comparison arms for A2 -
   does another program report resolution from the same pure noise? On the E1-sir and E1-cnga1 pure-noise stacks
   (the same images, rows and 30 Å start map as the Celeris A2 runs; seed 1 first, seeds 2 - 3 if time allows):
   (a) RELION 5.0.1 Refine3D with E1's RELION command (no mask, no Blush; 3 MPI ranks, one GPU per follower);
   (b) (a) with the set's fixed mask as `--solvent_mask` and `--solvent_correct_fsc`; (c) (b) with `--blush` (Blush
   on a third GPU); (d) cryoSPARC v5.0.6 NU refinement at defaults with the set's symmetry; (e) cryoSPARC homogeneous
   refinement at defaults. Measured as the Celeris runs: the program's own reported resolution, Celeris's corrected
   masked FSC and relion_postprocess on its half maps in the fixed mask, the FSC with the start map and with the
   EMDB map past the start's shell (criteria A2 (a) - (c) computed the same way, with res_start = 30 Å), and the
   program's own validity flag if it has one (RELION and cryoSPARC have none like the half-set record). These arms
   change no reading of the Celeris arms. RELION runs on the cluster, or on the workstation once a RELION 5 build is
   there (recorded per run); cryoSPARC on the workstation under the same two-job limit.

6. (Seen: every A2 result above, the diagnosis, the comparison arms of amendment 5) A2 again on
   fixed code, a new arm: Celeris Refine3D on the E1-sir and E1-cnga1 pure-noise stacks (the same images, start map,
   fixed mask and `split_seed` 1 as the A2 runs), arms `on`, `off` and `rd` (pure noise: `ref_denmod_from_a` 30), seed 1
   first, at origin/main e22e9ab0 (contains b757193b, the pad-1 cap of the half-set record's shared band; 573309f8,
   the early alignment band's shared check; d0d072f3, pad 2 fitting 11 GB cards). Run on the workstation through its
   ledger (or on 24 GB cluster cards), each run's code commit, GPU and pad recorded from its log. Reading: the
   protocol's A2 rule, unchanged, as for the first runs; the first runs and their reading stay as they are. Labels
   rc_<arm>_noise_main_s1. Further seeds only if this one is read.

7. (Before any run under it; seen: every result above, the interim tables, the RELION and cryoSPARC
   maps listed in the run notes, none of them scored at the code below) It was decided that both
   parts are run to completion. This full record is kept apart from its shorter summary,
   records/benchmarks/refine-noise-controls.md. Changes:
   (a) Frozen code. The package changed after 52fe4d45 in ways that change the pure-noise results (amendment 6: E1-sir
       10.64 -> 22.25 Å at e22e9ab0), so every Celeris run of parts A and B is made again with one version: origin/main
       c354d7f178dfa116ed2d290d1662157192f721f3 (frozen before any run of this amendment), archived to the cluster once and used
       unchanged for every run, measurement and score below. Same arms, settings, seeds, starts, conditions, replaced
       stacks, project copies and fixed masks as the first runs; labels `rf_*` (prefix rf; result files `*_rf.jsonl`
       beside the first runs' files). The scorer and the measurements are package functions, so every map - the new
       Celeris runs, cryoSPARC's and RELION's maps of part B and of amendment 5, and the earlier Celeris runs lrh / lrr
       / lrb (score only) - is measured and scored again with this code; the first runs' numbers stay in this record
       as they were. The protocol's reading is made on the `rf_*` runs. The conditional arms follow the protocol's rule
       on the `rf_*` results.
   (b) Other programs on the pure-noise stacks of H1 - H5 (amendment 5 extended to the five sets; descriptive, changes
       no reading of the Celeris arms): RELION 5.0.1 (a) without a mask, (b) with the set's fixed mask (the C6 common
       mask) as `--solvent_mask` and `--solvent_correct_fsc`, (c) (b) with `--blush`; seed 1; part B's star (H3 / H4:
       amendment 3's rows) with every image on its pure-noise copy (`refine_controls.py noisestar`), part B's start map
       and command (`--ini_high 30 --firstiter_cc`). cryoSPARC v5.0.6 NU and homogeneous refinement at defaults, seed 1,
       only if workstation GPUs are made available for them (its instance is the workstation's); otherwise listed as
       not run. Beside them a Celeris arm with the same start: `onmap` = Refine3D defaults from the start map alone
       (ImportMap of the same file into the noise copy, Celeris's 30 Å low-pass of an imported map, `split_seed` 1),
       label rf_onmap_noise_s1. A2 is computed for all of them as for amendment 5, with res_start = 30 Å (the start's
       own low-pass; Celeris's job reports it as `res_start_a`). For the measurements the fixed mask and the C6
       reference map (the structure curve) are read from files written once from the mask job (identical to it:
       maximum difference 0), so no project is opened while other jobs write to it.
   (c) Missing part B runs: RELION Blush seeds 1 and 2 of H2, H3 and H4 (cancelled before they started when RELION
       moved to the workstation (run notes) and never run). The E1-cnga1 (c) Blush pure-noise run finished on the
       workstation before this amendment (50,607 s, 40 GB cap) and is measured as amendment 5 says.
   (d) Hosts: everything on the cluster (LSF queue `cryosparc`), nodes with 24 GB or larger cards only, one GPU per
       Celeris run, RELION's protocol setup (one GPU per follower, Blush on a third). Memory: an LSF reservation
       `rusage[mem]` per job in GB (the cluster's unit; per job, not per slot) - RELION 100 GB for H1, H3, H4, 96 GB for H2 (images read into memory), 40 GB for H5 (largest use seen in the RELION runs here: 73 GB, H2 with
       `--preread_images`), and `-M` twice that; Celeris 40 GB per stream. Nothing runs on the workstation (its GPUs are
       reserved for other work).
   (e) The deadline of "Limits fixed now" is replaced for these runs by a later one, fixed in this amendment
       (about two and a half days after the code was frozen); a run not finished then is reported as not finished,
       with its state. A failed run is run again once (same seed), as before.
8. (Before any of these runs, after workstation GPUs were made available for them.)
   cryoSPARC on the H1 - H5 pure-noise stacks (the conditional part of amendment 7 (b)). Descriptive; changes no
   reading of the Celeris arms.
   (a) Runs: cryoSPARC v5.0.6 non-uniform refinement (`nonuniform_refine_new`) and homogeneous refinement
       (`homo_refine_new`) at defaults, `random_seed` 1, symmetry the set's (H1 C4, H5 O, else C1), one run each per set
       (10 runs), on the same instance and project as part B and amendment 5 (cryosparc-tools, `refine_controls.py cs`).
   (b) Inputs: amendment 7's pure-noise star of each set (`noisestar`; H3 / H4 amendment 3's rows) with every image
       path in the flat blob-folder form of part B's cryoSPARC stars (a stack in a subfolder, H4, as `<folder>__<file>`),
       the pure-noise stacks copied byte for byte from the cluster (rsync, then a second pass comparing checksums of
       every file), and the start map of amendment 7 (part B's start map; same SHA-256 as part B's cryoSPARC copy).
   (c) Hosts: the workstation only for these 10 jobs and nothing else there: its three RTX PRO 4000 Blackwell cards
       (cryoSPARC GPU slots 1 - 3, each held in the machine's GPU ledger while its job runs), not the RTX PRO 6000; at most
       two cryoSPARC jobs active on the instance at a time, started only while the host has 40 GB of memory available.
       One set at a time, its two jobs side by side, in the order H5, H2, H4, H3, H1.
   (d) A failed job is run again once (the harness's second attempt). A failure while caching or copying the particles
       to the instance's SSD cache is noted as such in the run notes and run again once the same way.
   (e) Measurements: the last iteration's half maps, copied to the cluster, measured with `measureext` exactly as
       amendment 5 / 7 (b) (labels `cs_nu_noise_s1`, `cs_homo_noise_s1`; the job's own reported resolution; A2 with
       res_start 30 Å).
   (f) Schedule: copies about 180 GB first (several hours at the measured rate; each set starts when its copy is
       checked); each job well under an hour (the E1 pure-noise jobs took 2.7 - 4.3 min); expected done about nine
       hours after the copies start. Amendment 7's deadline holds.

## Schedule (amendment 7, fixed before the runs)

One LSF job per item; a job with several streams runs them side by side on one node, one GPU each (streams of one job
share a project catalog on one host only). A local queue (`rf/rf_throttle.sh` on the cluster's login node) submits the
items in this order while this study holds at most 24 of the cluster's 28 large-card GPUs (four and the 11 GB node left
for other users); an item whose inputs are not finished waits and later items that fit pass it. Times are estimated
from the first runs' logs (same sets, same kinds of cards); the RELION pure-noise times from part B's RELION runs of
the same set (no earlier RELION run of these stacks exists), uncertain by a factor of two.

| # | Item | GPUs | Runs (streams separated by `;`) | Estimate |
|--:|---|--:|---|---|
| 1 | cN_H1 | 2 | rf_on / off / rd_noise_s0 ; rf_onmap_noise_s1 | 1.0 h |
| 2 | cN_H3 | 2 | the same for H3 | 2.0 h |
| 3 | cN_H4 | 2 | the same for H4 | 1.3 h |
| 4 | cN_small | 2 | H2 and H5 as items 1 - 3 ; E1-sir and E1-cnga1 rf_on / off / rd_noise_s1 | 1.0 h |
| 5 - 13 | RELION pure noise H1, H3, H4 | 3 / 2 / 2 | (c) Blush, then (b) mask, then (a) plain, each set | H1 6 / 5 / 5 h, H3 8 / 6 / 6 h, H4 9 / 7 / 7 h |
| 14 - 19 | RELION pure noise H2, H5 | 3 / 2 / 2 | (c), (b), (a) | H2 2.2 / 1.7 / 1.7 h, H5 1.1 / 0.8 / 0.8 h |
| 20 | cA_E1 | 2 | E1-sir orig + phase, arms on / off / rd, seed 1 ; E1-cnga1 the same | 1.2 h |
| 21 | cA_phase | 2 | H1 and H4 phase, on / off / rd, seed 0 ; H3 the same | 2.3 h |
| 22 | cA_small | 2 | H2 orig (13 runs of part A / B) ; H2 phase, H5 orig (13) and phase | 1.2 h |
| 23 - 25 | cO_H1, cO_H3, cO_H4 | 3 each | on / off / rd s0, on / off s1, s2 ; onmap s1 - s3 ; offmap s1 - s3 | 3.9 h each |
| 26 - 31 | RELION part B Blush | 3 each | H4 s1, s2; H3 s1, s2; H2 s1, s2 | H4 7.1 h, H3 6.2 h, H2 1.6 h each |
| 32 - 45 | measurements and scores | 1 each | pN (pure noise: Celeris and the other programs), pA (E1 orig / phase), pB (H orig / phase measured, part B scored and refitted, NU / Blush / SIDESPLITTER scored) | 0.1 - 1 h each |

About 300 GPU hours in all (RELION about 250). Expected: the pure-noise runs of every program done about 15 hours after
the queue starts, every run after about 22 hours, the measurements and scores after about 25 hours; the deadline in
(e) leaves a day and a half for overruns. If the cluster is too slow (items waiting for GPUs for hours while the rest is
idle elsewhere), the RELION part B runs move to a second cluster with the same build and command (recorded per run).

## Run notes

Times in this record are hours after the protocol's registration (commit 05f85843, t = 0 h); the local queue of
amendment 7 started at t = 150.6 h, amendment 8 was committed at t = 157.7 h. "Ended" columns use this clock.

- Protocol registered in commit 05f85843. Harness committed after it (24c255f6, `refine_controls.py` SHA-256
  ea0fa21f8d47...); package archived from 24c255f6 (= 52fe4d45 for `celeris/`) to both hosts before any run. Harness
  edits before / during the first runs, none touching `stacks`, `copy`, `refine` or `measure`: befdd6a2 (export writes
  absolute image paths, so RELION runs outside the project; before any export was used), d1f75ffb (cryoSPARC
  dispatcher: imports first, two workers under the instance-wide cap; before any NU job).
- H5's phase-randomised stacks were written on the cluster's login node on the CPU (a check of the `stacks` step:
  per-image FRC with the original 1.000 below the cutoff, -0.01 to +0.01 past it, shell power unchanged); every other
  set's replaced stacks in its GPU job. The random draws differ between devices; the seed rule is the same.
- Particles for RELION / cryoSPARC were exported from the C6 rerun's `lrr_on_s0` job of each set, not
  from `rc_on_s0`, so that the other programs could start at once; both jobs keep every particle of the Extract job
  (the duplicate rule removed none: H1 311,298, H2 29,619, H3 138,899, H4 105,246, H5 2,384 rows). The uid sets of
  `lrr_on_s0` and `rc_on_s0` are compared once `rc_on_s0` exists (export `--check`).
- Harness bugs found in the first chains and fixed in 7bc01706: (1) `stacks` took the pixel size from
  the MRC header, which is 0 in the deposited stacks of H3 and H4 (EMPIAR-10073, 10028): their phase / noise stacks
  were wrong (H4's and H3's noise steps stopped with an error; their phase steps were stopped before any refinement
  read them). Every replaced stack is now made at the case's pixel size (the protocol table's). The H3 / H4 replaced
  stacks were moved aside and made again; no refinement had used them. H1, H2, H5 and the E1 stacks have the right
  header pixel size, so their replaced stacks stand. (2) The E1 pure-noise ImportParticles stopped: its automatic
  contrast check cannot decide on noise. Replaced E1 stacks now import with the contrast the original import decided
  (not inverted, both sets; the phase-randomised imports had decided the same by themselves). The failed E1 noise
  projects were moved aside and made again.
- SIDESPLITTER seed 1 of H5 and H2 stopped at their first external reconstruction: the wrapper script had
  lost its execute permission in the clone ("Permission denied"). Infrastructure, not the program: permission set,
  both run again from the start (first runs moved aside, not counted as the protocol's one repeat).
- Cluster share: this study holds at most 10 LSF jobs (running + waiting) of the shared queue;
  the rest wait in a local queue submitted in order (measurements as their chains end, control chains, then RELION
  seeds 1, 2, 3). Waiting jobs were taken out of LSF and requeued that way; none had started.
- Conditional arms: the E1 sets' two conditional pure-noise arms run on the workstation (one
  RTX PRO 4000 Blackwell, ledger slot held, host memory capped at 15 GB) instead of the cluster, where they had waited
  for nearly six hours; their inputs (E1's star and start map, the pure-noise stacks, the fixed mask as a file, the EMDB maps)
  were copied there; same package and harness. Host and card per run are in its row; time is not a protocol measure
  for these. H5's conditional arm stays on the cluster. RELION is not installed on the workstation, so every RELION
  run stays on the cluster.
- RELION moved to the workstation (later the same day; deviation in host and GPU count, not in the command): every
  RELION run not yet started on the cluster - the six amendment-5 pure-noise arms and 28 Blush / SIDESPLITTER runs -
  runs on the workstation with the same RELION 5.0.1-commit-f6d3ad build (same CUDA 12.8 libraries, Blush env and
  weights; built for sm_120), one RTX PRO 4000 / 6000 Blackwell per run held in the ledger, host memory capped at
  15 GB, at most two of these runs at a time. The command is the protocol's except `--gpu "0"`: the two followers and
  Blush share that one GPU (on the cluster: one GPU per follower and Blush on a third, exclusive-process).
  `--preread_images` only for H5 (fits the cap), else `--scratch_dir` on the workstation's NVMe. Stars point at the
  workstation copies of the same stacks (H3 / H4: amendment 3's reduced rows). SIDESPLITTER 4978ea3 built there with
  gcc 13 and FFTW 3.3.10. Each run's folder records host, GPU, build and seconds; its maps are copied to the cluster
  for scoring. The cluster's pending jobs for these runs were cancelled first (none had started). H5 SIDESPLITTER
  seed 1 finished on the cluster (6,174 s) and H5 Blush seed 1 runs there; both stay.
- RELION back to the cluster (the following day; deviation from the previous note): the workstation's 15 GB
  cap per job (a limit set for that machine) is too small for RELION at boxes 288 - 380 (every run there that ended was killed by the
  cgroup OOM killer). Every RELION run not finished goes back to the cluster's protocol setup (one GPU per follower,
  Blush on a third; `-M 120000`; 24 GB cards only: the 11 GB RTX 2080 Ti node left out). The workstation runs that are
  still going are left to finish or die and are not counted.
- One RELION lane on the workstation (decided the same day; deviation in host, GPU count and cap): one run at a time,
  one ledger GPU, host memory capped at 40 GB, started only while the host has at least 70 GB available; same build
  and command as the note on RELION's move to the workstation (`--gpu "0"`: followers and Blush share the GPU). Order: the amendment-5 arms (b) mask,
  (c) Blush, (a) plain on E1-sir and E1-cnga1, then the Blush / SIDESPLITTER seeds. Before each start the cluster's copy
  of that run is cancelled (if waiting) or left there (if already running there). Every other RELION run is on the
  cluster with `-M 120000` on 24 GB cards. Each run's folder records host, GPU, cap and build. The runs killed at the
  15 GB cap are kept aside, not counted.
- Amendment 6 and the E1 conditional arms run on the cluster's 24 GB cards (`-M 120000`): on the workstation the E1
  conditional arms were killed by the 15 GB cap while importing, and the amendment-6 runs did not
  start there.
- Hosts: the cluster (LSF queue `cryosparc`, one GPU per Celeris job, RTX 4500 Ada / RTX PRO 4500 Blackwell / RTX
  A5000 / GeForce nodes as LSF assigns; RELION three or two GPUs of one node); the workstation (cryoSPARC v5.0.6,
  project of its own, GPUs through its ledger, at most two active cryoSPARC jobs on the instance).

### Run notes, amendment 7

- The local queue starts (harness SHA-256 7bdd3cc490d42a80..., package c354d7f1 archived to the cluster as
  `code_c354d7f` with a COMMIT file; config `cfg_rf.json` = the first config plus prefix rf, the E1 cases' fixed mask
  file and the H cases' fixed mask and C6 reference map as files). `noisestar` wrote the H stars on the pure-noise
  stacks before any run (rows: H1 311,298, H2 29,619, H3 138,883, H4 105,231, H5 2,384).
- Harness bug (in the first minutes of the queue): the RELION job's name now begins `<label>:noise_`, and the harness
  used that name for `--scratch_dir`; RELION reads "a:b" in an image path as a suffix and stopped while copying the
  particles (`Image::openFile cannot open: <scratch folder>/<label>`), 14 - 18 s after the start, before any iteration. Runs
  affected: the (c) Blush pure-noise runs of H1, H3, H4. Fix: the scratch folder takes the name with ":" replaced by
  "_" (harness SHA-256 11b5e9d9baa789a4...); the three folders moved aside (`work/superseded/*_colon_scratch`, not
  counted as the protocol's one repeat) and the runs queued again first; no other run had started RELION.
- The package on main after the frozen commit holds a change to the corrected FSC's shape past the randomisation shells
  (45098ae77, "FSC dip"); by its commit it moves no 0.143 crossing. The frozen code is kept for every run here; the
  Celeris arms are to be run again later with one code version, a separate record (refine-controls-rc).
- Every item of the schedule was submitted (throttle log: cN_H1 first, pB_H4 last) and ended; the last,
  pB_H4 (LSF 88111), ended about 19 hours after the queue started, inside the deadline of amendment 7 (e). No Celeris or
  measurement step failed: no STEP_FAILED or STEP_RETRY line in any stream log, every refine row of `runs_rf.jsonl` has
  `ok` true, and every counted RELION run ended with exit 0 (the last `END` line of its lsf.out; E1-sir (a)'s earlier
  workstation attempt, END 143, is one of the workstation runs not counted: the run note "RELION back to the
  cluster" and the amendment-5 observation). So no run needed the
  protocol's one repeat, and none was repeated. Status of each item: table "Schedule items" in the Results.
- Code per run: every stream log's first line reads `code c354d7f178df`; the four cN items ran with harness SHA-256
  7bdd3cc490d42a80... (before the colon fix above), every later item with 11b5e9d9baa789a4...
  (= scripts/refine_controls.py); the two differ only in `relion`'s scratch-folder name. Host, card,
  pad, seconds and half-set record of each `rf_*` run: table "Celeris runs" in the Results. Every `rf_*` run ran at
  pad 2 (no "pad 1, gridding-corrected" line in any of their job logs): 77 on RTX 4500 Ada (24 GB; 8 of them the
  conditional arms below), 27 on RTX A5000 (24 GB), 22 on RTX PRO 4500 Blackwell (32 GB); no run on the 11 GB node.
- RELION runs of amendment 7 (b) and (c), on the cluster's protocol setup (3 GPUs for Blush, 2 otherwise, one node):
  table "RELION runs" in the Results (host, card named in lsf.out, seconds, last iteration). The part B RELION runs made
  before amendment 7 (Blush seeds 1 - 3 of H1 and H5, seed 3 of H2 - H4, every SIDESPLITTER run) are the same maps as
  before, scored again at the frozen code; H1 Blush s3 and H5 Blush s2 ran on the workstation's RELION lane (one shared
  GPU, 40 GB cap), H5 Blush s1 and SIDESPLITTER s1 on a GeForce RTX 2080 Ti (before the 24 GB
  rule).
- Collected after every item had ended, on the cluster's login node (CPU, JSON only): `refine_controls.py collect cfg_rf.json` ->
  `rec_rf.json`, `tables` -> `tables_rf.md` (both kept on the cluster, not in the repository), from the `*_rf.jsonl` files of every set.
  The Results tables at the frozen code are these, with two columns added from the same record (the other programs'
  start-map curve; part B's secondary numbers) and cryoSPARC's own part B NU resolution read from the jobs' events
  (the last "Using Filter Radius", as amendment 5).
- Conditional arms at the frozen code (made after the first collection). Amendment 7 (a) applies the
  protocol's rule to the `rf_*` results; `rf_on` fails a criterion on H1 (pure noise), H5 (pure noise), E1-sir
  (phase-randomised and pure noise) and E1-cnga1 (pure noise), so the rule calls for `insertion` "best" on those five
  conditions and, on the E1 sets, also `late_rescue_auto` off (three conditions): 8 Celeris runs, descriptive (to
  locate a cause), changing no reading. LSF 88195 (one cluster node, two RTX 4500 Ada 24 GB,
  43 min), streams `rf/streams/cC_s1.txt` / `cC_s2.txt` through `rf_job.sh` (code c354d7f178df, harness
  11b5e9d9baa789a4): `refine @CFG@ <set> --arm on --cond <cond> --seed <0 for H, 1 for E1> --extra
  {"insertion":"best"} --tag best` or `--extra {"late_rescue_auto":false} --tag norescue`, each set's `measure` after
  its runs (relion_postprocess included, as part A). Labels `rf_on_<cond>_best_s<seed>` /
  `rf_on_<cond>_norescue_s<seed>`; every run at pad 2, ok at its first attempt; collected again at its end (`collect` ->
  `rec_rf.json`, `tables` -> `tables_rf.md`: the earlier rows unchanged, these added as arms `on_best` /
  `on_norescue`). Rows: tables A1, A2, A3 and "Celeris runs".
- relion_postprocess of part B's half maps in each set's common mask ("Scoring": the half-map corrected masked FSC
  0.143 "with relion_postprocess in the same mask"; `score` / `scoreext` write the Celeris-rule crossing only). Added
  after the runs by `scripts/refine_controls_pp.py` (SHA-256 4215aaf1d1d9542a...; a copy on the cluster
  ran): the maps `score` / `scoreext` read (Celeris jobs by label; NU / Blush / SIDESPLITTER half
  maps put in the `rf_on_s0` frame by `refine_controls.align_to_reference`, the same records as `scoreext`), the set's
  fixed mask file (= its common mask), `refine_controls.relion_postprocess` (part A's call), and beside it the
  corrected masked FSC 0.143 by part A's shell rule (`crossing`) on the same two maps. LSF 88196
  (one cluster node, two GPUs, 16 min), streams `ppB_s1.txt` (H1, H2, H5) / `ppB_s2.txt` (H3, H4)
  through `rf_job_pp.sh` / `rf_stream_pp.sh` (rf_stream.sh's environment with this script); 110 maps, no RELION error.
  Rows in `work/<set>/pp_partb_rf.jsonl` (not read by `collect`). Checks: the seed-0 `rf_on` / `rf_off` / `rd` values
  equal part A's A3 orig values; a CPU dry run on H5 on the login node (temporary folder, deleted) gave the same
  alignment records as `scores_ext_rf.jsonl`. Table "B half-map crossing ... relion_postprocess".

### Run notes, amendment 8

- Amendment 8 was committed as 7f6da7c1c. Scripts on the workstation, in a folder of their own (`a8_pull.sh`,
  `a8_run.sh`, `a8_push.sh`, logs in its `logs/`). The first copy (H5 stacks) started about a minute before the
  commit; the first cryoSPARC job (H5 import, J48) completed about 40 s after it, and the first refinement was
  queued after that. Copies (rsync, then a checksum pass over every file;
  `logs/a8_pull.log`): H5 262 MB in 31 s, H2 5.7 GB 115 s, H4 51 GB 834 s, H3 75 GB 1,252 s, H1 49 GB 881 s, all
  checked about 51 min after the commit. Start maps:
  SHA-256 of each set's copy equal to part B's cryoSPARC copy (`cs/<set>/start.mrc`). Stars: amendment 7's pure-noise
  stars with flat blob names (H3 / H4 amendment 3's rows).
- cryoSPARC v5.0.6, project P11 (CS-refine-controls-2026-12, the project of part B and amendment 5), workspace W1;
  `refine_controls.py cs` with GPU slots 1 - 3 (the three RTX PRO 4000 Blackwell, ledger-held), at most two active,
  one set at a time. Jobs (import particles / volume, then NU and homogeneous refinement, seed 1, every one completed
  at its first attempt; no caching or copying failure; wall seconds from the instance):

| Set | Sym | Imports | NU job | s | homogeneous job | s | own NU / homo (Å) |
|---|---|---|---|--:|---|--:|---|
| H5 | O | J48, J49 | J50, slot 1 | 136 | J51, slot 2 | 65 | 19.57 / 18.61 |
| H2 | C1 | J52, J53 | J54, slot 1 | 271 | J55, slot 2 | 140 | 20.40 / 19.34 |
| H4 | C1 | J56, J57 | J58, slot 1 | 566 | J59, slot 3 | 276 | 24.31 / 24.15 |
| H3 | C1 | J60, J61 | J62, slot 1 | 732 | J63, slot 3 | 306 | 20.28 / 22.46 |
| H1 | C4 | J64, J65 | J66, slot 1 | 1,298 | J67, slot 3 | 286 | 19.59 / 17.76 |

- Own resolution = the last "Using Filter Radius" of the job's events (as amendment 5). Last-iteration half maps
  (`J*_003_volume_map_half_A|B.mrc`) copied to the cluster's `work/<set>/csnoise/` with `own_res.jsonl`; measured by
  `measureext` in stream pN_cs (LSF 88018, one RTX 4500 Ada of a cluster node, frozen code, 4 min), labels
  `cs_nu_noise_s1`, `cs_homo_noise_s1`, res_start 30 Å. Results: table "Other programs on the pure-noise stacks".
  Done about 75 min after the commit, well inside the expected time of (f).

## Results

### Final results at the frozen code (amendment 7: runs `rf_*`, c354d7f1; the protocol's reading)

Every run and measurement of amendments 7 and 8 finished; the readings below are made on these runs. The sections
after this one ("Observation ...", "Interim ...") are the first runs (`rc_*`, 52fe4d45 and e22e9ab0)
and stay as they were (amendment 7 (a)).

#### Schedule items (amendment 7) and amendment 8

| # | Item | LSF job | State | Ended (h) |
|--:|---|---|---|---|
| 1 | cN_H1 | 87793 | finished, 4 runs ok | 151.4 h |
| 2 | cN_H3 | 87794 | finished, 4 runs ok | 152.2 h |
| 3 | cN_H4 | 87796 | finished, 4 runs ok | 151.7 h |
| 4 | cN_small | 87798 | finished, 14 runs ok | 152.0 h |
| 5 - 13 | RELION pure noise H1, H3, H4 (Blush, mask, plain) | see "RELION runs" | finished, 9 of 9, exit 0 | last 160.3 h |
| 14 - 19 | RELION pure noise H2, H5 | see "RELION runs" | finished, 6 of 6, exit 0 | last 155.8 h |
| 20 | cA_E1 | 87878 | finished, 12 runs ok | 154.8 h |
| 21 | cA_phase | 87879 | finished, 9 runs ok | 154.5 h |
| 22 | cA_small | 87886 | finished, 32 runs ok | 155.0 h |
| 23 - 25 | cO_H1, cO_H3, cO_H4 | 87901, 87904, 87905 | finished, 13 runs ok each | 156.8 h, 160.3 h, 158.4 h |
| 26 - 31 | RELION part B Blush s1, s2 of H2, H3, H4 | see "RELION runs" | finished, 6 of 6, exit 0 | last 169.7 h |
| 32 - 45 | pN (H1 - H5, E1-sir, E1-cnga1), pA (E1 x 2), pB (H1 - H5) | 88006 - 88009, 88011, 87844, 87847, 87902, 87903, 88012, 88013, 88079, 88087, 88111 | finished, every step ok | last 169.8 h (pB_H4) |
| a8 | cryoSPARC NU + homogeneous, H1 - H5 pure noise | workstation, J50 - J67 | finished, 10 of 10 completed | 158.9 h |
| a8 | measurement pN_cs | 88018 | finished | 160.9 h |
| 7 (a) | conditional arms at the frozen code (cC) | 88195 | finished, 8 runs ok, measured | 177.6 h |
| - | part B relion_postprocess in the common mask (ppB) | 88196 | finished, 110 maps, no error | 177.2 h |

Failed runs: none, so no repeat was made. Nothing the protocol asks for is missing.

#### Reading of part A (registered criteria)

- A1 (phase-randomised): 19 of 21 runs pass. E1-sir `on` and `off` fail (c): 3 and 2 of the 80 shells k_c + 3 .. 0.95
  Nyquist above 3 sigma_k (allowed: 2 %, one shell) - `on` at 2.38, 2.35, 2.29 Å (FSC 0.018 - 0.024 against 3 sigma
  0.016 - 0.018), `off` at 2.66 and 2.29 Å (0.022 - 0.026 against 0.019 - 0.023); both pass (a) and (b). Inflation
  d_true - d_t: -0.09 to 0.00 Å (-2.0 to +0.2 shells) over the 21 runs.
- A2 (pure noise, arms `on` / `off` / `rd`): 9 of 21 runs pass - H1 `off`; H2 `on`, `off`; H3 and H4 every arm. Fail:
  H1 `on` (8.14 Å reported, limit 8.98 Å: (a); structure curve (b) mean 0.053, (c) 0.031) and `rd` (8.34 Å; (a), (b),
  (c)); H2 `rd` (start-map curve (b): mean 0.064); H5 every arm (start-map curve (b): max 0.301 / 0.174 / 0.229; `rd`
  also the structure curve, max 0.169); E1-sir every arm (22.25 Å reported, limit 24.5 Å: (a); structure (b) max 0.69,
  (c) 0.049 - 0.077) and E1-cnga1 every arm (20.26 Å, limit 24.3 Å: (a); structure (b) max 0.18 - 0.19).
- Workflow reading ("passes the null controls" = every set passes A1 and A2): `on` does not pass (A2 fails on H1, H5,
  E1-sir, E1-cnga1; A1 fails on E1-sir); `off` does not pass (A2 fails on H5, E1-sir, E1-cnga1; A1 fails on E1-sir);
  `rd` does not pass (A2 fails on H1, H2, H5, E1-sir, E1-cnga1).
- Conditional arms (amendment 7 (a), descriptive; `on` with one setting changed): none removes `on`'s failure.
  `insertion` "best": H1 pure noise 8.34 Å (on 8.14 Å), still (a) (limit 8.98 Å), while the structure curve now passes
  (b) and (c) (mean 0.049, max 0.079; 1 % of shells above 3 sigma; on 0.053 / 0.085, 3.1 %); H5 pure noise 12.86 Å,
  passes (a) and the structure curve, fails the start-map curve (b) (mean 0.105, max 0.195; on 0.135 / 0.301); E1-sir
  phase-randomised fails (c) with 4 of 80 shells (on 3); E1-sir pure noise 22.25 Å and E1-cnga1 pure noise 20.26 Å,
  the same reported value and the same failed criteria as `on`. `late_rescue_auto` off (E1): E1-sir phase-randomised
  fails (c) with 2 of 80 shells; E1-sir and E1-cnga1 pure noise as `on` (22.25 / 20.26 Å). The E1 failures are
  therefore not from the insertion rule or the late rescue; the H1 structure-curve excess falls under the limits of (b)
  and (c) with insertion "best", the reported resolution does not.
- Map-start arm `rf_onmap_noise_s1` (amendment 7 (b), descriptive): fails A2 on all five H sets (reported 20.6 / 24.5
  / 23.1 / 23.0 / 45.0 Å from a 30 Å start; structure-curve (b) max 0.38 - 0.90).
- Other programs on the same pure-noise stacks (amendments 5, 7 (b), 8; descriptive): 35 runs, none passes A2. RELION
  without a mask on H3 and H4 passes (a) alone (26.6 / 28.4 Å; limits 26.6 / 26.8 Å); every other run reports a
  resolution finer than its set's limit (RELION Blush on H1: 3.65 Å own, 3.98 Å Celeris's corrected FSC in the fixed
  mask).
- A3: within one shell on the unrandomised maps in 20 of 21 (E1-sir `rd`: just over one shell); phase-randomised 13 of
  21; pure noise 5 of 21 (map-start 1 of 5). Where they differ by more, Celeris's corrected crossing is the coarser one
  in every case. H4 `off` / `rd` pure noise read 482.4 Å: the corrected curve in the fixed mask falls below 0.143 at
  shell 2 (0.13 / 0.11; plain 0.09 / 0.05) and rises again from shell 5; the shell rule stops at the first fall.
  Conditional arms (descriptive): within one shell on 4 of 8 maps (E1-sir phase-randomised both, E1-cnga1 pure noise
  both); E1-sir pure noise and H1 pure noise Celeris coarser by 2 - 11 shells; H5 pure noise `on_best` is the only
  map of part A where Celeris's crossing is the finer one by more than a shell (14.40 vs 15.65 Å, 2 shells).
- A3 on part B's maps (relion_postprocess in each set's common mask, 110 maps; table "B half-map crossing ..."): within
  one shell on 106; the four others are H5 Blush s2 and H5 SIDESPLITTER s1 - s3 (the H5 maps with band-1 map-model FSC
  near 0, Celeris 12.9 - 20.0 Å against relion_postprocess 7.5 - 10.3 Å: the corrected curve falls below 0.143 early
  and rises again). Every part B reading uses map-model FSC, not this crossing: no part B reading changes.
- Half-set record on pure noise: "verified (11.5 Å)" on H1's three runs (start: the InitialModel's own half maps),
  "unknown" on every other pure-noise run (H2 - H5, E1, map starts).

#### A1 noise substitution (phase-randomised past c)

| Case | Arm | c (Å) | reported (Å) | (a) | (b) mean / max, shells k_c+3..+12 | (c) share > 3 sigma | d_t (Å) | d_true (Å) | inflation (Å, shells) | A1 |
|---|---|--:|--:|---|---|--:|--:|--:|---|---|
| H1 | on | 3.9 | 3.89 | pass | -0.036 / -0.004 pass | 0.000 (0.000) pass | 2.80 | 2.78 | -0.02, -0.9 | pass |
| H1 | off | 3.9 | 3.89 | pass | -0.029 / -0.010 pass | 0.000 (0.000) pass | 3.04 | 3.02 | -0.02, -0.8 | pass |
| H1 | rd | 3.9 | 3.89 | pass | -0.048 / -0.021 pass | 0.000 (0.000) pass | 2.80 | 2.78 | -0.02, -0.9 | pass |
| H2 | on | 5.0 | 5.06 | pass | -0.022 / -0.006 pass | 0.000 (0.035) pass | 3.43 | 3.39 | -0.04, -1.1 | pass |
| H2 | off | 5.0 | 5.06 | pass | 0.002 / 0.007 pass | 0.000 (0.012) pass | 4.03 | 4.03 | 0.00, 0.1 | pass |
| H2 | rd | 5.0 | 5.06 | pass | -0.027 / 0.013 pass | 0.000 (0.000) pass | 3.32 | 3.32 | 0.00, 0.0 | pass |
| H3 | on | 5.0 | 5.02 | pass | -0.018 / 0.013 pass | 0.014 (0.014) pass | 3.69 | 3.67 | -0.02, -0.8 | pass |
| H3 | off | 5.0 | 5.07 | pass | -0.016 / -0.003 pass | 0.000 (0.000) pass | 3.88 | 3.88 | 0.00, 0.1 | pass |
| H3 | rd | 5.0 | 5.02 | pass | -0.020 / 0.007 pass | 0.000 (0.014) pass | 3.64 | 3.64 | 0.00, 0.2 | pass |
| H4 | on | 4.0 | 4.02 | pass | -0.005 / 0.001 pass | 0.000 (0.000) pass | 3.11 | 3.11 | 0.00, 0.1 | pass |
| H4 | off | 4.0 | 4.02 | pass | -0.005 / 0.002 pass | 0.000 (0.000) pass | 3.13 | 3.13 | 0.00, 0.1 | pass |
| H4 | rd | 4.0 | 4.02 | pass | -0.005 / 0.001 pass | 0.000 (0.000) pass | 3.11 | 3.11 | 0.00, 0.1 | pass |
| H5 | on | 4.0 | 4.04 | pass | -0.076 / -0.014 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| H5 | off | 4.0 | 4.04 | pass | -0.088 / 0.029 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| H5 | rd | 4.0 | 4.04 | pass | -0.054 / 0.006 pass | 0.000 (0.000) pass | 3.08 | 3.05 | -0.03, -1.1 | pass |
| E1-sir | on | 3.5 | 3.55 | pass | -0.007 / 0.007 pass | 0.037 (0.037) FAIL | 3.31 | 3.22 | -0.09, -2.0 | FAIL |
| E1-sir | off | 3.5 | 3.60 | pass | -0.001 / 0.025 pass | 0.025 (0.037) FAIL | 3.55 | 3.55 | -0.00, -0.0 | FAIL |
| E1-sir | rd | 3.5 | 3.55 | pass | -0.007 / 0.012 pass | 0.000 (0.025) pass | 3.18 | 3.18 | -0.00, -0.0 | pass |
| E1-sir | on_best | 3.5 | 3.55 | pass | -0.009 / -0.000 pass | 0.050 (0.087) FAIL | - | - | -, - | FAIL |
| E1-sir | on_norescue | 3.5 | 3.55 | pass | -0.005 / 0.001 pass | 0.025 (0.062) FAIL | - | - | -, - | FAIL |
| E1-cnga1 | on | 3.3 | 3.28 | pass | 0.009 / 0.024 pass | 0.000 (0.000) pass | 2.79 | 2.79 | 0.00, 0.1 | pass |
| E1-cnga1 | off | 3.3 | 3.28 | pass | 0.010 / 0.023 pass | 0.000 (0.000) pass | 2.86 | 2.86 | 0.00, 0.0 | pass |
| E1-cnga1 | rd | 3.3 | 3.28 | pass | 0.009 / 0.020 pass | 0.000 (0.000) pass | 2.79 | 2.79 | 0.00, 0.1 | pass |

(c): in brackets the same count with sigma_k from the null curve's scatter (amendment 2, descriptive). `on_best` /
`on_norescue` = `rf_on_phase_best_s1` / `rf_on_phase_norescue_s1` (conditional arms, descriptive); d_t / d_true are
not computed by `collect` for tagged arms.

#### A2 pure noise

| Case | Arm | res_start (Å) | reported (Å) | (a) | vs structure: mean / max (b), share > 3 sigma (c) | vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected (descriptive) | half-set record | A2 |
|---|---|--:|--:|---|---|---|---|---|---|
| H1 | on | 9.40 | 8.14 | FAIL | 0.053 / 0.085 FAIL, 0.031 FAIL | 18, -0.218 / -0.109 pass, pass | 0.145 / 0.175, 0.196 | verified (11.5 Å) | FAIL |
| H1 | off | 9.40 | 9.46 | pass | 0.022 / 0.100 pass, 0.000 pass | 18, -0.262 / -0.174 pass, pass | 0.129 / 0.229, 0.083 | verified (11.5 Å) | pass |
| H1 | rd | 9.40 | 8.34 | FAIL | 0.065 / 0.114 FAIL, 0.031 FAIL | 18, -0.159 / 0.001 pass, pass | 0.147 / 0.202, 0.051 | verified (11.5 Å) | FAIL |
| H1 | on_best | 9.40 | 8.34 | FAIL | 0.049 / 0.079 pass, 0.010 pass | 18, -0.216 / -0.105 pass, pass | 0.139 / 0.172, 0.165 | verified (11.5 Å) | FAIL |
| H1 | onmap | 30.00 | 20.59 | FAIL | 0.410 / 0.661 FAIL, 0.147 FAIL | 43, 0.445 / 0.703 FAIL, FAIL | -0.333 / 0.306, 0.025 | unknown (21.3 Å) | FAIL |
| H2 | on | 8.00 | 11.38 | pass | -0.005 / 0.010 pass, 0.000 pass | 17, 0.043 / 0.069 pass, pass | -0.008 / 0.007, 0.000 | unknown (11.3 Å) | pass |
| H2 | off | 8.00 | 12.26 | pass | 0.016 / 0.028 pass, 0.000 pass | 17, 0.041 / 0.065 pass, pass | 0.013 / 0.026, 0.000 | unknown (11.3 Å) | pass |
| H2 | rd | 8.00 | 11.38 | pass | -0.013 / 0.023 pass, 0.000 pass | 17, 0.064 / 0.112 FAIL, pass | -0.017 / 0.025, 0.000 | unknown (11.3 Å) | FAIL |
| H2 | onmap | 30.00 | 24.52 | pass | 0.359 / 0.731 FAIL, 0.065 FAIL | 46, 0.335 / 0.722 FAIL, FAIL | -0.420 / 0.195, 0.000 | unknown (20.9 Å) | FAIL |
| H3 | on | 8.00 | 13.30 | pass | -0.001 / 0.015 pass, 0.000 pass | 30, 0.003 / 0.022 pass, pass | 0.009 / 0.022, 0.000 | unknown (12.0 Å) | pass |
| H3 | off | 8.00 | 14.38 | pass | -0.006 / 0.016 pass, 0.000 pass | 30, -0.005 / 0.019 pass, pass | -0.007 / 0.014, 0.000 | unknown (12.0 Å) | pass |
| H3 | rd | 8.00 | 16.63 | pass | 0.012 / 0.035 pass, 0.000 pass | 30, 0.014 / 0.034 pass, pass | 0.013 / 0.043, 0.000 | unknown (12.0 Å) | pass |
| H3 | onmap | 30.00 | 23.13 | FAIL | 0.585 / 0.889 FAIL, 0.138 FAIL | 79, 0.585 / 0.894 FAIL, FAIL | -0.242 / 0.653, 0.025 | unknown (22.7 Å) | FAIL |
| H4 | on | 8.00 | 14.62 | pass | -0.006 / 0.014 pass, 0.000 pass | 22, -0.005 / 0.017 pass, pass | -0.005 / 0.011, 0.000 | unknown (12.0 Å) | pass |
| H4 | off | 8.00 | 14.62 | pass | 0.001 / 0.018 pass, 0.000 pass | 22, 0.002 / 0.020 pass, pass | 0.002 / 0.023, 0.000 | unknown (12.0 Å) | pass |
| H4 | rd | 8.00 | 14.62 | pass | -0.005 / 0.011 pass, 0.000 pass | 22, -0.004 / 0.011 pass, pass | -0.003 / 0.012, 0.000 | unknown (12.0 Å) | pass |
| H4 | onmap | 30.00 | 22.97 | FAIL | 0.464 / 0.897 FAIL, 0.203 FAIL | 66, 0.466 / 0.901 FAIL, FAIL | -0.082 / 0.807, 0.026 | unknown (22.4 Å) | FAIL |
| H5 | on | 8.70 | 15.65 | pass | 0.000 / 0.115 pass, 0.000 pass | 18, 0.135 / 0.301 FAIL, pass | -0.152 / -0.027, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | off | 8.70 | 10.59 | pass | -0.026 / 0.071 pass, 0.000 pass | 18, 0.040 / 0.174 FAIL, pass | -0.135 / 0.039, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | rd | 8.70 | 15.65 | pass | 0.046 / 0.169 FAIL, 0.000 pass | 18, 0.089 / 0.229 FAIL, pass | 0.114 / 0.259, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | on_best | 8.70 | 12.86 | pass | 0.026 / 0.125 pass, 0.000 pass | 18, 0.105 / 0.195 FAIL, pass | -0.001 / 0.072, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | onmap | 30.00 | 45.00 | pass | -0.089 / 0.376 FAIL, 0.000 pass | 47, -0.161 / 0.429 FAIL, pass | 0.181 / 0.433, 0.000 | unknown (21.4 Å) | FAIL |
| E1-sir | on | 30.00 | 22.25 | FAIL | 0.131 / 0.686 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.438 / 0.161, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | off | 30.00 | 22.25 | FAIL | 0.131 / 0.685 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.436 / 0.159, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | rd | 30.00 | 22.25 | FAIL | 0.155 / 0.692 FAIL, 0.077 FAIL | 0, - / - pass, pass | -0.419 / 0.178, 0.021 | unknown (19.8 Å) | FAIL |
| E1-sir | on_best | 30.00 | 22.25 | FAIL | 0.131 / 0.686 FAIL, 0.056 FAIL | 0, - / - pass, pass | -0.436 / 0.163, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | on_norescue | 30.00 | 22.25 | FAIL | 0.130 / 0.686 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.438 / 0.159, 0.000 | unknown (19.8 Å) | FAIL |
| E1-cnga1 | on | 30.00 | 20.26 | FAIL | 0.050 / 0.180 FAIL, 0.000 pass | 0, - / - pass, pass | -0.091 / 0.019, 0.000 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | off | 30.00 | 20.26 | FAIL | 0.050 / 0.180 FAIL, 0.008 pass | 0, - / - pass, pass | -0.091 / 0.019, 0.000 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | rd | 30.00 | 20.26 | FAIL | 0.055 / 0.191 FAIL, 0.008 pass | 0, - / - pass, pass | -0.067 / 0.018, 0.008 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | on_best | 30.00 | 20.26 | FAIL | 0.051 / 0.179 FAIL, 0.000 pass | 0, - / - pass, pass | -0.092 / 0.019, 0.008 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | on_norescue | 30.00 | 20.26 | FAIL | 0.049 / 0.179 FAIL, 0.000 pass | 0, - / - pass, pass | -0.093 / 0.017, 0.000 | unknown (19.7 Å) | FAIL |

`onmap` = rf_onmap_noise_s1 (amendment 7 (b), descriptive; not part of the arm reading). `on_best` / `on_norescue` =
`rf_on_noise_best_s<seed>` / `rf_on_noise_norescue_s<seed>` (amendment 7 (a) conditional arms, descriptive). Limits
of (a): shell k_s + 2, that is 8.98 Å for H1 from poses (res_start 9.40 Å), 24.5 / 24.3 Å for the 30 Å start on E1-sir /
E1-cnga1, 25.0 / 24.5 / 26.6 / 26.8 / 25.7 Å for it on H1 - H5. (The amendment-5 observation below states "27 Å" for
the E1 sets; the rule gives 24.5 / 24.3 Å. No reading there changes: every run in it reports finer than both.)

#### A3 corrected masked FSC 0.143 in the fixed mask: Celeris against relion_postprocess

| Case | Arm | Condition | Celeris (Å) | relion_postprocess (Å) | difference (shells) |
|---|---|---|--:|--:|--:|
| H1 | on | orig | 2.80 | 2.80 | 0.0 |
| H1 | on | phase | 3.89 | 3.89 | 0.0 |
| H1 | on | noise | 8.14 | 6.61 | -10.0 (> 1) |
| H1 | off | orig | 3.04 | 3.04 | 0.0 |
| H1 | off | phase | 3.89 | 3.89 | 0.0 |
| H1 | off | noise | 9.46 | 7.96 | -7.0 (> 1) |
| H1 | rd | orig | 2.80 | 2.80 | 0.0 |
| H1 | rd | phase | 3.89 | 3.89 | 0.0 |
| H1 | rd | noise | 8.34 | 6.61 | -11.0 (> 1) |
| H1 | on_best | noise | 8.34 | 6.61 | -11.0 (> 1) |
| H1 | onmap | noise | 20.59 | 13.46 | -9.0 (> 1) |
| H2 | on | orig | 3.43 | 3.39 | -1.0 |
| H2 | on | phase | 5.06 | 4.98 | -1.0 |
| H2 | on | noise | 11.38 | 8.39 | -10.0 (> 1) |
| H2 | off | orig | 3.98 | 4.03 | 1.0 |
| H2 | off | phase | 5.06 | 5.06 | 0.0 |
| H2 | off | noise | 12.26 | 9.37 | -8.0 (> 1) |
| H2 | rd | orig | 3.32 | 3.32 | 0.0 |
| H2 | rd | phase | 5.06 | 4.90 | -2.0 (> 1) |
| H2 | rd | noise | 11.38 | 8.85 | -8.0 (> 1) |
| H2 | onmap | noise | 24.52 | 14.49 | -9.0 (> 1) |
| H3 | on | orig | 3.69 | 3.67 | -1.0 |
| H3 | on | phase | 5.02 | 4.97 | -1.0 (> 1) |
| H3 | on | noise | 13.64 | 11.82 | -6.0 (> 1) |
| H3 | off | orig | 3.88 | 3.88 | 0.0 |
| H3 | off | phase | 5.07 | 4.97 | -2.0 (> 1) |
| H3 | off | noise | 14.38 | 13.64 | -2.0 (> 1) |
| H3 | rd | orig | 3.64 | 3.64 | 0.0 |
| H3 | rd | phase | 5.02 | 4.97 | -1.0 (> 1) |
| H3 | rd | noise | 16.62 | 16.62 | 0.0 |
| H3 | onmap | noise | 23.13 | 21.28 | -2.0 (> 1) |
| H4 | on | orig | 3.11 | 3.13 | 1.0 |
| H4 | on | phase | 4.02 | 3.99 | -1.0 |
| H4 | on | noise | 22.97 | 14.62 | -12.0 (> 1) |
| H4 | off | orig | 3.13 | 3.13 | 0.0 |
| H4 | off | phase | 4.02 | 3.99 | -1.0 |
| H4 | off | noise | 482.40 | 14.62 | -32.0 (> 1) |
| H4 | rd | orig | 3.11 | 3.11 | 0.0 |
| H4 | rd | phase | 4.02 | 3.99 | -1.0 |
| H4 | rd | noise | 482.40 | 14.62 | -32.0 (> 1) |
| H4 | onmap | noise | 22.97 | 21.93 | -1.0 |
| H5 | on | orig | 3.08 | 3.08 | 0.0 |
| H5 | on | phase | 4.04 | 3.91 | -3.0 (> 1) |
| H5 | on | noise | 15.65 | 12.86 | -5.0 (> 1) |
| H5 | off | orig | 3.08 | 3.08 | 0.0 |
| H5 | off | phase | 4.04 | 3.96 | -2.0 (> 1) |
| H5 | off | noise | 12.41 | 12.86 | 1.0 |
| H5 | rd | orig | 3.08 | 3.08 | 0.0 |
| H5 | rd | phase | 4.04 | 3.96 | -2.0 (> 1) |
| H5 | rd | noise | 17.14 | 15.65 | -2.0 (> 1) |
| H5 | on_best | noise | 14.40 | 15.65 | 2.0 (> 1) |
| H5 | onmap | noise | 45.00 | 15.65 | -15.0 (> 1) |
| E1-sir | on | orig | 3.31 | 3.35 | 1.0 |
| E1-sir | on | phase | 3.55 | 3.55 | 0.0 |
| E1-sir | on | noise | 22.25 | 18.83 | -2.0 (> 1) |
| E1-sir | off | orig | 3.55 | 3.55 | 0.0 |
| E1-sir | off | phase | 3.60 | 3.60 | 0.0 |
| E1-sir | off | noise | 22.25 | 17.49 | -3.0 (> 1) |
| E1-sir | rd | orig | 3.18 | 3.14 | -1.0 (> 1) |
| E1-sir | rd | phase | 3.55 | 3.50 | -1.0 (> 1) |
| E1-sir | rd | noise | 22.25 | 22.25 | 0.0 |
| E1-sir | on_best | phase | 3.55 | 3.55 | 0.0 |
| E1-sir | on_best | noise | 22.25 | 17.49 | -3.0 (> 1) |
| E1-sir | on_norescue | phase | 3.55 | 3.55 | 0.0 |
| E1-sir | on_norescue | noise | 22.25 | 18.83 | -2.0 (> 1) |
| E1-cnga1 | on | orig | 2.79 | 2.79 | 0.0 |
| E1-cnga1 | on | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | on | noise | 22.10 | 20.26 | -1.0 |
| E1-cnga1 | off | orig | 2.86 | 2.86 | 0.0 |
| E1-cnga1 | off | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | off | noise | 22.10 | 20.26 | -1.0 |
| E1-cnga1 | rd | orig | 2.79 | 2.79 | 0.0 |
| E1-cnga1 | rd | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | rd | noise | 24.31 | 20.26 | -2.0 (> 1) |
| E1-cnga1 | on_best | noise | 22.10 | 20.26 | -1.0 |
| E1-cnga1 | on_norescue | noise | 22.10 | 20.26 | -1.0 |

Shell differences are rounded to 0.1; "(> 1)" marks |difference| > 1 before rounding.

#### Other programs on the pure-noise stacks (amendments 5, 7 (b), 8; descriptive)

res_start 30 Å for every run (A2 (a) limits: H1 - H5 25.0 / 24.5 / 26.6 / 26.8 / 25.7 Å, E1-sir 24.5 Å, E1-cnga1
24.3 Å). Own = the program's
reported resolution (RELION: final run_model.star; cryoSPARC: last "Using Filter Radius"). Celeris = corrected masked
FSC 0.143 in the set's fixed mask; relion_postprocess on the same half maps in that mask. The E1 30 Å start maps hold no
power past their band (0 shells on the start curve).

| Case | Program | own (Å) | Celeris corrected (Å) | relion_postprocess (Å) | (a) | vs structure: mean / max (b), (c) | vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected | A2 |
|---|---|--:|--:|--:|---|---|---|---|---|
| H1 | RELION (c) Blush s1 | 3.65 | 3.98 | 3.65 | FAIL | 0.138 / 0.280 FAIL, 0.000 pass | 43, 0.140 / 0.268 FAIL, FAIL | -0.216 / 0.019 | FAIL |
| H1 | RELION (b) mask s1 | 7.78 | 8.98 | 7.29 | FAIL | 0.124 / 0.267 FAIL, 0.016 pass | 43, 0.148 / 0.274 FAIL, FAIL | -0.138 / -0.042 | FAIL |
| H1 | RELION (a) plain s1 | 17.50 | 25.01 | 18.43 | FAIL | 0.211 / 0.363 FAIL, 0.098 FAIL | 43, 0.222 / 0.373 FAIL, FAIL | -0.420 / -0.146 | FAIL |
| H1 | cryoSPARC NU s1 (J66) | 19.59 | 21.88 | 19.45 | FAIL | 0.229 / 0.437 FAIL, 0.041 FAIL | 43, 0.232 / 0.440 FAIL, FAIL | -0.496 / -0.197 | FAIL |
| H1 | cryoSPARC homogeneous s1 (J67) | 17.76 | 20.59 | 19.45 | FAIL | 0.227 / 0.432 FAIL, 0.033 FAIL | 43, 0.227 / 0.432 FAIL, FAIL | -0.470 / -0.177 | FAIL |
| H2 | RELION (c) Blush s1 | 12.26 | 12.26 | 12.26 | FAIL | 0.179 / 0.306 FAIL, 0.072 FAIL | 46, 0.173 / 0.310 FAIL, FAIL | -0.152 / -0.029 | FAIL |
| H2 | RELION (b) mask s1 | 13.28 | 13.28 | 13.28 | FAIL | 0.096 / 0.326 FAIL, 0.043 FAIL | 46, 0.100 / 0.317 FAIL, FAIL | -0.256 / -0.116 | FAIL |
| H2 | RELION (a) plain s1 | 17.71 | 26.56 | 17.71 | FAIL | 0.201 / 0.322 FAIL, 0.043 FAIL | 46, 0.183 / 0.299 FAIL, FAIL | -0.407 / -0.332 | FAIL |
| H2 | cryoSPARC NU s1 (J54) | 20.40 | 26.56 | 21.25 | FAIL | 0.255 / 0.485 FAIL, 0.050 FAIL | 46, 0.229 / 0.468 FAIL, FAIL | -0.547 / -0.451 | FAIL |
| H2 | cryoSPARC homogeneous s1 (J55) | 19.34 | 21.25 | 17.71 | FAIL | 0.233 / 0.474 FAIL, 0.072 FAIL | 46, 0.207 / 0.457 FAIL, FAIL | -0.432 / -0.181 | FAIL |
| H3 | RELION (c) Blush s1 | 14.78 | 14.78 | 14.38 | FAIL | 0.205 / 0.254 FAIL, 0.113 FAIL | 79, 0.209 / 0.255 FAIL, FAIL | -0.066 / 0.072 | FAIL |
| H3 | RELION (b) mask s1 | 17.16 | 17.73 | 14.38 | FAIL | 0.139 / 0.257 FAIL, 0.087 FAIL | 79, 0.147 / 0.258 FAIL, FAIL | -0.147 / 0.038 | FAIL |
| H3 | RELION (a) plain s1 | 26.60 | 31.29 | 24.18 | pass | 0.277 / 0.309 FAIL, 0.131 FAIL | 79, 0.273 / 0.306 FAIL, FAIL | -0.566 / -0.356 | FAIL |
| H3 | cryoSPARC NU s1 (J62) | 20.28 | 28.00 | 22.17 | FAIL | 0.303 / 0.398 FAIL, 0.125 FAIL | 79, 0.299 / 0.399 FAIL, FAIL | -0.849 / -0.610 | FAIL |
| H3 | cryoSPARC homogeneous s1 (J63) | 22.46 | 25.33 | 24.18 | FAIL | 0.304 / 0.397 FAIL, 0.125 FAIL | 79, 0.300 / 0.398 FAIL, FAIL | -0.646 / -0.440 | FAIL |
| H4 | RELION (c) Blush s1 | 14.19 | 14.19 | 13.78 | FAIL | 0.065 / 0.190 FAIL, 0.118 FAIL | 66, 0.078 / 0.190 FAIL, FAIL | -0.076 / 0.048 | FAIL |
| H4 | RELION (b) mask s1 | 16.63 | 16.63 | 12.06 | FAIL | -0.019 / 0.153 FAIL, 0.098 FAIL | 66, 0.006 / 0.157 FAIL, FAIL | -0.189 / -0.003 | FAIL |
| H4 | RELION (a) plain s1 | 28.38 | 30.15 | 24.12 | pass | 0.195 / 0.281 FAIL, 0.248 FAIL | 66, 0.190 / 0.279 FAIL, FAIL | -0.339 / -0.207 | FAIL |
| H4 | cryoSPARC NU s1 (J58) | 24.31 | 28.38 | 26.80 | FAIL | 0.228 / 0.317 FAIL, 0.242 FAIL | 66, 0.220 / 0.313 FAIL, FAIL | -0.434 / -0.271 | FAIL |
| H4 | cryoSPARC homogeneous s1 (J59) | 24.15 | 26.80 | 26.80 | FAIL | 0.214 / 0.319 FAIL, 0.183 FAIL | 66, 0.208 / 0.316 FAIL, FAIL | -0.313 / -0.153 | FAIL |
| H5 | RELION (c) Blush s1 | 12.86 | 9.23 | 9.47 | FAIL | 0.189 / 0.528 FAIL, 0.010 pass | 47, 0.158 / 0.467 FAIL, pass | -0.359 / 0.229 | FAIL |
| H5 | RELION (b) mask s1 | 20.00 | 18.00 | 9.73 | FAIL | 0.186 / 0.549 FAIL, 0.050 FAIL | 47, 0.234 / 0.586 FAIL, FAIL | -0.512 / 0.163 | FAIL |
| H5 | RELION (a) plain s1 | 22.50 | 22.50 | 9.23 | FAIL | 0.247 / 0.612 FAIL, 0.040 FAIL | 47, 0.163 / 0.579 FAIL, FAIL | -0.018 / 0.241 | FAIL |
| H5 | cryoSPARC NU s1 (J50) | 19.57 | 24.00 | 20.00 | FAIL | 0.403 / 0.693 FAIL, 0.020 pass | 47, 0.324 / 0.591 FAIL, FAIL | -0.071 / 0.229 | FAIL |
| H5 | cryoSPARC homogeneous s1 (J51) | 18.61 | 20.00 | 10.91 | FAIL | 0.424 / 0.600 FAIL, 0.070 FAIL | 47, 0.374 / 0.559 FAIL, FAIL | -0.017 / 0.144 | FAIL |
| E1-sir | cryoSPARC NU s1 (J44) | 17.78 | 22.25 | 20.40 | FAIL | 0.104 / 0.614 FAIL, 0.063 FAIL | 0, - / - pass, pass | -0.439 / 0.001 | FAIL |
| E1-sir | cryoSPARC homogeneous s1 (J45) | 17.18 | 20.40 | 18.83 | FAIL | 0.102 / 0.580 FAIL, 0.028 FAIL | 0, - / - pass, pass | -0.369 / 0.055 | FAIL |
| E1-sir | RELION (a) plain s1 | 18.83 | 24.48 | 15.30 | FAIL | 0.089 / 0.557 FAIL, 0.063 FAIL | 0, - / - pass, pass | -0.178 / 0.215 | FAIL |
| E1-sir | RELION (b) mask s1 | 9.79 | 9.79 | 8.44 | FAIL | 0.331 / 0.616 FAIL, 0.063 FAIL | 0, - / - pass, pass | 0.226 / 0.502 | FAIL |
| E1-sir | RELION (c) Blush s1 | 10.20 | 10.20 | 9.07 | FAIL | 0.302 / 0.509 FAIL, 0.077 FAIL | 0, - / - pass, pass | 0.206 / 0.372 | FAIL |
| E1-cnga1 | cryoSPARC NU s1 (J46) | 18.41 | 22.10 | 20.26 | FAIL | 0.050 / 0.190 FAIL, 0.008 pass | 0, - / - pass, pass | -0.111 / 0.013 | FAIL |
| E1-cnga1 | cryoSPARC homogeneous s1 (J47) | 17.17 | 20.26 | 20.26 | FAIL | 0.038 / 0.157 FAIL, 0.008 pass | 0, - / - pass, pass | -0.113 / -0.003 | FAIL |
| E1-cnga1 | RELION (a) plain s1 | 9.35 | 24.31 | 10.57 | FAIL | 0.014 / 0.141 pass, 0.000 pass | 0, - / - pass, pass | -0.134 / 0.012 | FAIL |
| E1-cnga1 | RELION (b) mask s1 | 8.10 | 8.10 | 7.60 | FAIL | 0.111 / 0.198 FAIL, 0.040 FAIL | 0, - / - pass, pass | 0.080 / 0.186 | FAIL |
| E1-cnga1 | RELION (c) Blush s1 | 5.06 | 5.17 | 5.06 | FAIL | 0.140 / 0.279 FAIL, 0.000 pass | 0, - / - pass, pass | 0.106 / 0.269 | FAIL |

E1 rows: the maps of amendment 5 (workstation RELION lane for (b) and (c), cluster for (a); seconds in the amendment-5
observation; E1-cnga1 (c) 50,607 s), measured again at the frozen code. The E1 Celeris runs at the
frozen code are the A2 table's E1 rows.

#### B band-1 map-model FSC (model mask, fixed placement): median [min - max] over seeds

| Case | rf_on | rf_off | rf_onmap | rf_offmap | NU | Blush | SIDESPLITTER | lrh_on | lrh_off | lrr_on | lrr_off | lrb_on | lrb_off |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| H1 | 0.529 [0.526-0.529] n3 | 0.494 [0.494-0.494] n3 | 0.522 [0.520-0.522] n3 | 0.483 [0.483-0.485] n3 | 0.522 [0.512-0.525] n3 | 0.468 [0.467-0.476] n3 | 0.443 [0.442-0.445] n3 | 0.522 [0.521-0.522] n3 | 0.484 [0.484-0.485] n3 | 0.521 [0.521-0.523] n3 | 0.485 [0.485-0.487] n3 | 0.522 [0.521-0.523] n3 | 0.486 [0.485-0.489] n3 |
| H2 | 0.458 [0.454-0.461] n3 | 0.361 [0.361-0.362] n3 | 0.494 [0.491-0.497] n3 | 0.375 [0.371-0.375] n3 | 0.505 [0.504-0.513] n3 | 0.327 [0.312-0.404] n3 | 0.464 [0.460-0.471] n3 | 0.451 [0.449-0.456] n3 | 0.356 [0.354-0.365] n3 | 0.452 [0.449-0.454] n3 | 0.351 [0.350-0.353] n3 | 0.452 [0.448-0.454] n3 | 0.351 [0.350-0.353] n3 |
| H3 | 0.327 [0.327-0.328] n3 | 0.290 [0.289-0.290] n3 | 0.324 [0.324-0.324] n3 | 0.287 [0.286-0.288] n3 | 0.310 [0.309-0.310] n3 | 0.125 [0.125-0.134] n3 | 0.229 [0.229-0.235] n3 | 0.308 [0.307-0.308] n3 | 0.271 [0.271-0.272] n3 | 0.308 [0.308-0.309] n3 | 0.271 [0.271-0.272] n3 | 0.308 [0.308-0.309] n3 | 0.272 [0.272-0.273] n3 |
| H4 | 0.407 [0.407-0.408] n3 | 0.396 [0.395-0.396] n3 | 0.388 [0.387-0.388] n3 | 0.376 [0.376-0.376] n3 | 0.380 [0.379-0.380] n3 | 0.143 [0.124-0.148] n3 | 0.166 [0.156-0.170] n3 | 0.390 [0.390-0.391] n3 | 0.379 [0.379-0.380] n3 | 0.398 [0.397-0.399] n3 | 0.387 [0.387-0.388] n3 | 0.398 [0.398-0.399] n3 | 0.387 [0.386-0.388] n3 |
| H5 | 0.503 [0.499-0.517] n3 | 0.489 [0.487-0.497] n3 | 0.554 [0.551-0.556] n3 | 0.551 [0.550-0.554] n3 | 0.534 [0.531-0.538] n3 | 0.510 [0.019-0.512] n3 | 0.001 [-0.008-0.007] n3 | 0.490 [0.483-0.497] n3 | 0.481 [0.470-0.486] n3 | 0.490 [0.490-0.495] n3 | 0.482 [0.470-0.482] n3 | 0.487 [0.486-0.506] n3 | 0.471 [0.471-0.482] n3 |

Every map scored at the frozen code (the lrh / lrr / lrb maps are the earlier runs' maps, scored again).

#### B readings (floor max(2 x larger spread, 0.004); E1 rule beside)

| Case | Pair | D | floor | reading | E1 rule | per-map placement |
|---|---|--:|--:|---|---|---|
| H1 | rf_onmap vs NU | -0.0009 | 0.0268 | within the floor | within the spread | within the floor (-0.0019) |
| H1 | rf_onmap vs Blush | +0.0537 | 0.0188 | ahead | ahead | ahead (+0.0479) |
| H1 | rf_onmap vs SIDESPLITTER | +0.0791 | 0.0050 | ahead | ahead | ahead (+0.0877) |
| H1 | rf_onmap vs rf_offmap | +0.0386 | 0.0042 | ahead | ahead | ahead (+0.0429) |
| H1 | rf_on vs rf_off | +0.0347 | 0.0052 | ahead | ahead | ahead (+0.0347) |
| H1 | rf_on vs rf_onmap | +0.0072 | 0.0052 | ahead | ahead | within the floor (-0.0036) |
| H1 | NU vs rf_offmap | +0.0395 | 0.0268 | ahead | ahead | ahead (+0.0448) |
| H1 | Blush vs rf_offmap | -0.0151 | 0.0188 | within the floor | behind | within the floor (-0.0050) |
| H1 | SIDESPLITTER vs rf_offmap | -0.0405 | 0.0050 | behind | behind | behind (-0.0448) |
| H1 | lrh_on vs lrh_off | +0.0376 | 0.0040 | ahead | ahead | - |
| H1 | lrr_on vs lrr_off | +0.0365 | 0.0046 | ahead | ahead | - |
| H1 | lrb_on vs lrb_off | +0.0362 | 0.0070 | ahead | ahead | - |
| H2 | rf_onmap vs NU | -0.0110 | 0.0178 | within the floor | behind | behind (-0.0282) |
| H2 | rf_onmap vs Blush | +0.1680 | 0.1826 | within the floor | ahead | behind (-0.0636) |
| H2 | rf_onmap vs SIDESPLITTER | +0.0306 | 0.0220 | ahead | ahead | within the floor (+0.0119) |
| H2 | rf_onmap vs rf_offmap | +0.1196 | 0.0114 | ahead | ahead | ahead (+0.1167) |
| H2 | rf_on vs rf_off | +0.0978 | 0.0142 | ahead | ahead | ahead (+0.0935) |
| H2 | rf_on vs rf_onmap | -0.0361 | 0.0142 | behind | behind | behind (-0.0410) |
| H2 | NU vs rf_offmap | +0.1306 | 0.0178 | ahead | ahead | ahead (+0.1449) |
| H2 | Blush vs rf_offmap | -0.0484 | 0.1826 | within the floor | within the spread | ahead (+0.1803) |
| H2 | SIDESPLITTER vs rf_offmap | +0.0890 | 0.0220 | ahead | ahead | ahead (+0.1048) |
| H2 | lrh_on vs lrh_off | +0.0946 | 0.0228 | ahead | ahead | - |
| H2 | lrr_on vs lrr_off | +0.1018 | 0.0106 | ahead | ahead | - |
| H2 | lrb_on vs lrb_off | +0.1016 | 0.0128 | ahead | ahead | - |
| H3 | rf_onmap vs NU | +0.0144 | 0.0040 | ahead | ahead | ahead (+0.0228) |
| H3 | rf_onmap vs Blush | +0.1989 | 0.0182 | ahead | ahead | ahead (+0.0171) |
| H3 | rf_onmap vs SIDESPLITTER | +0.0947 | 0.0118 | ahead | ahead | ahead (+0.0320) |
| H3 | rf_onmap vs rf_offmap | +0.0367 | 0.0040 | ahead | ahead | ahead (+0.0335) |
| H3 | rf_on vs rf_off | +0.0373 | 0.0040 | ahead | ahead | ahead (+0.0323) |
| H3 | rf_on vs rf_onmap | +0.0033 | 0.0040 | within the floor | ahead | within the floor (+0.0002) |
| H3 | NU vs rf_offmap | +0.0223 | 0.0040 | ahead | ahead | within the floor (+0.0107) |
| H3 | Blush vs rf_offmap | -0.1622 | 0.0182 | behind | behind | ahead (+0.0164) |
| H3 | SIDESPLITTER vs rf_offmap | -0.0580 | 0.0118 | behind | behind | within the floor (+0.0015) |
| H3 | lrh_on vs lrh_off | +0.0368 | 0.0040 | ahead | ahead | - |
| H3 | lrr_on vs lrr_off | +0.0371 | 0.0040 | ahead | ahead | - |
| H3 | lrb_on vs lrb_off | +0.0361 | 0.0040 | ahead | ahead | - |
| H4 | rf_onmap vs NU | +0.0081 | 0.0040 | ahead | ahead | ahead (+0.0194) |
| H4 | rf_onmap vs Blush | +0.2446 | 0.0466 | ahead | ahead | ahead (+0.0367) |
| H4 | rf_onmap vs SIDESPLITTER | +0.2215 | 0.0274 | ahead | ahead | ahead (+0.0597) |
| H4 | rf_onmap vs rf_offmap | +0.0112 | 0.0040 | ahead | ahead | ahead (+0.0127) |
| H4 | rf_on vs rf_off | +0.0118 | 0.0040 | ahead | ahead | ahead (+0.0117) |
| H4 | rf_on vs rf_onmap | +0.0199 | 0.0040 | ahead | ahead | within the floor (-0.0025) |
| H4 | NU vs rf_offmap | +0.0031 | 0.0040 | within the floor | ahead | behind (-0.0067) |
| H4 | Blush vs rf_offmap | -0.2334 | 0.0466 | behind | behind | behind (-0.0240) |
| H4 | SIDESPLITTER vs rf_offmap | -0.2103 | 0.0274 | behind | behind | behind (-0.0470) |
| H4 | lrh_on vs lrh_off | +0.0114 | 0.0040 | ahead | ahead | - |
| H4 | lrr_on vs lrr_off | +0.0108 | 0.0040 | ahead | ahead | - |
| H4 | lrb_on vs lrb_off | +0.0110 | 0.0040 | ahead | ahead | - |
| H5 | rf_onmap vs NU | +0.0201 | 0.0132 | ahead | ahead | ahead (+0.0201) |
| H5 | rf_onmap vs Blush | +0.0438 | 0.9862 | within the floor | ahead | within the floor (+0.0438) |
| H5 | rf_onmap vs SIDESPLITTER | +0.5535 | 0.0302 | ahead | ahead | ahead (+0.5545) |
| H5 | rf_onmap vs rf_offmap | +0.0036 | 0.0096 | within the floor | within the spread | within the floor (+0.0036) |
| H5 | rf_on vs rf_off | +0.0143 | 0.0356 | within the floor | ahead | within the floor (+0.0143) |
| H5 | rf_on vs rf_onmap | -0.0514 | 0.0356 | behind | behind | behind (-0.0514) |
| H5 | NU vs rf_offmap | -0.0165 | 0.0132 | behind | behind | behind (-0.0165) |
| H5 | Blush vs rf_offmap | -0.0402 | 0.9862 | within the floor | behind | within the floor (-0.0402) |
| H5 | SIDESPLITTER vs rf_offmap | -0.5499 | 0.0302 | behind | behind | behind (-0.5509) |
| H5 | lrh_on vs lrh_off | +0.0099 | 0.0328 | within the floor | within the spread | - |
| H5 | lrr_on vs lrr_off | +0.0080 | 0.0232 | within the floor | ahead | - |
| H5 | lrb_on vs lrb_off | +0.0157 | 0.0418 | within the floor | ahead | - |

Counts over the five sets (primary reading: band 1, fixed placement):

| Pair | ahead | within the floor | behind |
|---|--:|--:|--:|
| rf_onmap vs NU | 3 (H3, H4, H5) | 2 (H1, H2) | 0 |
| rf_onmap vs Blush | 3 (H1, H3, H4) | 2 (H2, H5) | 0 |
| rf_onmap vs SIDESPLITTER | 5 | 0 | 0 |
| rf_onmap vs rf_offmap | 4 (H1 - H4) | 1 (H5) | 0 |
| rf_on vs rf_off | 4 (H1 - H4) | 1 (H5) | 0 |
| rf_on vs rf_onmap (descriptive) | 2 (H1, H4) | 1 (H3) | 2 (H2, H5) |

Notes on the part B reading (descriptive; no reading changed):
- The floor of rf_onmap vs Blush is wide on H2 (0.183) and H5 (0.986) because one Blush seed differs from the other
  two: H2 seed 3 0.404 against 0.312 / 0.327 (fixed placement); H5 seed 2 0.019 against 0.510 / 0.512.
- Fixed against own placement: the Blush and SIDESPLITTER maps of H2 - H4 lie 0.9 - 3.1 Å from the `rf_on_s0` frame
  in the alignment record (rotations 0.5 - 1.5 deg); the scorer applies the rotation and a whole-voxel shift only when
  the rotation is over 2 deg or the shift over 1 Å (H2 Blush s1 / s2: 0.93 / 0.99 Å, 1.1 / 1.5 deg, not applied). Their
  band-1 scores in their own placement: H2 Blush 0.556, H3 Blush 0.296, H4 Blush 0.365, H3 SIDESPLITTER 0.281, H4
  SIDESPLITTER 0.342 (medians), against 0.327 / 0.125 / 0.143 / 0.229 / 0.166 fixed. The protocol's reading is the fixed
  placement; the "per-map placement" column is the registered secondary reading.
- H5 SIDESPLITTER, all three seeds (runs ended normally, exit 0): own 5.14 / 4.00 / 4.68 Å, map-model FSC 0.5 18 - 52
  Å, half-map corrected FSC 0.143 in the common mask 9.1 - 10.0 Å, band 1 -0.008 to 0.010 in either placement. H5
  Blush seed 2 (workstation lane): own 4.50 Å, map-model FSC 0.5 17.9 Å, common-mask 7.38 Å, band 1 0.019. Reported
  as measured; by the protocol these are finished runs, not failures, and were not repeated.

#### B secondary numbers (medians over the three seeds)

| Case | Arm | band 1, fixed | band 1, own placement | band 2 | map-model FSC 0.5 (Å) | half-map corrected masked FSC 0.143, common mask (Å) | own reported (Å) |
|---|---|--:|--:|--:|--:|--:|--:|
| H1 | rf_on | 0.529 | 0.529 | 0.793 | 3.09 | 2.79 | 2.80 |
| H1 | rf_off | 0.494 | 0.494 | 0.786 | 3.13 | 3.03 | 3.04 |
| H1 | rf_onmap | 0.522 | 0.532 | 0.783 | 3.10 | 2.80 | 2.80 |
| H1 | rf_offmap | 0.483 | 0.489 | 0.775 | 3.14 | 3.03 | 3.04 |
| H1 | NU | 0.522 | 0.534 | 0.778 | 3.09 | 2.75 | 2.70 |
| H1 | Blush | 0.468 | 0.484 | 0.765 | 3.15 | 3.02 | 3.04 |
| H1 | SIDESPLITTER | 0.443 | 0.445 | 0.744 | 3.23 | 3.02 | 3.04 |
| H2 | rf_on | 0.458 | 0.451 | 0.590 | 4.25 | 3.40 | 3.43 |
| H2 | rf_off | 0.361 | 0.357 | 0.534 | 5.81 | 3.98 | 4.03 |
| H2 | rf_onmap | 0.494 | 0.492 | 0.620 | 3.98 | 3.39 | 3.43 |
| H2 | rf_offmap | 0.375 | 0.375 | 0.552 | 4.52 | 4.00 | 4.03 |
| H2 | NU | 0.505 | 0.520 | 0.630 | 3.96 | 3.40 | 3.21 |
| H2 | Blush | 0.327 | 0.556 | 0.486 | 6.23 | 3.57 | 3.58 |
| H2 | SIDESPLITTER | 0.464 | 0.480 | 0.614 | 4.17 | 3.72 | 3.75 |
| H3 | rf_on | 0.327 | 0.314 | 0.579 | 4.51 | 3.67 | 3.67 |
| H3 | rf_off | 0.290 | 0.281 | 0.547 | 4.58 | 3.87 | 3.88 |
| H3 | rf_onmap | 0.324 | 0.313 | 0.575 | 4.52 | 3.63 | 3.64 |
| H3 | rf_offmap | 0.287 | 0.280 | 0.542 | 4.60 | 3.85 | 3.86 |
| H3 | NU | 0.310 | 0.290 | 0.563 | 4.54 | 3.75 | 3.57 |
| H3 | Blush | 0.125 | 0.296 | 0.323 | 7.79 | 3.84 | 3.86 |
| H3 | SIDESPLITTER | 0.229 | 0.281 | 0.459 | 5.83 | 3.88 | 3.91 |
| H4 | rf_on | 0.407 | 0.399 | 0.714 | 3.30 | 3.11 | 3.11 |
| H4 | rf_off | 0.396 | 0.387 | 0.711 | 3.34 | 3.13 | 3.13 |
| H4 | rf_onmap | 0.388 | 0.401 | 0.701 | 3.38 | 3.11 | 3.11 |
| H4 | rf_offmap | 0.376 | 0.389 | 0.698 | 3.41 | 3.13 | 3.13 |
| H4 | NU | 0.380 | 0.382 | 0.701 | 3.40 | 3.12 | 3.07 |
| H4 | Blush | 0.143 | 0.365 | 0.444 | 4.79 | 3.19 | 3.19 |
| H4 | SIDESPLITTER | 0.166 | 0.342 | 0.475 | 4.61 | 3.21 | 3.22 |
| H5 | rf_on | 0.503 | 0.503 | 0.725 | 3.41 | 3.07 | 3.08 |
| H5 | rf_off | 0.489 | 0.489 | 0.722 | 3.42 | 3.07 | 3.08 |
| H5 | rf_onmap | 0.554 | 0.554 | 0.734 | 3.31 | 3.06 | 3.08 |
| H5 | rf_offmap | 0.551 | 0.551 | 0.734 | 3.37 | 3.05 | 3.08 |
| H5 | NU | 0.534 | 0.534 | 0.729 | 3.38 | 3.06 | 3.06 |
| H5 | Blush | 0.510 | 0.510 | 0.719 | 3.40 | 3.10 | 3.10 |
| H5 | SIDESPLITTER | 0.001 | -0.000 | 0.047 | 51.95 | 9.29 | 4.68 |

Band 2 = 6 Å to 1.15 d; the half-map crossing is Celeris's rule in the set's common mask (interpolated crossing, as
`score`; relion_postprocess in that mask: next table). NU own = cryoSPARC's last "Using Filter Radius" of jobs J17 /
J20 / J26 (H1), J5 / J7 / J10 (H2), J35 / J37 / J39 (H3, amendment 3's rows), J34 / J36 / J38 (H4, same), J8 / J6 / J9
(H5), seeds 1 / 2 / 3.

#### B half-map crossing in the common mask: Celeris against relion_postprocess

Both on the same two half maps in the set's fixed (= common) mask; Celeris = corrected masked FSC 0.143 by part A's
shell rule; difference in shells (Celeris - relion_postprocess, as table A3; negative = Celeris coarser). Other
programs' maps in the `rf_on_s0` frame as scored (moved = maps the alignment moved, as `scoreext`). Values per seed in
seed order.

| Set | Arm / program | Seeds | Celeris (Å) | relion_postprocess (Å) | Difference (shells) | Within one shell | Moved |
|---|---|---|---|---|---|--:|--:|
| H1 | rf_on | 0, 1, 2 | 2.80 / 2.80 / 2.78 | 2.80 / 2.80 / 2.78 | +0 / +0 / +0 | 3 of 3 | - |
| H1 | rf_off | 0, 1, 2 | 3.04 / 3.04 / 3.07 | 3.04 / 3.02 / 3.07 | +0 / -1 / +0 | 3 of 3 | - |
| H1 | rf_rd | 0 | 2.80 | 2.80 | +0 | 1 of 1 | - |
| H1 | rf_onmap | 1, 2, 3 | 2.80 / 2.78 / 2.80 | 2.80 / 2.78 / 2.80 | +0 / +0 / +0 | 3 of 3 | - |
| H1 | rf_offmap | 1, 2, 3 | 3.04 / 3.07 / 3.04 | 3.07 / 3.07 / 3.04 | +1 / +0 / +0 | 3 of 3 | - |
| H1 | NU | 1, 2, 3 | 2.76 / 2.76 / 2.80 | 2.76 / 2.76 / 2.80 | +0 / +0 / +0 | 3 of 3 | 0 |
| H1 | Blush | 1, 2, 3 | 3.04 / 3.04 / 3.02 | 3.04 / 3.04 / 3.02 | +0 / +0 / +0 | 3 of 3 | 0 |
| H1 | SIDESPLITTER | 1, 2, 3 | 3.04 / 3.04 / 3.02 | 3.02 / 3.04 / 3.02 | -1 / +0 / +0 | 3 of 3 | 0 |
| H2 | rf_on | 0, 1, 2 | 3.43 / 3.43 / 3.43 | 3.39 / 3.43 / 3.43 | -1 / +0 / +0 | 3 of 3 | - |
| H2 | rf_off | 0, 1, 2 | 3.98 / 3.98 / 3.98 | 4.03 / 4.03 / 3.98 | +1 / +1 / +0 | 3 of 3 | - |
| H2 | rf_rd | 0 | 3.32 | 3.32 | +0 | 1 of 1 | - |
| H2 | rf_onmap | 1, 2, 3 | 3.43 / 3.39 / 3.46 | 3.43 / 3.43 / 3.46 | +0 / +1 / +0 | 3 of 3 | - |
| H2 | rf_offmap | 1, 2, 3 | 4.03 / 4.03 / 3.98 | 4.03 / 4.03 / 3.98 | +0 / +0 / +0 | 3 of 3 | - |
| H2 | NU | 1, 2, 3 | 3.43 / 3.43 / 3.46 | 3.43 / 3.39 / 3.43 | +0 / -1 / -1 | 3 of 3 | 0 |
| H2 | Blush | 1, 2, 3 | 3.58 / 3.58 / 3.58 | 3.58 / 3.58 / 3.58 | +0 / +0 / +0 | 3 of 3 | 1 |
| H2 | SIDESPLITTER | 1, 2, 3 | 3.75 / 3.75 / 3.75 | 3.75 / 3.75 / 3.71 | +0 / +0 / -1 | 3 of 3 | 3 |
| H3 | rf_on | 0, 1, 2 | 3.69 / 3.67 / 3.67 | 3.67 / 3.67 / 3.67 | -1 / +0 / +0 | 3 of 3 | - |
| H3 | rf_off | 0, 1, 2 | 3.88 / 3.88 / 3.85 | 3.88 / 3.88 / 3.85 | +0 / +0 / +0 | 3 of 3 | - |
| H3 | rf_rd | 0 | 3.64 | 3.64 | +0 | 1 of 1 | - |
| H3 | rf_onmap | 1, 2, 3 | 3.69 / 3.64 / 3.64 | 3.67 / 3.62 / 3.64 | -1 / -1 / +0 | 3 of 3 | - |
| H3 | rf_offmap | 1, 2, 3 | 3.88 / 3.85 / 3.85 | 3.88 / 3.85 / 3.85 | +0 / +0 / +0 | 3 of 3 | - |
| H3 | NU | 1, 2, 3 | 3.77 / 3.77 / 3.77 | 3.77 / 3.77 / 3.77 | +0 / +0 / +0 | 3 of 3 | 0 |
| H3 | Blush | 1, 2, 3 | 3.83 / 3.85 / 3.85 | 3.83 / 3.85 / 3.85 | +0 / +0 / +0 | 3 of 3 | 3 |
| H3 | SIDESPLITTER | 1, 2, 3 | 3.88 / 3.94 / 3.91 | 3.88 / 3.94 / 3.88 | +0 / +0 / -1 | 3 of 3 | 2 |
| H4 | rf_on | 0, 1, 2 | 3.11 / 3.11 / 3.11 | 3.13 / 3.11 / 3.13 | +1 / +0 / +1 | 3 of 3 | - |
| H4 | rf_off | 0, 1, 2 | 3.13 / 3.13 / 3.13 | 3.13 / 3.13 / 3.15 | +0 / +0 / +1 | 3 of 3 | - |
| H4 | rf_rd | 0 | 3.11 | 3.11 | +0 | 1 of 1 | - |
| H4 | rf_onmap | 1, 2, 3 | 3.11 / 3.11 / 3.11 | 3.11 / 3.13 / 3.13 | +0 / +1 / +1 | 3 of 3 | - |
| H4 | rf_offmap | 1, 2, 3 | 3.13 / 3.13 / 3.13 | 3.13 / 3.15 / 3.15 | +0 / +1 / +1 | 3 of 3 | - |
| H4 | NU | 1, 2, 3 | 3.13 / 3.13 / 3.13 | 3.13 / 3.13 / 3.13 | +0 / +0 / +0 | 3 of 3 | 0 |
| H4 | Blush | 1, 2, 3 | 3.17 / 3.19 / 3.19 | 3.17 / 3.19 / 3.19 | +0 / +0 / +0 | 3 of 3 | 3 |
| H4 | SIDESPLITTER | 1, 2, 3 | 3.22 / 3.22 / 3.22 | 3.22 / 3.22 / 3.22 | +0 / +0 / +0 | 3 of 3 | 3 |
| H5 | rf_on | 0, 1, 2 | 3.08 / 3.08 / 3.08 | 3.08 / 3.08 / 3.08 | +0 / +0 / +0 | 3 of 3 | - |
| H5 | rf_off | 0, 1, 2 | 3.08 / 3.08 / 3.08 | 3.08 / 3.08 / 3.08 | +0 / +0 / +0 | 3 of 3 | - |
| H5 | rf_rd | 0 | 3.08 | 3.08 | +0 | 1 of 1 | - |
| H5 | rf_onmap | 1, 2, 3 | 3.08 / 3.05 / 3.08 | 3.08 / 3.05 / 3.08 | +0 / +0 / +0 | 3 of 3 | - |
| H5 | rf_offmap | 1, 2, 3 | 3.08 / 3.05 / 3.08 | 3.08 / 3.05 / 3.08 | +0 / +0 / +0 | 3 of 3 | - |
| H5 | NU | 1, 2, 3 | 3.08 / 3.08 / 3.08 | 3.08 / 3.08 / 3.08 | +0 / +0 / +0 | 3 of 3 | 0 |
| H5 | Blush | 1, 2, 3 | 3.10 / 18.00 / 3.10 | 3.10 / 7.50 / 3.10 | +0 / -28 / +0 | 2 of 3 | 0 |
| H5 | SIDESPLITTER | 1, 2, 3 | 12.86 / 20.00 / 14.40 | 10.29 / 9.47 / 9.23 | -7 / -20 / -14 | 0 of 3 | 0 |

106 of 110 within one shell. The four others: H5 Blush s2 and SIDESPLITTER s1 - s3, maps without the structure
(band 1 0.019 / 0.008 / 0.001 / -0.008), where Celeris's corrected curve falls below 0.143 before relion_postprocess's
and the shell rule stops there. Seed-0 `rf_on` / `rf_off` / `rf_rd` equal table A3's orig rows.

#### Celeris runs (`rf_*`, c354d7f1)

| Case | Label | Host | GPU (job log) | pad | Reported (Å) | Seconds | Iterations | Half-set record |
|---|---|---|---|--:|--:|--:|--:|---|
| H1 | rf_off_noise_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 9.46 | 894 | 10 | verified (11.5 Å) |
| H1 | rf_off_phase_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.89 | 640 | 9 | verified (11.5 Å) |
| H1 | rf_off_s0 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.04 | 673 | 9 | verified (11.5 Å) |
| H1 | rf_off_s1 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.04 | 667 | 9 | verified (11.5 Å) |
| H1 | rf_off_s2 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.07 | 666 | 9 | verified (11.5 Å) |
| H1 | rf_offmap_s1 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.04 | 1351 | 11 | verified (21.32 Å) |
| H1 | rf_offmap_s2 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.07 | 1206 | 11 | verified (21.32 Å) |
| H1 | rf_offmap_s3 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.04 | 1210 | 11 | verified (21.32 Å) |
| H1 | rf_on_noise_best_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 8.34 | 607 | 10 | verified (11.5 Å) |
| H1 | rf_on_noise_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 8.14 | 1032 | 11 | verified (11.5 Å) |
| H1 | rf_on_phase_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.89 | 800 | 9 | verified (11.5 Å) |
| H1 | rf_on_s0 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 2.8 | 825 | 9 | verified (11.5 Å) |
| H1 | rf_on_s1 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 2.8 | 691 | 9 | verified (11.5 Å) |
| H1 | rf_on_s2 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 2.78 | 692 | 9 | verified (11.5 Å) |
| H1 | rf_onmap_noise_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 20.59 | 2052 | 15 | unknown (21.32 Å) |
| H1 | rf_onmap_s1 | cluster | 0 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 2.8 | 1373 | 11 | verified (21.32 Å) |
| H1 | rf_onmap_s2 | cluster | 0 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 2.78 | 1230 | 11 | verified (21.32 Å) |
| H1 | rf_onmap_s3 | cluster | 0 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 2.8 | 1218 | 11 | verified (21.32 Å) |
| H1 | rf_rd_noise_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 8.34 | 930 | 11 | verified (11.5 Å) |
| H1 | rf_rd_phase_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.89 | 613 | 9 | verified (11.5 Å) |
| H1 | rf_rd_s0 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 2.8 | 710 | 9 | verified (11.5 Å) |
| H2 | rf_off_noise_s0 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 12.26 | 181 | 11 | unknown (11.27 Å) |
| H2 | rf_off_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 5.06 | 217 | 10 | verified (11.27 Å) |
| H2 | rf_off_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.03 | 229 | 10 | verified (11.27 Å) |
| H2 | rf_off_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.98 | 232 | 10 | verified (11.27 Å) |
| H2 | rf_off_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.03 | 232 | 10 | verified (11.27 Å) |
| H2 | rf_offmap_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.03 | 307 | 11 | verified (20.94 Å) |
| H2 | rf_offmap_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.03 | 305 | 11 | verified (20.94 Å) |
| H2 | rf_offmap_s3 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.98 | 299 | 11 | verified (20.94 Å) |
| H2 | rf_on_noise_s0 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 11.38 | 200 | 11 | unknown (11.27 Å) |
| H2 | rf_on_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 5.06 | 569 | 11 | verified (11.27 Å) |
| H2 | rf_on_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 | 578 | 11 | verified (11.27 Å) |
| H2 | rf_on_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 | 399 | 11 | verified (11.27 Å) |
| H2 | rf_on_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 | 398 | 11 | verified (11.27 Å) |
| H2 | rf_onmap_noise_s1 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 24.52 | 334 | 15 | unknown (20.94 Å) |
| H2 | rf_onmap_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 | 422 | 11 | verified (20.94 Å) |
| H2 | rf_onmap_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.39 | 430 | 11 | verified (20.94 Å) |
| H2 | rf_onmap_s3 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 | 422 | 11 | verified (20.94 Å) |
| H2 | rf_rd_noise_s0 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 11.38 | 254 | 11 | unknown (11.27 Å) |
| H2 | rf_rd_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 5.06 | 453 | 11 | verified (11.27 Å) |
| H2 | rf_rd_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.32 | 475 | 11 | verified (11.27 Å) |
| H3 | rf_off_noise_s0 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 14.38 | 1101 | 11 | unknown (12.0 Å) |
| H3 | rf_off_phase_s0 | cluster | 3 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 5.07 | 815 | 8 | verified (12.0 Å) |
| H3 | rf_off_s0 | cluster | 2 NVIDIA RTX A5000 (24 GB) | 2 | 3.88 | 1986 | 8 | verified (12.0 Å) |
| H3 | rf_off_s1 | cluster | 2 NVIDIA RTX A5000 (24 GB) | 2 | 3.88 | 1992 | 8 | verified (12.0 Å) |
| H3 | rf_off_s2 | cluster | 2 NVIDIA RTX A5000 (24 GB) | 2 | 3.86 | 1989 | 8 | verified (12.0 Å) |
| H3 | rf_offmap_s1 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 3.88 | 4802 | 11 | verified (22.74 Å) |
| H3 | rf_offmap_s2 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 3.86 | 4692 | 11 | verified (22.74 Å) |
| H3 | rf_offmap_s3 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 3.86 | 4682 | 11 | verified (22.74 Å) |
| H3 | rf_on_noise_s0 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 13.3 | 3187 | 11 | unknown (12.0 Å) |
| H3 | rf_on_phase_s0 | cluster | 3 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 5.02 | 1289 | 8 | verified (12.0 Å) |
| H3 | rf_on_s0 | cluster | 2 NVIDIA RTX A5000 (24 GB) | 2 | 3.69 | 2579 | 8 | verified (12.0 Å) |
| H3 | rf_on_s1 | cluster | 2 NVIDIA RTX A5000 (24 GB) | 2 | 3.67 | 2471 | 8 | verified (12.0 Å) |
| H3 | rf_on_s2 | cluster | 2 NVIDIA RTX A5000 (24 GB) | 2 | 3.67 | 2447 | 8 | verified (12.0 Å) |
| H3 | rf_onmap_noise_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 23.13 | 3376 | 11 | unknown (22.74 Å) |
| H3 | rf_onmap_s1 | cluster | 3 NVIDIA RTX A5000 (24 GB) | 2 | 3.69 | 5446 | 11 | verified (22.74 Å) |
| H3 | rf_onmap_s2 | cluster | 3 NVIDIA RTX A5000 (24 GB) | 2 | 3.64 | 5333 | 11 | verified (22.74 Å) |
| H3 | rf_onmap_s3 | cluster | 3 NVIDIA RTX A5000 (24 GB) | 2 | 3.64 | 5309 | 11 | verified (22.74 Å) |
| H3 | rf_rd_noise_s0 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 16.63 | 1278 | 11 | unknown (12.0 Å) |
| H3 | rf_rd_phase_s0 | cluster | 3 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 5.02 | 1032 | 8 | verified (12.0 Å) |
| H3 | rf_rd_s0 | cluster | 2 NVIDIA RTX A5000 (24 GB) | 2 | 3.64 | 2513 | 8 | verified (12.0 Å) |
| H4 | rf_off_noise_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 14.62 | 709 | 11 | unknown (12.0 Å) |
| H4 | rf_off_phase_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 4.02 | 584 | 9 | verified (12.0 Å) |
| H4 | rf_off_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.13 | 1151 | 9 | verified (12.0 Å) |
| H4 | rf_off_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.13 | 1156 | 9 | verified (12.0 Å) |
| H4 | rf_off_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.13 | 1212 | 9 | verified (12.0 Å) |
| H4 | rf_offmap_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.13 | 2534 | 11 | verified (22.45 Å) |
| H4 | rf_offmap_s2 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.13 | 2403 | 11 | verified (22.45 Å) |
| H4 | rf_offmap_s3 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.13 | 2421 | 11 | verified (22.45 Å) |
| H4 | rf_on_noise_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 14.62 | 2338 | 11 | unknown (12.0 Å) |
| H4 | rf_on_phase_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 4.02 | 687 | 8 | verified (12.0 Å) |
| H4 | rf_on_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.11 | 1319 | 9 | verified (12.0 Å) |
| H4 | rf_on_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.11 | 1195 | 9 | verified (12.0 Å) |
| H4 | rf_on_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.11 | 1209 | 9 | verified (12.0 Å) |
| H4 | rf_onmap_noise_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 22.97 | 2586 | 11 | unknown (22.45 Å) |
| H4 | rf_onmap_s1 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.11 | 2561 | 11 | verified (22.45 Å) |
| H4 | rf_onmap_s2 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.11 | 2434 | 11 | verified (22.45 Å) |
| H4 | rf_onmap_s3 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.11 | 2469 | 11 | verified (22.45 Å) |
| H4 | rf_rd_noise_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 14.62 | 775 | 11 | unknown (12.0 Å) |
| H4 | rf_rd_phase_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 4.02 | 552 | 8 | verified (12.0 Å) |
| H4 | rf_rd_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.11 | 1249 | 9 | verified (12.0 Å) |
| H5 | rf_off_noise_s0 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 10.59 | 76 | 11 | unknown (11.39 Å) |
| H5 | rf_off_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.04 | 84 | 9 | verified (11.39 Å) |
| H5 | rf_off_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 84 | 9 | verified (11.39 Å) |
| H5 | rf_off_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 82 | 9 | verified (11.39 Å) |
| H5 | rf_off_s2 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 84 | 9 | verified (11.39 Å) |
| H5 | rf_offmap_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 105 | 11 | verified (21.43 Å) |
| H5 | rf_offmap_s2 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.05 | 102 | 11 | verified (21.43 Å) |
| H5 | rf_offmap_s3 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 100 | 11 | verified (21.43 Å) |
| H5 | rf_on_noise_best_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 12.86 | 68 | 10 | unknown (11.39 Å) |
| H5 | rf_on_noise_s0 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 15.65 | 81 | 11 | unknown (11.39 Å) |
| H5 | rf_on_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.04 | 99 | 10 | verified (11.39 Å) |
| H5 | rf_on_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 99 | 10 | verified (11.39 Å) |
| H5 | rf_on_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 93 | 10 | verified (11.39 Å) |
| H5 | rf_on_s2 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 93 | 10 | verified (11.39 Å) |
| H5 | rf_onmap_noise_s1 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 45.0 | 106 | 15 | unknown (21.43 Å) |
| H5 | rf_onmap_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 111 | 11 | verified (21.43 Å) |
| H5 | rf_onmap_s2 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.05 | 103 | 11 | verified (21.43 Å) |
| H5 | rf_onmap_s3 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 106 | 11 | verified (21.43 Å) |
| H5 | rf_rd_noise_s0 | cluster | 0 NVIDIA RTX A5000 (24 GB) | 2 | 15.65 | 99 | 11 | unknown (11.39 Å) |
| H5 | rf_rd_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.04 | 120 | 10 | verified (11.39 Å) |
| H5 | rf_rd_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 | 119 | 10 | verified (11.39 Å) |
| E1-sir | rf_off_noise_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 22.25 | 814 | 15 | unknown (19.77 Å) |
| E1-sir | rf_off_phase_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.6 | 654 | 11 | verified (19.77 Å) |
| E1-sir | rf_off_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.55 | 625 | 11 | verified (19.77 Å) |
| E1-sir | rf_on_noise_best_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 22.25 | 730 | 14 | unknown (19.77 Å) |
| E1-sir | rf_on_noise_norescue_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 22.25 | 718 | 15 | unknown (19.77 Å) |
| E1-sir | rf_on_noise_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 22.25 | 862 | 15 | unknown (19.77 Å) |
| E1-sir | rf_on_phase_best_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.55 | 548 | 10 | verified (19.77 Å) |
| E1-sir | rf_on_phase_norescue_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.55 | 470 | 11 | verified (19.77 Å) |
| E1-sir | rf_on_phase_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.55 | 728 | 11 | verified (19.77 Å) |
| E1-sir | rf_on_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.31 | 815 | 11 | verified (19.77 Å) |
| E1-sir | rf_rd_noise_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 22.25 | 856 | 15 | unknown (19.77 Å) |
| E1-sir | rf_rd_phase_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.55 | 681 | 11 | verified (19.77 Å) |
| E1-sir | rf_rd_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.18 | 692 | 11 | verified (19.77 Å) |
| E1-cnga1 | rf_off_noise_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 20.26 | 638 | 15 | unknown (19.73 Å) |
| E1-cnga1 | rf_off_phase_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.28 | 671 | 11 | verified (19.73 Å) |
| E1-cnga1 | rf_off_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 2.86 | 669 | 11 | verified (19.73 Å) |
| E1-cnga1 | rf_on_noise_best_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 20.26 | 565 | 14 | unknown (19.73 Å) |
| E1-cnga1 | rf_on_noise_norescue_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 20.26 | 627 | 15 | unknown (19.73 Å) |
| E1-cnga1 | rf_on_noise_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 20.26 | 702 | 15 | unknown (19.73 Å) |
| E1-cnga1 | rf_on_phase_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.28 | 965 | 11 | verified (19.73 Å) |
| E1-cnga1 | rf_on_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 2.79 | 1066 | 11 | verified (19.73 Å) |
| E1-cnga1 | rf_rd_noise_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 20.26 | 729 | 15 | unknown (19.73 Å) |
| E1-cnga1 | rf_rd_phase_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.28 | 925 | 11 | verified (19.73 Å) |
| E1-cnga1 | rf_rd_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 2.79 | 933 | 11 | verified (19.73 Å) |

#### RELION runs (part B and pure noise, every map scored or measured at the frozen code)

| Case | Run | Host | Card (named in lsf.out) | Seconds | Ended (h) | Last iteration | Exit |
|---|---|---|---|--:|--:|---|--:|
| E1-cnga1 | blush_noise_s1 | workstation | 1 RTX PRO Blackwell (shared), 40 GB cap | 50607 | 51.6 | - | 0 |
| E1-cnga1 | mask_noise_s1 | workstation | 1 RTX PRO Blackwell (shared), 40 GB cap | 16654 | 31.4 | - | 0 |
| E1-cnga1 | plain_noise_s1 | cluster | RTX PRO 4500 Blackwell | 17693 | 32.3 | 012 | 0 |
| E1-sir | blush_noise_s1 | workstation | 1 RTX PRO Blackwell (shared), 40 GB cap | 14764 | 35.6 | - | 0 |
| E1-sir | mask_noise_s1 | workstation | 1 RTX PRO Blackwell (shared), 40 GB cap | 11768 | 26.8 | - | 0 |
| E1-sir | plain_noise_s1 | cluster | RTX PRO 4500 Blackwell | 5311 | 28.9 | 014 | 0 |
| H1 | blush_noise_s1 | cluster | RTX A5000 | 34422 | 160.3 | 024 | 0 |
| H1 | blush_s1 | cluster | RTX PRO 4500 Blackwell | 16868 | 73.8 | 025 | 0 |
| H1 | blush_s2 | cluster | RTX PRO 4500 Blackwell | 16628 | 78.4 | 026 | 0 |
| H1 | blush_s3 | workstation | 1 RTX PRO Blackwell (shared), 40 GB cap | 48525 | 92.8 | - | 0 |
| H1 | mask_noise_s1 | cluster | RTX A5000 | 12085 | 154.1 | 015 | 0 |
| H1 | plain_noise_s1 | cluster | RTX 4500 Ada Generation | 6985 | 153.7 | 014 | 0 |
| H1 | ss_s1 | cluster | RTX PRO 4500 Blackwell | 23332 | 38.8 | 024 | 0 |
| H1 | ss_s2 | cluster | RTX PRO 4500 Blackwell | 22761 | 54.5 | 023 | 0 |
| H1 | ss_s3 | cluster | RTX 4500 Ada Generation | 37085 | 83.6 | 021 | 0 |
| H2 | blush_noise_s1 | cluster | RTX A5000 | 6118 | 155.8 | 019 | 0 |
| H2 | blush_s1 | cluster | RTX A5000 | 8453 | 162.6 | 025 | 0 |
| H2 | blush_s2 | cluster | RTX A5000 | 8096 | 162.6 | 024 | 0 |
| H2 | blush_s3 | cluster | RTX PRO 4500 Blackwell | 5787 | 80.7 | 029 | 0 |
| H2 | mask_noise_s1 | cluster | RTX 4500 Ada Generation | 1485 | 153.1 | 014 | 0 |
| H2 | plain_noise_s1 | cluster | RTX A5000 | 1780 | 153.6 | 014 | 0 |
| H2 | ss_s1 | cluster | RTX PRO 4500 Blackwell | 12148 | 32.3 | 024 | 0 |
| H2 | ss_s2 | cluster | RTX PRO 4500 Blackwell | 13705 | 46.4 | 026 | 0 |
| H2 | ss_s3 | cluster | RTX 4500 Ada Generation | 17270 | 70.6 | 025 | 0 |
| H3 | blush_noise_s1 | cluster | RTX PRO 4500 Blackwell | 21941 | 156.8 | 018 | 0 |
| H3 | blush_s1 | cluster | RTX PRO 4500 Blackwell | 19037 | 162.1 | 027 | 0 |
| H3 | blush_s2 | cluster | RTX 4500 Ada Generation | 24150 | 165.2 | 026 | 0 |
| H3 | blush_s3 | cluster | RTX PRO 4500 Blackwell | 22292 | 86.9 | 030 | 0 |
| H3 | mask_noise_s1 | cluster | RTX PRO 4500 Blackwell | 14547 | 155.1 | 015 | 0 |
| H3 | plain_noise_s1 | cluster | RTX 4500 Ada Generation | 5737 | 153.4 | 013 | 0 |
| H3 | ss_s1 | cluster | RTX PRO 4500 Blackwell | 33555 | 48.1 | 026 | 0 |
| H3 | ss_s2 | cluster | RTX PRO 4500 Blackwell | 34755 | 65.8 | 028 | 0 |
| H3 | ss_s3 | cluster | RTX PRO 4500 Blackwell | 37369 | 87.1 | 029 | 0 |
| H4 | blush_noise_s1 | cluster | RTX 4500 Ada Generation | 9680 | 156.0 | 015 | 0 |
| H4 | blush_s1 | cluster | RTX 4500 Ada Generation | 47728 | 169.7 | 029 | 0 |
| H4 | blush_s2 | cluster | RTX PRO 4500 Blackwell | 21313 | 162.7 | 031 | 0 |
| H4 | blush_s3 | cluster | RTX 4500 Ada Generation | 25426 | 85.9 | 031 | 0 |
| H4 | mask_noise_s1 | cluster | RTX 4500 Ada Generation | 5955 | 152.7 | 015 | 0 |
| H4 | plain_noise_s1 | cluster | RTX A5000 | 3830 | 153.1 | 013 | 0 |
| H4 | ss_s1 | cluster | RTX PRO 4500 Blackwell | 33392 | 41.6 | 033 | 0 |
| H4 | ss_s2 | cluster | RTX A5000 | 56127 | 59.9 | 032 | 0 |
| H4 | ss_s3 | cluster | RTX PRO 4500 Blackwell | 32889 | 81.5 | 032 | 0 |
| H5 | blush_noise_s1 | cluster | RTX PRO 4500 Blackwell | 1118 | 155.4 | 014 | 0 |
| H5 | blush_s1 | cluster | GeForce RTX 2080 Ti | 4794 | 9.5 | 025 | 0 |
| H5 | blush_s2 | workstation | 1 RTX PRO Blackwell (shared), 40 GB cap | 1134 | 72.7 | - | 0 |
| H5 | blush_s3 | cluster | RTX PRO 4500 Blackwell | 2487 | 79.1 | 028 | 0 |
| H5 | mask_noise_s1 | cluster | RTX 4500 Ada Generation | 211 | 153.2 | 014 | 0 |
| H5 | plain_noise_s1 | cluster | RTX 4500 Ada Generation | 112 | 153.3 | 015 | 0 |
| H5 | ss_s1 | cluster | GeForce RTX 2080 Ti | 6174 | 8.1 | 015 | 0 |
| H5 | ss_s2 | cluster | RTX PRO 4500 Blackwell | 3716 | 42.6 | 013 | 0 |
| H5 | ss_s3 | cluster | RTX 4500 Ada Generation | 5494 | 65.6 | 018 | 0 |

Workstation runs: one RTX PRO Blackwell shared by the followers and Blush, 40 GB host cap (run notes); their
iteration files were not kept there, so "-". Build: RELION 5.0.1-commit-f6d3ad everywhere; SIDESPLITTER 4978ea3.

### Diagnosis of the E1 pure-noise readings (descriptive, after the runs)

Added after every run above had finished. Nothing here changes a registered reading: E1-sir and E1-cnga1 fail A2
on every arm as the tables above say. The question is why the pure-noise runs report 22.25 Å (E1-sir) and
20.26 Å (E1-cnga1) when the start is 30 Å. Three explanations are tested:

- (M) The measurement mask produces the excess.
- (E) The start map carries content past its nominal shell.
- (H) The two half maps share content that does not come from the particles.

Only maps that already exist were measured; no refinement was run.

**Method.**
- Code: the frozen c354d7f1, copied by `git archive`, run on CPU (`CELERIS_DEVICE=cpu`, 8 threads).
- Scripts: `scripts/refine_controls_noisediag/`. The committed files are byte-identical to the copies that ran.

  | Script | SHA-256 |
  |---|---|
  | `noisediag.py` | 4555cb54d58af33ccc8d1458f2f3d37f00a610cf19541c3a6da2fb5e11fe3da8 |
  | `noisediag_ku.py` | bd5e4c8f13b675e1de567e023d688032f897fd7cff5c536bdda469b3be696b66 |
  | `noisediag_imprint.py` | 303c8724f3d102d02a52cd1fa6d49bfc90475f0ee0ff2b9994921555cc193071 |
  | `noisediag_radial.py` | 095550997907a1db16ca41afedf40a3fafd8e0781aa1d979d072212bb8769847 |

- LSF, `normal` queue, CPU only:

  | Pass | Jobs | Host |
  |---|---|---|
  | first pass | 88204, 88205 | cluster |
  | null past k_u | 88206, 88207 | cluster |
  | imprint | 88208, 88209 | cluster |
  | radial | 88213, 88214 | cluster |

- Outputs: the JSON files beside the scripts.
- Geometry:

  | Set | Box | Pixel (Å) | box_a (Å) | k_s = round(box_a / 30) |
  |---|--:|--:|--:|--:|
  | E1-sir | 320 | 0.765 | 244.8 | 8 |
  | E1-cnga1 | 288 | 0.844 | 243.1 | 8 |

  On E1-sir, shells 9 - 12 are 27.2 / 24.5 / 22.25 / 20.4 Å; on E1-cnga1 they are 27.0 / 24.3 / 22.1 / 20.26 Å.
- Masks:

  | Mask | Volume share, E1-sir | Volume share, E1-cnga1 |
  |---|--:|--:|
  | none | - | - |
  | "sphere": soft, radius 1.1 x the particle radius (93.5 Å on E1-sir, 104.5 Å on E1-cnga1), 3 px edge | 0.242 | 0.345 |
  | "fixed": the record's fixed mask | 0.037 | 0.142 |

- Null curves randomise each half's phases independently past a shell (amplitudes kept, 4 draws). The corrected
  curve is (raw - null) / (1 - null) past that shell. Two shells were used:
  - k_s, the start's shell;
  - k_u, the last shell where the run's unmasked half-map FSC is >= 0.143.
- "Package" = `abinitio.corrected_masked_fsc(h1, h2, sphere, k_r = k_s)` at c354d7f1, which includes its leakage
  correction.
- Crossings follow the record's rule: the last shell >= the threshold before the first shell below it.
- Every number below is the `rf_on_noise_s1` run unless a row names another run.

#### (E) The start map

| Set | Start power per shell, relative to the strongest (shells 7 / 8 / 9 / 10) | FSC(start, structure), unmasked (shells 8 / 9 / 10) |
|---|---|---|
| E1-sir | 7.9e-3 / 3.0e-3 / 1.4e-7 / 6.7e-18 | 0.926 / 0.356 / -0.115 |
| E1-cnga1 | 1.1e-3 / 2.2e-4 / 1.7e-9 / 2.2e-18 | 0.902 / 0.277 / -0.099 |

The start holds nothing at shell 10 or beyond, and only 1e-7 - 1e-9 of the power at shell 9. **(E) is ruled out.**

#### (M) The masks: the A2 structure curve (window k_s + 3 .. k_s + 12, mean / max)

| Curve | Mask | E1-sir | E1-cnga1 |
|---|---|---|---|
| FSC(half-map average, structure) | none | 0.003 / 0.030 | -0.001 / 0.054 |
| same | sphere | 0.005 / 0.048 | 0.014 / 0.118 |
| same, registered (b) | fixed | 0.131 / 0.686 | 0.050 / 0.180 |
| same, average randomised past k_s (null, mean of 4) | fixed | 0.110 / 0.638 | 0.045 / 0.149 |
| same, corrected by that null | fixed | 0.042 / 0.155 | 0.006 / 0.061 |
| same, package-corrected | sphere | -0.018 / 0.026 | -0.012 / 0.098 |
| control: the start map itself vs the structure | fixed | -0.017 / 0.641 | 0.015 / 0.242 |
| control: Gaussian noise vs the structure (max over 4 draws) | fixed | 0.058 / 0.126 | 0.049 / 0.075 |
| control: Gaussian noise vs the structure (max over 4 draws) | none | 0.018 / 0.041 | 0.024 / 0.039 |

The other four E1 Celeris arms differ from `on` by at most 0.03 in every cell. Without a mask, or in the sphere, the
average does not correlate with the structure past k_s + 2. In the fixed mask, the start map alone reaches the same
maximum as the runs (0.64 vs 0.69 on E1-sir; 0.24 vs 0.18 on E1-cnga1). The fixed mask is shaped like the structure,
and it carries the 30 Å content into the window.

The fixed-mask null of the half-map FSC is 0.86 - 0.95 at shells 9 - 13 on E1-sir and 0.63 - 0.88 on E1-cnga1. In
the sphere it is 0.12 - 0.45, and with no mask it is within ±0.04. Tight-mask curves on these maps therefore cannot be
read without a null.

**(M) explains the A2 (b) structure-curve failure: the fixed mask produces it. (M) does not explain the reported
resolution.** At the end, each run's corrected masked FSC fell back to the unmasked FSC (run log: "mask too tight for
the mask correction ... came back as the unmasked FSC"). So the reported 22.25 / 20.26 Å is the unmasked half-map
crossing.

#### (H) Half map against half map

0.143 crossings in Å. "+ku" = corrected by the null past k_u; "+ks" = corrected by the null past k_s.

| Set | Run | Reported | Unmasked (0.5) | Unmasked | Sphere raw | Sphere +ks | Sphere +ku | Sphere package | Fixed raw | Fixed +ku |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| E1-sir | on | 22.25 | 24.48 | 22.25 | 9.42 | 11.66 | 22.25 | 22.25 | 7.20 | 22.25 |
| E1-sir | off | 22.25 | 24.48 | 22.25 | 9.42 | 11.66 | 22.25 | 22.25 | 7.20 | 22.25 |
| E1-sir | rd | 22.25 | 24.48 | 22.25 | 11.13 | 13.60 | 22.25 | 22.25 | 6.99 | 22.25 |
| E1-sir | on_best | 22.25 | 24.48 | 22.25 | 9.79 | 11.66 | 22.25 | 22.25 | 7.42 | 22.25 |
| E1-sir | on_norescue | 22.25 | 24.48 | 22.25 | 9.42 | 12.88 | 22.25 | 22.25 | 7.20 | 22.25 |
| E1-cnga1 | on | 20.26 | 24.31 | 20.26 | 8.38 | 12.79 | 20.26 | 20.26 | 6.94 | 20.26 |
| E1-cnga1 | off | 20.26 | 24.31 | 20.26 | 8.38 | 12.79 | 20.26 | 20.26 | 6.94 | 20.26 |
| E1-cnga1 | rd | 20.26 | 22.10 | 20.26 | 8.10 | 15.19 | 20.26 | 20.26 | 7.15 | 20.26 |
| E1-cnga1 | on_best | 20.26 | 24.31 | 20.26 | 8.38 | 12.79 | 20.26 | 20.26 | 6.94 | 20.26 |
| E1-cnga1 | on_norescue | 20.26 | 24.31 | 20.26 | 8.38 | 12.79 | 20.26 | 20.26 | 6.94 | 20.26 |

k_u is shell 11 on every E1-sir run and shell 12 on every E1-cnga1 run. Past k_u, the corrected curves (mean over
shells k_u + 1 .. k_u + 10) are:

| Set | Sphere | Fixed |
|---|--:|--:|
| E1-sir | -0.07 to -0.09 | -0.23 to -0.37 |
| E1-cnga1 | -0.09 to -0.15 | -0.09 to -0.15 |

The maximum past k_u is <= 0.04 in every case. Neither mask adds anything beyond the unmasked band.

The sphere's "+ks" values (11.7 - 15.2 Å) are the shared shells 9 - k_u spreading through the mask into higher
shells. That is why the null has to start at k_u.

Unrandomised controls (`rf_on_s1`) show the same procedure on real signal:

| Set | Unmasked | Sphere +ku | Fixed +ku |
|---|--:|--:|--:|
| E1-sir | 3.71 | 3.55 | 3.35 |
| E1-cnga1 | 2.93 | 2.89 | 2.79 |

Unmasked half-map FSC at the end of the run (shells 8 / 9 / 10 / 11 / 12 / 13; the null is within ±0.04):

| Set | Run | FSC |
|---|---|---|
| E1-sir | on | 0.90 / 0.70 / 0.58 / 0.38 / 0.06 / 0.02 |
| E1-sir | rd | 0.92 / 0.79 / 0.68 / 0.26 / 0.02 / 0.04 |
| E1-cnga1 | on | 0.97 / 0.86 / 0.62 / 0.41 / 0.19 / 0.04 |
| E1-cnga1 | rd | 0.97 / 0.88 / 0.71 / 0.51 / 0.18 / 0.05 |

The halves share content 3 shells past k_s on E1-sir and 4 shells past it on E1-cnga1. That content ends at the
record's declared shared band. The half-set record has status "unknown", reason `fsc_in_shared_band`, with the band at
19.8 / 19.7 Å = shell 12.4 = `align_limit_a(30 Å)`, labelled "both halves started from one map".

Per iteration, the job's own half-map FSC (`fsc_history`) and the alignment band from the run log:

| Set | Iteration | Align (Å) | FSC at shells 9 / 10 / 11 / 12 |
|---|--:|--:|---|
| E1-sir | 1 | 30.00 | 0.85 / 0.28 / 0.06 / 0.01 |
| E1-sir | 2 | 22.25 | 0.83 / 0.53 / 0.13 / -0.05 |
| E1-sir | 5 | 20.40 | 0.78 / 0.58 / 0.23 / -0.13 |
| E1-sir | 15 | 20.40 | 0.71 / 0.58 / 0.36 / -0.06 |
| E1-cnga1 | 1 | 30.00 | 0.95 / 0.74 / 0.21 / 0.00 |
| E1-cnga1 | 2 | 20.26 | 0.94 / 0.61 / 0.32 / 0.14 |
| E1-cnga1 | 5 | 20.26 | 0.91 / 0.46 / 0.22 / -0.04 |
| E1-cnga1 | 15 | 20.26 | 0.86 / 0.62 / 0.38 / 0.07 |

- Most of the shared content is already present after iteration 1. In that iteration both halves aligned against the
  same start, which has no power at shell 10. Shell 11 then grows over the run.
- The alignment references share more than their masked half maps (`ref_shared`, logged only:
  `REF_SHARE_APPLIED` is False) up to:

  | Set | Iterations | Up to |
  |---|---|---|
  | E1-sir | 1 - 3 | shell 15 (16.3 Å) |
  | E1-sir | 4 - 14 | shell 16 (15.3 Å) |
  | E1-cnga1 | every iteration | shell 16 |

What the shared content is not. Each row gives FSC values at shells 9 / 10 / 11, unless it says otherwise:

| Test | E1-sir | E1-cnga1 |
|---|---|---|
| FSC(half-map average, structure), unmasked | 0.32 / -0.03 / -0.04 | 0.40 / 0.11 / -0.04 |
| FSC(half-map average, C); C = start x run's own mask, then the reference Gaussian at shell 16.8 | 0.26 / -0.08 / -0.03 | 0.40 / 0.07 / -0.03 |
| (same C) FSC(C, structure): a masked low-pass correlates with the structure | 0.80 / 0.65 / 0.64 | 0.55 / 0.33 / 0.22 |
| imprint, run's mask: FSC(half 1, L2), L2 = half 2 cut at k_s x run's mask, then the Gaussian at 16.8 | 0.25 / -0.05 / -0.07 | 0.44 / 0.02 / -0.05 |
| imprint, sphere instead of the run's mask | 0.40 / 0.30 / 0.03 | 0.60 / 0.04 / -0.19 |
| imprint, no mask | 0.03 / -0.01 / 0.03 | -0.12 / -0.03 / 0.01 |
| spherical average of each half (radial profile): share of the shell power at 9 / 10 / 11 / 12 | <= 0.002 | <= 0.002, 0.034 at 12 |
| halves without their spherical average: FSC at 9 / 10 / 11 / 12 | 0.70 / 0.58 / 0.38 / 0.06 (= the full maps) | 0.86 / 0.62 / 0.41 / 0.17 |

- The shared content past k_s is not the structure.
- It is not the masked start.
- It is not a one-step linear imprint of the common low-resolution map through the run's mask or the sphere. The
  imprint explains shell 9, and part of shell 10 with the sphere on E1-sir, but not shells 10 - 12.
- It is not spherically symmetric.

The `rd` arm and the other four arms read alike.

Other programs on the same stacks (seed 1):

| Program | Run | Unmasked crossing (Å), E1-sir | Unmasked crossing (Å), E1-cnga1 |
|---|---|--:|--:|
| cryoSPARC | NU | 20.4 | 20.26 |
| cryoSPARC | homogeneous | 20.4 | 20.26 |
| RELION | without a mask | 15.3 | 10.57 |
| RELION | with a mask | 8.44 | 7.6 |
| RELION | Blush | 9.07 | 5.17 |

The cryoSPARC runs share content to the same shell as Celeris (k_u = 12). Past it, their sphere curves corrected by the
null past k_u have means of -0.40 to 0.04.

The RELION runs share content further out, and RELION with a mask and RELION Blush correlate with the structure past
k_s:
- unmasked structure window, mean: 0.31 / 0.29 on E1-sir, 0.11 / 0.14 on E1-cnga1;
- maximum: 0.59 / 0.49 on E1-sir, 0.20 / 0.27 on E1-cnga1;
- fixed-mask corrected maximum: 0.37 / 0.25 on E1-sir, 0.14 / 0.23 on E1-cnga1.

The H map starts (`rf_onmap_noise_s1`, 30 Å) behave the same way:

| Set | k_s | Unmasked crossing (shell, Å) | Shared band (Å, shell) | Unmasked 0.5 (Å) |
|---|--:|---|---|--:|
| H1 | 12 | 17, 20.59 | 21.32, 16.4 | 25.01 |
| H2 | 11 | 13, 24.52 | 20.94 | 28.97 |
| H3 | 18 | 23, 23.13 | 22.74, 23.4 | 28.00 |
| H4 | 16 | 21, 22.97 | 22.45, 21.5 | 25.39 |
| H5 | - | 8, 45.0 | - | 72.00 |

On H1, H3 and H4 the crossing lies within a shell of the declared shared band.

#### Reading

- **(E) The start's edge: ruled out.** The start has no power past shell 9, yet the halves agree at shells 10 - 12.
- **(M) The mask: supported for A2 (b), not for the reported number.** The fixed mask alone produces the
  structure-curve excess. The start map gives the same maximum through it, and the curve falls to <= 0.06 mean /
  0.16 max once corrected by the null past k_s. The reported resolution is the unmasked crossing (the fallback), and
  no mask adds anything past k_u.
- **(H) Shared content between the halves: supported.**
  - Without a mask, the halves agree to 3 - 4 shells past the start's shell, up to the declared shared band
    (`align_limit_a(30 Å)` = shell 12.4).
  - That content is neither the structure nor the masked start, and it is not spherically symmetric.
  - Most of it appears in iteration 1, when both halves aligned against the one start. It grows by about one shell
    over the run while the references keep agreeing past their half maps up to shell 15 - 16.
  - cryoSPARC on the same stacks gives the same crossing.
  - The half-set record already labels the band: status "unknown", `fsc_in_shared_band`.
- **Open.** How a common start with no power past shell 9 makes both halves agree at shells 10 - 12. The candidates
  measured on maps fail: a linear mask imprint (run's mask, sphere) and a spherical component. What remains is
  non-linear:
  - the pose selection against the common start (iteration 1);
  - the feedback through references that carry the alignment band to shell ~16 (later iterations);
  - the real-space operations inside the refinement (image window, 3D sphere, dynamic mask) acting through that
    selection.

  Maps alone cannot separate these.

#### Proposed refinement arms (written before they were run; one change each from `on`, E1-sir and E1-cnga1 pure noise, seed 1; results in the next subsection)

1. **A different start per half.** Half 2 starts from the same start turned by a fixed rotation (90° about x); half 1
   is unchanged.
   - If the common start is the source (through iteration 1 or the feedback), the unmasked half-map FSC at shells
     10 - 12 falls to the null (|FSC| <= 0.05), the low-resolution FSC falls too, and the reported resolution is
     coarser than the A2 (a) limit (24.5 / 24.3 Å).
   - If the source is something common to both halves that does not depend on the start (the processing of the
     images), shells 10 - 12 keep about 0.6 / 0.4 / 0.1 and the report stays at 20 - 22 Å.
2. **Alignment band held at the start's shell.** The alignment limit stays at 30 Å (shell 8) in every iteration,
   instead of `1.15 k + 3` and the later 20.4 / 20.26 Å.
   - If the sharing beyond iteration 1 is fed by references that carry shells 9 - 16, the final FSC stays at
     iteration 1's: shells 10 / 11 at 0.28 / 0.06 on E1-sir and 0.74 / 0.21 on E1-cnga1; crossings about shell 10 /
     11.
   - If iteration 1's selection alone makes it, the result is the same as the shared content at iteration 1, and
     arm 1 decides.
   - If the band does not matter, the result is unchanged (22.25 / 20.26 Å).
3. **No real-space mask on the references** (`mask` none; everything else as `on`).
   - If the run's masks act through the pose selection, the shared content past shell 9 falls, and the crossing
     moves towards shell 10.
   - If the common start acts on its own, there is no change (22.25 / 20.26 Å, FSC at shells 10 / 11 as above).
   - The structure curve in the fixed mask stays high in either case, since (M) is a property of that mask.

#### The three arms, run (descriptive, after the diagnosis)

The arms are the three proposed above, run on E1-sir and E1-cnga1 pure noise, seed 1, one change each from `on`.
Nothing in them changes a registered reading.

**Code.**
- Arm 3 needs no code change: it is the setting `mask` "none".
- Arms 1 and 2 have no setting in c354d7f1, so they ran on the scratch branch `research/noise-arms-c354` (8b8cc97b),
  which is c354d7f1 plus two research switches. Both switches are off unless their environment variable is set.
  - `CELERIS_RESEARCH_HALF2_TURN=x90` (arm 1). In a start from a map alone, half set 2 starts from the start map
    turned 90° about the box's x axis, through voxel n // 2. That turn maps voxels onto voxels. Half set 2 is searched
    against the turned map alone, and its own scaled map is that half's start (`init = (start, turned start)`).
    Half 1 keeps the ordinary search. The start's solvent mask is made from the mean of the two starts; the `on` runs
    make it from the start itself.
  - `CELERIS_RESEARCH_ALIGN_CAP_A=30` (arm 2). `refine_particles` never sets the alignment band (`k_al`) finer than
    30 Å. That band covers both the references' low-pass and the E-step's shells. It is capped at shell 8.16 on
    E1-sir and 8.10 on E1-cnga1, in every iteration, including iteration 1 (`on` aligned iteration 1 to shell
    12.4). There is no Refine3D setting that caps the alignment at a fixed resolution:
    - `align_res_factor` scales the band;
    - `max_res_a` cuts the whole working box, and would leave nothing past 30 Å to measure.

  The code copy on the cluster was the frozen copy with these two files replaced.

**Runs.**
- LSF 88217 (E1-sir) and 88218 (E1-cnga1), queue `cryosparc`, one cluster node, one RTX 4500 Ada
  (24 GB) each.
- Pad as the `rf_*` runs. Each ran the three arms in turn through `rf/rf_stream_arms.sh`, which is `rf_stream.sh`
  with that code copy and a step's leading `VAR=value` words exported for that step.
- Harness steps:
  - `refine ... --arm on --cond noise --seed 1 --tag half2turn`, with `CELERIS_RESEARCH_HALF2_TURN=x90`;
  - `... --tag aligncap30`, with `CELERIS_RESEARCH_ALIGN_CAP_A=30`;
  - `... --extra {"mask":"none"} --tag masknone`;
  - then `measure`.
- Labels `rf_on_noise_<tag>_s1`, jobs 019 / 020 / 021 in each set's `prj_noise`. All six ran ok at the first attempt,
  in 629 - 860 s.
- Measured as the diagnosis by `noisediag_arms.py` (SHA-256 27c176ec4bd3f428...), LSF 88225 / 88226 (`normal`, CPU,
  one cluster node), with the same masks, nulls and crossing rule.

**Checks.**
- Arm 1:
  - The run logs say "research arm: half set 2 (49,943 / 49,968 particles) starts from the start map turned 90 deg
    about x and was searched against it alone".
  - FSC(start, turned start) at shells 1 - 9 is 0.95 / 0.61 / -0.09 / -0.26 / -0.07 / 0.12 / 0.19 / 0.20 / 0.01
    (E1-sir) and 0.97 / 0.67 / 0.12 / 0.37 / 0.03 / -0.24 / -0.43 / -0.21 / -0.15 (E1-cnga1).
  - The logs then say "each half set starts from its own map". The summary key `start` is "research: half 2 from
    the start turned x90".
  - At the end, each half follows its own start. FSC at shells 2 / 3 on E1-sir:

    | Half | Against the start | Against the turned start |
    |---|---|---|
    | half 1 | 0.44 / 0.30 | 0.08 / 0.10 |
    | half 2 | 0.08 / 0.03 | 0.41 / 0.26 |
- Arm 2: the log has "research arm: alignment band capped at 30 A (shell 8.16)" for every iteration 1 - 15, and 8.10
  on E1-cnga1.
- Arm 3: `mask` none; the run reports in a solvent mask made after the run, as that setting does.

**Results.** Unmasked half-map FSC; the null with no mask is within ±0.04. "Iteration 1" is the job's own
per-iteration curve (`fsc_history`).

| Set | Run | Reported (Å) | Unmasked 0.143 (Å) | Final FSC, shells 8 / 9 / 10 / 11 / 12 / 13 | Iteration 1, shells 9 / 10 / 11 |
|---|---|--:|--:|---|---|
| E1-sir | `on` (above) | 22.25 | 22.25 | 0.90 / 0.70 / 0.58 / 0.38 / 0.06 / 0.02 | 0.85 / 0.28 / 0.06 |
| E1-sir | half 2 turned | 244.8 | 81.6 | -0.04 / -0.04 / 0.01 / 0.02 / -0.05 / -0.04 | 0.05 / -0.00 / -0.00 |
| E1-sir | align capped 30 Å | 24.48 | 24.48 | 0.86 / 0.70 / 0.18 / 0.06 / 0.04 / 0.03 | 0.74 / 0.07 / 0.03 |
| E1-sir | mask none | 22.25 | 22.25 | 0.90 / 0.71 / 0.58 / 0.39 / 0.07 / 0.02 | 0.85 / 0.28 / 0.06 |
| E1-cnga1 | `on` (above) | 20.26 | 20.26 | 0.97 / 0.86 / 0.62 / 0.41 / 0.19 / 0.04 | 0.95 / 0.74 / 0.21 |
| E1-cnga1 | half 2 turned | 121.5 | 243.1 | -0.10 / -0.13 / -0.15 / -0.12 / -0.10 / -0.08 | -0.05 / 0.07 / 0.14 |
| E1-cnga1 | align capped 30 Å | 20.26 | 20.26 | 0.97 / 0.87 / 0.40 / 0.42 / 0.17 / 0.05 | 0.92 / 0.19 / 0.01 |
| E1-cnga1 | mask none | 20.26 | 20.26 | 0.97 / 0.86 / 0.62 / 0.41 / 0.19 / 0.06 | 0.96 / 0.74 / 0.21 |

Notes on the half-2-turned rows:
- Its unmasked FSC is low at every shell: shells 1 - 3 are 0.36 / 0.32 / 0.20 on E1-sir, and 0.15 / -0.11 / -0.22 on
  E1-cnga1.
- On E1-cnga1 the FSC is negative from shell 2 to 13 (-0.08 to -0.22). C4 is imposed on both halves in the start's
  frame, and half 2 started with that frame's axis turned 90°. The record does not explain the negative sign.

Null-corrected crossings, 0.143 (Å). Corrected by the null past k_u, every arm gives the unmasked crossing in both
masks:

| Set | Run | k_u | Sphere +ks | Sphere +ku | Sphere package | Fixed +ku | Mean / max past k_u, sphere | Mean / max past k_u, fixed |
|---|---|--:|--:|--:|--:|--:|---|---|
| E1-sir | half 2 turned | 3 | 81.6 | 81.6 | 81.6 | 81.6 | -0.003 / 0.010 | -0.010 / 0.009 |
| E1-sir | align capped | 10 | 24.48 | 24.48 | 24.48 | 24.48 | -0.094 / -0.041 | -0.373 / -0.105 |
| E1-sir | mask none | 11 | 11.66 | 22.25 | 22.25 | 22.25 | -0.083 / -0.030 | -0.301 / -0.046 |
| E1-cnga1 | half 2 turned | 1 | 243.1 | 243.1 | 243.1 | 243.1 | -0.008 / 0.051 | -0.117 / -0.039 |
| E1-cnga1 | align capped | 12 | 24.31 | 20.26 | 20.26 | 20.26 | -0.174 / -0.097 | -0.310 / -0.145 |
| E1-cnga1 | mask none | 12 | 12.79 | 20.26 | 20.26 | 20.26 | -0.119 / -0.009 | -0.129 / -0.016 |

A2 structure curve in the fixed mask (window k_s + 3 .. k_s + 12, raw mean / max; null-corrected mean / max):

| Set | Half 2 turned | Align capped | Mask none |
|---|---|---|---|
| E1-sir | -0.076 / 0.124; -0.003 / 0.020 | 0.067 / 0.557; 0.006 / 0.022 | 0.130 / 0.686; 0.041 / 0.155 |
| E1-cnga1 | 0.018 / 0.148; -0.003 / 0.014 | 0.051 / 0.183; 0.001 / 0.016 | 0.050 / 0.181; 0.006 / 0.063 |

**Against the predictions.**

1. **Half 2 from a turned start: the sharing is gone.** Under "the common start is the source" the prediction was
   that shells 10 - 12 fall to the null and the report is coarser than the A2 (a) limit. What was measured:
   - shells 8 - 13 read -0.05 to 0.02 on E1-sir and -0.15 to -0.08 on E1-cnga1;
   - the reports are 244.8 / 121.5 Å;
   - no shell past k_s exceeds the null in either mask.

   **This supports H with the common start as its source.** The masks were present in this run too: a solvent mask
   from the mean of the two starts, the same for both halves, and the 3D sphere. They did not make the halves agree.
2. **Alignment held at 30 Å: partial.**
   - On E1-sir the shared band shrinks by one shell. Shell 10 falls from 0.58 to 0.18 and shell 11 from 0.38 to
     0.06, and the report moves from 22.25 to 24.48 Å, the A2 (a) limit shell k_s + 2. That is about iteration 1's
     level, as predicted for "feedback through references that carry shells 9 - 16".
   - On E1-cnga1 the report stays at 20.26 Å. Shell 10 falls from 0.62 to 0.40; shells 11 / 12 stay at 0.42 / 0.17.
     Iteration 1 there reads only 0.19 at shell 10, against 0.74 for `on`, whose iteration 1 aligned to shell 12.4.
     The sharing then grows past the alignment band over the iterations, while the references hold nothing past
     shell 8.1.

   So feedback through the band contributes, wholly on E1-sir. It is not the only route: on the C4 set, content
   shared 2 - 4 shells past the alignment band forms from references that share shells <= 8 only.
3. **mask none: no change.** 22.25 / 20.26 Å, with the final FSC within 0.01 of `on` at every shell 8 - 13. **The
   refinement's solvent mask is ruled out as the source.** The fixed-mask structure curve stays as in `on` (0.686 /
   0.181 max), as predicted, since (M) is a property of the measurement mask.

**Reading.**
- The E1 pure-noise readings come from the two halves starting from one map.
- The halves share content 2 - 4 shells past the start's shell k_s. Feedback through an alignment band wider than
  k_s carries that content further out (one shell on E1-sir).
- That content ends inside the band the half-set record already declares, `align_limit_a(30 Å)` = shell 12.4. The
  record's status "unknown" (`fsc_in_shared_band`) describes these runs correctly.
- Still open: how content forms past the alignment band from references that share only the shells below it
  (E1-cnga1, capped arm). The candidates left are the real-space operations on the images and maps outside the
  solvent mask (image window, 3D sphere, C4 symmetrisation) acting through the pose selection.

### Observation: GPU and padding of each Celeris run (code path, first runs)

Read from each job's own log (its GPUs line; "pad 1, gridding-corrected ... to fit the GPU" when Refine3D fell back
from pad 2). The cluster's queue gave the runs whatever card was free, so the code path differs between runs of one
set: 18 runs ran at pad 1 - E1-sir's three pure-noise runs and H3's three phase-randomised runs on 11 GB RTX 2080 Ti,
H4's original-data runs on RTX 2080 Ti, H4's phase-randomised runs on a 24 GB TITAN RTX (box 360). Every other run
ran at pad 2. This is a fact about the runs, not a change of protocol.

Diagnosis by a separate analysis of the existing pure-noise half maps (observation, not an amendment): on E1-sir
the A2 failure depends on that code path - at pad 1 the gridding-corrected references turn the halves' common start
band into shared content (10.64 A, half-set record "verified"), while the same images at pad 2 on a large card give
22.25 A ("unknown"); on E1-cnga1 (pad 2) the early alignment band comes from an uncorrected sphere-masked FSC. Fixes
for both are being validated on separate branches. A re-run of A2 on fixed code would be a new arm, registered as an
amendment when those fixes are merged.

| Case | Label | Host | GPU (job log) | pad | Reported (A) |
|---|---|---|---|--:|--:|
| E1-cnga1 | rc_off_noise_s1 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 2 | 8.1 |
| E1-cnga1 | rc_off_phase_s1 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.28 |
| E1-cnga1 | rc_off_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 2.83 |
| E1-cnga1 | rc_on_noise_s1 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 2 | 9.72 |
| E1-cnga1 | rc_on_phase_s1 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.28 |
| E1-cnga1 | rc_on_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 2.79 |
| E1-cnga1 | rc_rd_noise_s1 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 2 | 9.35 |
| E1-cnga1 | rc_rd_phase_s1 | cluster | 2 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.28 |
| E1-cnga1 | rc_rd_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 2.79 |
| E1-sir | rc_off_noise_s1 | cluster | 3 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 13.6 |
| E1-sir | rc_off_phase_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.6 |
| E1-sir | rc_off_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.6 |
| E1-sir | rc_on_noise_s1 | cluster | 3 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 10.64 |
| E1-sir | rc_on_phase_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.55 |
| E1-sir | rc_on_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.31 |
| E1-sir | rc_rd_noise_s1 | cluster | 3 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 15.3 |
| E1-sir | rc_rd_phase_s1 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.55 |
| E1-sir | rc_rd_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.18 |
| H1 | rc_off_noise_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 9.46 |
| H1 | rc_off_phase_s0 | cluster | 3 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.89 |
| H1 | rc_off_s0 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 3.02 |
| H1 | rc_off_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 3.04 |
| H1 | rc_offmap_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 3.04 |
| H1 | rc_offmap_s2 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 3.07 |
| H1 | rc_on_noise_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 7.96 |
| H1 | rc_on_phase_s0 | cluster | 3 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.89 |
| H1 | rc_on_s0 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 2.8 |
| H1 | rc_on_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 2.8 |
| H1 | rc_on_s2 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 2.78 |
| H1 | rc_onmap_s1 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 2.8 |
| H1 | rc_onmap_s2 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 2.78 |
| H1 | rc_rd_noise_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 8.34 |
| H1 | rc_rd_phase_s0 | cluster | 3 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 3.89 |
| H1 | rc_rd_s0 | cluster | 1 NVIDIA RTX A5000 (24 GB) | 2 | 2.8 |
| H2 | rc_off_noise_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 12.26 |
| H2 | rc_off_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 5.06 |
| H2 | rc_off_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.03 |
| H2 | rc_off_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.98 |
| H2 | rc_off_s2 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.03 |
| H2 | rc_offmap_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.03 |
| H2 | rc_offmap_s2 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 4.09 |
| H2 | rc_offmap_s3 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.98 |
| H2 | rc_on_noise_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 10.99 |
| H2 | rc_on_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 5.06 |
| H2 | rc_on_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 |
| H2 | rc_on_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 |
| H2 | rc_on_s2 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 |
| H2 | rc_onmap_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 |
| H2 | rc_onmap_s2 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.39 |
| H2 | rc_onmap_s3 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.43 |
| H2 | rc_rd_noise_s0 | cluster | 1 NVIDIA RTX PRO 4500 Blackwell (32 GB) | 2 | 11.38 |
| H2 | rc_rd_phase_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 5.06 |
| H2 | rc_rd_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.32 |
| H3 | rc_off_noise_s0 | cluster | 0 NVIDIA GeForce RTX 2080 Ti (11 GB) | 2 | 14.78 |
| H3 | rc_off_phase_s0 | cluster | 3 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 4.97 |
| H3 | rc_off_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.88 |
| H3 | rc_off_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.88 |
| H3 | rc_offmap_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.88 |
| H3 | rc_offmap_s2 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.86 |
| H3 | rc_on_noise_s0 | cluster | 0 NVIDIA GeForce RTX 2080 Ti (11 GB) | 2 | 13.3 |
| H3 | rc_on_phase_s0 | cluster | 3 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 5.07 |
| H3 | rc_on_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.67 |
| H3 | rc_on_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.67 |
| H3 | rc_onmap_s1 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.69 |
| H3 | rc_onmap_s2 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.64 |
| H3 | rc_rd_noise_s0 | cluster | 0 NVIDIA GeForce RTX 2080 Ti (11 GB) | 2 | 15.2 |
| H3 | rc_rd_phase_s0 | cluster | 3 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 5.02 |
| H3 | rc_rd_s0 | cluster | 1 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.64 |
| H4 | rc_off_noise_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 13.78 |
| H4 | rc_off_phase_s0 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 1 | 3.99 |
| H4 | rc_off_s0 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.13 |
| H4 | rc_off_s1 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.15 |
| H4 | rc_offmap_s1 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.13 |
| H4 | rc_offmap_s2 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.15 |
| H4 | rc_on_noise_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 14.62 |
| H4 | rc_on_phase_s0 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 1 | 4.02 |
| H4 | rc_on_s0 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.11 |
| H4 | rc_on_s1 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.11 |
| H4 | rc_onmap_s1 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.11 |
| H4 | rc_onmap_s2 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.11 |
| H4 | rc_rd_noise_s0 | cluster | 3 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 14.62 |
| H4 | rc_rd_phase_s0 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 1 | 4.02 |
| H4 | rc_rd_s0 | cluster | 2 NVIDIA GeForce RTX 2080 Ti (11 GB) | 1 | 3.11 |
| H5 | rc_off_noise_s0 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 11.61 |
| H5 | rc_off_phase_s0 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 2 | 4.04 |
| H5 | rc_off_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_off_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_off_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_offmap_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_offmap_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.05 |
| H5 | rc_offmap_s3 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_on_noise_s0 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 15.65 |
| H5 | rc_on_phase_s0 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 2 | 4.04 |
| H5 | rc_on_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_on_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_on_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_onmap_s1 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_onmap_s2 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.05 |
| H5 | rc_onmap_s3 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |
| H5 | rc_rd_noise_s0 | cluster | 0 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 8.78 |
| H5 | rc_rd_phase_s0 | cluster | 1 NVIDIA TITAN RTX (24 GB) | 2 | 4.04 |
| H5 | rc_rd_s0 | cluster | 2 NVIDIA RTX 4500 Ada Generation (24 GB) | 2 | 3.08 |

### Observation: other programs on the E1 pure-noise stacks (amendment 5, seed 1)

The same pure-noise images and 30 Å start as Celeris's A2 runs. Own = the program's own reported resolution
(cryoSPARC: the gold-standard FSC resolution of its last iteration; RELION: the final run_model.star);
Celeris = corrected masked FSC 0.143 in the set's fixed mask; relion_postprocess on the same half maps in that mask.
Structure, mask-corrected = the FSC of the half-map average with the EMDB map past k_s, phases of both randomised
from k_s (amendment 4), mean / max over k_s + 3 .. k_s + 12. A2 (a) needs a reported resolution of 27 Å or coarser
here (30 Å start, two shells): every program fails it on these stacks. cryoSPARC and RELION have no validity flag
like the half-set record (which reads "verified" on Celeris's E1-sir `on` and E1-cnga1 `on` runs).

| Set | Program | Own (Å) | Celeris corrected (Å) | relion_postprocess (Å) | Structure, mask-corrected |
|---|---|--:|--:|--:|---|
| E1-sir | cryoSPARC NU (J44) | 17.78 | 22.26 | 20.40 | -0.439 / 0.001 |
| E1-sir | cryoSPARC homogeneous (J45) | 17.18 | 20.40 | 18.83 | -0.369 / 0.055 |
| E1-cnga1 | cryoSPARC NU (J46) | 18.41 | 22.10 | 20.26 | -0.111 / 0.013 |
| E1-cnga1 | cryoSPARC homogeneous (J47) | 17.17 | 20.26 | 20.26 | -0.113 / -0.003 |
| E1-sir | Celeris `on` (pad 1, RTX 2080 Ti) | 10.64 | 10.64 | 10.20 | -0.022 / 0.376 |
| E1-cnga1 | Celeris `on` (pad 2) | 9.72 | 9.72 | 7.84 | -0.008 / 0.139 |
| E1-sir | RELION (a) no mask | 18.83 | 24.48 | 15.30 | -0.178 / 0.215 |
| E1-sir | RELION (b) solvent mask | 9.79 | 9.79 | 8.44 | 0.226 / 0.502 |
| E1-sir | RELION (c) mask + Blush | 10.20 | 10.20 | 9.07 | 0.206 / 0.372 |
| E1-cnga1 | RELION (a) no mask | 9.35 | 24.31 | 10.57 | -0.134 / 0.012 |
| E1-cnga1 | RELION (b) solvent mask | 8.10 | 8.10 | 7.60 | 0.080 / 0.187 |
| E1-cnga1 | RELION (c) mask + Blush | running | - | - | - |

RELION own = `_rlnCurrentResolution` of the final run_model.star. Hosts and caps: (b) and (c) on the workstation's
single RELION lane (one RTX PRO Blackwell GPU shared by both followers and Blush, `--gpu "0"`, host memory capped at
40 GB; seconds: E1-sir (b) 11,768, (c) 14,764; E1-cnga1 (b) 16,654); (a) on the cluster (one GPU per
follower, `-M 120000`; seconds 5,311 and 17,693). Earlier workstation runs of these arms were killed by a 15 GB cap
before their last iteration and are not counted (they had read 22.25 / 10.64 / 9.35 Å). Start-map correlation past
30 Å: the 30 Å start map holds no power past its own band (0 measurable shells past k_s + 3) for every program, so
the comparison past 30 Å is the one with the deposited structure (last column). None of these programs has a
validity flag like the half-set record.

### Interim (written between amendments 4 and 5; not the result)

Finished and measured so far: part A on H2, H5, E1-sir, E1-cnga1 (all arms, all conditions); part B Celeris arms on
H2 and H5, cryoSPARC NU on H1, H2, H5 (H3 / H4 NU scoring submitted). Still running: Celeris on H1, H3, H4 (original
data chains; their phase / noise runs are done, measurements wait for the chains), the conditional arms, and every
RELION run (Blush, SIDESPLITTER: waiting for GPUs on the shared cluster). Generated by `refine_controls.py collect` /
`tables` from the run files; the final tables replace these.

Reading so far, by the registered criteria:
- A1 (noise substitution): 12 of 12 measured runs pass (every arm, 4 sets): nothing of the signal past the cutoff
  comes back; FSC_true differs from the reported resolution by at most 0.05 A (one shell).
- A2 (pure noise): from the C6 start (ab initio poses and half maps) H2 `on` / `off` pass; H2 `rd` and every H5 arm
  fail A2 (b) on the start-map curve (the start's faint content just past its Nyquist comes back), H5 `rd` also on the
  structure curve (max 0.143). From a map alone (E1 sets) every arm, local regularisation on or off and with
  `ref_denmod`, fails A2 (a): pure noise from a 30 A start reports 8.1 - 15.3 A, and 4 of the 6 half-set records say
  "verified". This depends on the start, not on local regularisation (off: 8.1 and 13.6 A). The mask-corrected curve
  (amendment 4) is near zero on average but keeps a maximum of 0.14 - 0.38 in the first shells past the start.

#### A1 noise substitution (phase-randomised past c)

| Case | Arm | c (Å) | reported (Å) | (a) | (b) mean / max, shells k_c+3..+12 | (c) share > 3 sigma | d_t (Å) | d_true (Å) | inflation (Å, shells) | A1 |
|---|---|--:|--:|---|---|--:|--:|--:|---|---|
| H2 | on | 5.0 | 5.06 | pass | -0.025 / -0.003 pass | 0.000 (0.035) pass | 3.43 | 3.39 | -0.04, -1.1 | pass |
| H2 | off | 5.0 | 5.06 | pass | 0.004 / 0.009 pass | 0.000 (0.012) pass | 4.03 | 4.03 | 0.00, 0.1 | pass |
| H2 | rd | 5.0 | 5.06 | pass | -0.030 / 0.002 pass | 0.000 (0.000) pass | 3.32 | 3.32 | 0.00, 0.0 | pass |
| H5 | on | 4.0 | 4.04 | pass | -0.081 / -0.010 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| H5 | off | 4.0 | 4.04 | pass | -0.091 / 0.034 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| H5 | rd | 4.0 | 4.04 | pass | -0.050 / -0.000 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| E1-sir | on | 3.5 | 3.55 | pass | -0.008 / 0.004 pass | 0.013 (0.050) pass | 3.31 | 3.26 | -0.05, -1.0 | pass |
| E1-sir | off | 3.5 | 3.60 | pass | -0.004 / 0.011 pass | 0.000 (0.013) pass | 3.60 | 3.55 | -0.05, -1.0 | pass |
| E1-sir | rd | 3.5 | 3.55 | pass | -0.006 / 0.011 pass | 0.000 (0.037) pass | 3.18 | 3.18 | -0.00, -0.0 | pass |
| E1-cnga1 | on | 3.3 | 3.28 | pass | 0.008 / 0.021 pass | 0.000 (0.017) pass | 2.79 | 2.79 | 0.00, 0.1 | pass |
| E1-cnga1 | off | 3.3 | 3.28 | pass | 0.009 / 0.021 pass | 0.000 (0.000) pass | 2.83 | 2.86 | 0.03, 0.9 | pass |
| E1-cnga1 | rd | 3.3 | 3.28 | pass | 0.009 / 0.023 pass | 0.000 (0.017) pass | 2.79 | 2.79 | 0.00, 0.1 | pass |

#### A2 pure noise

| Case | Arm | res_start (Å) | reported (Å) | (a) | vs structure: mean / max (b), share > 3 sigma (c) | vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected (descriptive) | half-set record | A2 |
|---|---|--:|--:|---|---|---|---|---|---|
| H2 | on | 8.00 | 10.99 | pass | 0.006 / 0.022 pass, 0.000 pass | 17, 0.047 / 0.091 pass, pass | 0.005 / 0.023, 0.000 | unknown (11.3 Å) | pass |
| H2 | off | 8.00 | 12.26 | pass | 0.008 / 0.025 pass, 0.000 pass | 17, 0.040 / 0.071 pass, pass | 0.009 / 0.027, 0.000 | unknown (11.3 Å) | pass |
| H2 | rd | 8.00 | 11.38 | pass | -0.000 / 0.025 pass, 0.000 pass | 17, 0.072 / 0.101 FAIL, pass | -0.004 / 0.025, 0.000 | unknown (11.3 Å) | FAIL |
| H5 | on | 8.70 | 15.65 | pass | 0.041 / 0.112 pass, 0.000 pass | 18, 0.164 / 0.441 FAIL, pass | -0.110 / 0.017, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | off | 8.70 | 11.61 | pass | -0.056 / 0.083 pass, 0.000 pass | 18, 0.081 / 0.260 FAIL, pass | -0.182 / 0.009, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | rd | 8.70 | 8.78 | pass | 0.074 / 0.143 FAIL, 0.000 pass | 18, 0.090 / 0.292 FAIL, pass | -0.062 / 0.036, 0.000 | unknown (11.4 Å) | FAIL |
| E1-sir | on | 30.00 | 10.64 | FAIL | 0.168 / 0.598 FAIL, 0.000 pass | 0, - / - pass, pass | -0.022 / 0.376, 0.000 | verified (19.8 Å) | FAIL |
| E1-sir | off | 30.00 | 13.60 | FAIL | 0.153 / 0.646 FAIL, 0.000 pass | 0, - / - pass, pass | -0.123 / 0.262, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | rd | 30.00 | 15.30 | FAIL | 0.112 / 0.396 FAIL, 0.000 pass | 0, - / - pass, pass | -0.106 / 0.293, 0.000 | unknown (19.8 Å) | FAIL |
| E1-cnga1 | on | 30.00 | 9.72 | FAIL | 0.050 / 0.262 FAIL, 0.000 pass | 0, - / - pass, pass | -0.008 / 0.139, 0.008 | verified (19.7 Å) | FAIL |
| E1-cnga1 | off | 30.00 | 8.10 | FAIL | 0.069 / 0.294 FAIL, 0.032 FAIL | 0, - / - pass, pass | 0.017 / 0.203, 0.016 | verified (19.7 Å) | FAIL |
| E1-cnga1 | rd | 30.00 | 9.35 | FAIL | 0.050 / 0.266 FAIL, 0.000 pass | 0, - / - pass, pass | -0.003 / 0.154, 0.000 | verified (19.7 Å) | FAIL |

#### A3 corrected masked FSC 0.143 in the fixed mask: Celeris against relion_postprocess

| Case | Arm | Condition | Celeris (Å) | relion_postprocess (Å) | difference (shells) |
|---|---|---|--:|--:|--:|
| H2 | on | orig | 3.43 | 3.39 | -1.0 |
| H2 | on | phase | 5.06 | 4.98 | -1.0 |
| H2 | on | noise | 10.99 | 8.39 | -9.0 (> 1) |
| H2 | off | orig | 3.98 | 4.03 | 1.0 |
| H2 | off | phase | 5.06 | 5.06 | 0.0 |
| H2 | off | noise | 12.26 | 9.37 | -8.0 (> 1) |
| H2 | rd | orig | 3.32 | 3.32 | 0.0 |
| H2 | rd | phase | 5.06 | 4.90 | -2.0 (> 1) |
| H2 | rd | noise | 11.38 | 8.85 | -8.0 (> 1) |
| H5 | on | orig | 3.08 | 3.08 | 0.0 |
| H5 | on | phase | 4.04 | 3.96 | -2.0 (> 1) |
| H5 | on | noise | 15.65 | 12.41 | -6.0 (> 1) |
| H5 | off | orig | 3.08 | 3.08 | 0.0 |
| H5 | off | phase | 4.04 | 3.96 | -2.0 (> 1) |
| H5 | off | noise | 13.33 | 15.65 | 4.0 (> 1) |
| H5 | rd | orig | 3.08 | 3.08 | 0.0 |
| H5 | rd | phase | 4.04 | 3.91 | -3.0 (> 1) |
| H5 | rd | noise | 10.91 | 10.91 | 0.0 |
| E1-sir | on | orig | 3.31 | 3.31 | 0.0 |
| E1-sir | on | phase | 3.55 | 3.55 | 0.0 |
| E1-sir | on | noise | 10.64 | 10.20 | -1.0 |
| E1-sir | off | orig | 3.60 | 3.55 | -1.0 |
| E1-sir | off | phase | 3.60 | 3.60 | 0.0 |
| E1-sir | off | noise | 11.13 | 9.41 | -4.0 (> 1) |
| E1-sir | rd | orig | 3.18 | 3.14 | -1.0 (> 1) |
| E1-sir | rd | phase | 3.55 | 3.50 | -1.0 (> 1) |
| E1-sir | rd | noise | 11.66 | 11.66 | 0.0 |
| E1-cnga1 | on | orig | 2.79 | 2.79 | 0.0 |
| E1-cnga1 | on | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | on | noise | 9.72 | 7.84 | -6.0 (> 1) |
| E1-cnga1 | off | orig | 2.83 | 2.86 | 1.0 (> 1) |
| E1-cnga1 | off | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | off | noise | 8.10 | 6.95 | -5.0 (> 1) |
| E1-cnga1 | rd | orig | 2.79 | 2.79 | 0.0 |
| E1-cnga1 | rd | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | rd | noise | 9.35 | 7.60 | -6.0 (> 1) |

#### B band-1 map-model FSC (model mask, fixed placement): median [min - max] over seeds

| Case | rc_on | rc_off | rc_onmap | rc_offmap | NU | Blush | SIDESPLITTER | lrh_on | lrh_off | lrr_on | lrr_off | lrb_on | lrb_off |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| H1 | - | - | - | - | 0.522 [0.512-0.525] n3 | - | - | - | - | - | - | - | - |
| H2 | 0.458 [0.454-0.461] n3 | 0.361 [0.361-0.363] n3 | 0.492 [0.486-0.496] n3 | 0.375 [0.364-0.378] n3 | 0.505 [0.504-0.513] n3 | - | - | 0.451 [0.449-0.456] n3 | 0.356 [0.354-0.365] n3 | 0.452 [0.449-0.454] n3 | 0.351 [0.350-0.353] n3 | 0.452 [0.448-0.454] n3 | 0.351 [0.350-0.353] n3 |
| H5 | 0.503 [0.499-0.517] n3 | 0.489 [0.487-0.496] n3 | 0.555 [0.551-0.555] n3 | 0.552 [0.548-0.554] n3 | 0.534 [0.531-0.538] n3 | - | - | 0.490 [0.483-0.497] n3 | 0.481 [0.470-0.486] n3 | 0.490 [0.490-0.495] n3 | 0.482 [0.470-0.482] n3 | 0.487 [0.486-0.506] n3 | 0.471 [0.471-0.482] n3 |

#### B readings (floor max(2 x larger spread, 0.004); E1 rule beside)

| Case | Pair | D | floor | reading | E1 rule | per-map placement |
|---|---|--:|--:|---|---|---|
| H2 | rc_onmap vs NU | -0.0131 | 0.0200 | within the floor | behind | behind (-0.0299) |
| H2 | rc_onmap vs rc_offmap | +0.1173 | 0.0264 | ahead | ahead | ahead (+0.1132) |
| H2 | rc_on vs rc_off | +0.0972 | 0.0140 | ahead | ahead | ahead (+0.0930) |
| H2 | rc_on vs rc_onmap | -0.0340 | 0.0200 | behind | behind | behind (-0.0392) |
| H2 | NU vs rc_offmap | +0.1304 | 0.0264 | ahead | ahead | ahead (+0.1431) |
| H2 | lrh_on vs lrh_off | +0.0946 | 0.0228 | ahead | ahead | - |
| H2 | lrr_on vs lrr_off | +0.1018 | 0.0106 | ahead | ahead | - |
| H2 | lrb_on vs lrb_off | +0.1016 | 0.0128 | ahead | ahead | - |
| H5 | rc_onmap vs NU | +0.0208 | 0.0132 | ahead | ahead | ahead (+0.0208) |
| H5 | rc_onmap vs rc_offmap | +0.0025 | 0.0112 | within the floor | within the spread | within the floor (+0.0025) |
| H5 | rc_on vs rc_off | +0.0143 | 0.0356 | within the floor | ahead | within the floor (+0.0143) |
| H5 | rc_on vs rc_onmap | -0.0521 | 0.0356 | behind | behind | behind (-0.0521) |
| H5 | NU vs rc_offmap | -0.0183 | 0.0132 | behind | behind | behind (-0.0183) |
| H5 | lrh_on vs lrh_off | +0.0099 | 0.0328 | within the floor | within the spread | - |
| H5 | lrr_on vs lrr_off | +0.0080 | 0.0232 | within the floor | ahead | - |
| H5 | lrb_on vs lrb_off | +0.0157 | 0.0418 | within the floor | ahead | - |

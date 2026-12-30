# Gain estimated from the movies: Celeris vs relion_estimate_gain (2026-12)

Question: on the data sets of records/benchmarks/gain-estimate.md, is the gain reference that RELION's
`relion_estimate_gain` makes from the movies better than, similar to or worse than the one Celeris makes from the same
movies (MotionCtf `gain` "estimate", `celeris/gainest.py`)? Measured against the deposited gain and against no gain,
directly (the gains) and downstream (the same Celeris pipeline per arm).

Status: done 2026-12-03. Protocol written and pushed before any run (commit 10485681); results below, deviations listed.

## Protocol (written before running)

Rules as gain-estimate.md: no Celeris setting tuned for this benchmark; every arm of a data set runs the same jobs
with the same settings, the gain being the only difference; every non-default value is named here; nothing is re-run
after seeing results except a job that failed for a reason outside the comparison (recorded as such).

### Data

The public cases and movie pools of gain-estimate.md, as already downloaded on the cluster (no new downloads):

| case | entry | detector (movies) | pool (movies) | deposited gain | source refinement |
|---|---|---|---|---|---|
| bgal | EMPIAR-10204 | K2 counting, 200 kV, TIFF | 600 evenly spaced | MRC | part 2's blob chain on the pool |
| t20s | EMPIAR-10025 | K2 super-resolution, MRC 8-bit (bin 2) | 100 (the panel's) | Leginon norm MRC | part 2's blob chain |
| calhm1 | EMPIAR-10444 | K3 counting, CDS off, TIFF | 300 | SerialEM CountRef MRC | deposited coordinates |
| apof | EMPIAR-10216 | Falcon III, MRC int16, EPU gain-corrected | 100 (the panel's) | none (null case) | part 1's source (deposited particles) |
| apof_k3 | EMPIAR-10559 | K3 super-resolution, CDS, TIFF (bin 4) | 295 | SerialEM SuperCDSRef MRC | part 2's blob chain |
| bgal_k3 | EMPIAR-10446 | K3 super-resolution, 200 kV, TIFF (bin 4) | 300 | GainReference.dm4 (describes 0.25 of the movies' pattern: not used as an arm, part 2) | part 2's blob chain |
| apof_eer | EMPIAR-10424 | Falcon 4 EER (grouping 40, physical pixel) | 299 | gainImage_8k_defMasked.mrc | part 2's blob chain |
| apof_f4 | EMPIAR-10568 | Falcon 4 EER (grouping 40, physical pixel) | 300 | gain_2xUps_8k.mrc (itself relion_estimate_gain from the data, `--dont_invert`, 2x EER upsampling: the entry's README) | part 2's blob chain |

The private set p3 is not included: its working copy and its private case file were removed in a disk clean-up after
part 2, so its source cannot be identified (checked 2026-12-02). cb1 and cgrp (part 2) are not in this comparison's
case list.

Selection per case: exactly part 2's (gain_eval.py bench2's code): 30 held-out movies evenly spaced in acquisition
order over the pool; the set = the best `n_best` 200 of the rest by BestMicrographs' ranking on the source refinement
(the same BestMicrographs job as part 2 where it exists; t20s gives 70, apof at most 70); "all" = every pool movie
that is not held out (bgal 570, t20s 70, calhm1 270, apof 70, apof_k3 265, bgal_k3 270, apof_eer 269, apof_f4 270).
The particles: the source refinement's good particles on the set's micrographs at their aligned centres, the same in
every arm.

### Arms (one MotionCtf each on the set's movies; every other MotionCtf setting copied from the source's MotionCtf job)

1. **deposited**: the deposited gain, where part 2's gain check passes (match >= 0.3 on 32 pool movies outside the set
   and the held-out: every case above but bgal_k3 and apof). Applied in the orientation that check finds best (of
   16), recorded in the job before it runs (MotionCtf's own rule would decline the t20s and apof_eer gains today:
   gain-estimate.md part 3, third version; the reference arm is the deposited gain as such, not that decision).
2. **celeris**: MotionCtf `gain` "estimate" at current main (`gain_movies` 200 = every movie of the set), as a user
   runs it.
3. **relion**: `relion_estimate_gain` (RELION 5.0.1-commit-f6d3ad, the cluster's build) on the same movies as arm 2
   (the set), given to MotionCtf as a gain file. RELION's documentation (relion.readthedocs.io release-5.0, Movie
   Compression page) names the program but gives no recommended command, number of movies or caveats; the program's
   own defaults are used: `--max_frames -1` (every frame of every movie given), no `--random` (irrelevant with -1).
   Command: `relion_estimate_gain --i set.star --o relion_set.mrc --j 8`; EER (apof_eer, apof_f4): `--dont_invert`
   (the program refuses EER without it: an EER gain is the mean count, divided by) and `--eer_upsampling 1` (the
   movies are processed at the physical pixel in every arm; RELION's own motion correction also renders EER at 4K by
   default; the program's default is 2). The STAR file lists the movies' absolute paths (`data_movies`,
   `_rlnMicrographMovieName`), in acquisition order.
   **relion_all** (secondary): the same command on "all" (the pool less the held-out movies): RELION's practice of
   estimating from every movie of the session, as far as the downloaded pool allows.
   **celeris_all** (secondary, the matched control for relion_all): gainest.estimate on the same "all" movies
   (`gain_movies` = their number) in a project of its own, its largest segment's gain given to MotionCtf as a file
   (as part 2's "estimate many").
   Where "all" holds the same movies as the set (t20s; apof if every one of its 70 is ranked), relion_all and
   celeris_all are not run (they would repeat relion and celeris on the same movies).
   Every gain-file arm (deposited, relion, relion_all, celeris_all) is applied in the orientation part 2's gain check
   finds best on its 32 probe movies, written into the job before it runs: the question is the estimate, not
   MotionCtf's orientation rule. What MotionCtf's own rule (orientation_scores, the job's first movie) would have done
   with each RELION gain - which orientation, applied or not, drop z, lead - is recorded alongside.
4. **none**: no gain.

Then per arm, as part 2: Pick (the same coordinates), Extract (the source extraction's box, `micrograph_limits` none),
Refine3D default settings from the source refinement's map (30 A start), `sym` as deposited; O sets (apof, apof_k3,
apof_eer, apof_f4) `align_symmetry` off. Repeats for the effect-size floor: the Refine3D of the reference arm, of
celeris and of relion run again with `split_seed` 2 (another random half-set split), everything else the same.

### Measures

- Direct, per estimate (celeris, relion, celeris_all, relion_all) against the deposited gain wherever a gain file
  exists (bgal_k3 included, flagged as not describing its movies), and relion against celeris: gain_eval.py
  compare_gains - correlation r of the sensitivity deviations over a 33 px and a 129 px background at the frame pixel
  and at the micrographs' pixel; rms difference at the micrographs' pixel (%, the relative error); defect pixels:
  the estimate's own marking (Celeris: gain 0; RELION: gain 0 - its program sets a pixel with no counts to 1.0 and
  marks none) and those Celeris's gain-defect rule (preprocess.gain_defects) finds in each gain (what MotionCtf
  replaces when it applies that gain), with their overlap with the deposited gain's.
- Held-out fixed pattern: the 30 held-out movies (in no estimate) as read and times each gain: rms per pixel at the
  micrographs' pixel (gainest.pattern_stats), row / column line power (part 2's held-out measure).
- Downstream, per arm: Refine3D corrected masked FSC 0.143 (shell and interpolated); map-model FSC 0.5 and band means
  (models as part 2: bgal, bgal_k3 6CVM; t20s 6BDF; calhm1 6LMT; apof_* 7A4M assembly 1); CTF fit resolution (mean,
  median); frame-shift rms vs the reference arm and total drift; MotionCtf's own fixed-pattern record.
- Time to estimate: relion_estimate_gain wall time (8 threads on one cluster CPU node, logged with the node and CPU
  model); Celeris: the estimate's own `seconds` (MotionCtf's gain estimate on one cluster GPU, set; gainest.estimate,
  all).

### Reading rule (fixed in advance)

Per case, no averaging across cases.
- Floors: floor_res = max(0.05 A, 2 x the largest |split_seed 2 repeat - first run| of the interpolated FSC 0.143
  over the three repeated arms); floor_band = max(0.01, 2 x the same for the primary-band mean). Primary band as part
  2: the fixed band holding 1.25 x r0 (r0 = the reference arm's FSC 0.143; reference = deposited where that arm runs,
  else none), the map-model band mean.
- Head-to-head, primary = relion vs celeris (same movies); secondary = relion_all vs celeris_all, and relion_all vs
  celeris (each program as its user would run it here). d_res = interpolated FSC 0.143 (relion side - celeris side),
  d_band = primary-band mean (relion side - celeris side). "RELION better": d_res <= -floor_res or d_band >= floor_band,
  and neither worse beyond its floor; "RELION worse": the mirror; "mixed": one better and the other worse beyond the
  floors; otherwise "similar".
- Each arm also against the reference by part 2's rule (as good as: FSC 0.143 <= r0 + 0.05 A and primary band >=
  reference - 0.01), with the floors above as a second reading.
- Gains: an estimate leaves "less" held-out pattern than another when its rms is lower by >= 0.1 percentage point and
  >= 10 %; otherwise "the same". The direct comparison against the deposited gain is descriptive only: a deposited gain
  is not the truth (t20s's carries its own counting noise; apof_f4's is itself a relion_estimate_gain result).
- Known biases, stated beforehand: the selection and particle centres come from refinements on micrographs made with
  the deposited gain (apof: as read); the held-out test uses 30 movies, the same for every gain.

### Compute

relion_estimate_gain on the cluster's CPU queue (LSF `normal`, 8 cores, one node, `-M` memory limit, never a memory
reservation), one job per case and movie list. Celeris arms on the cluster's GPU queue (one RTX 4500 Ada / RTX A5000,
24 GB, 8 cores per case), `CELERIS_GPU_LOCKS=off`, jobs inline in the one process; code = this branch.

## Commands

Placeholders as gain-estimate.md: CODE = this branch, G = the benchmark folder on the cluster, CASES = the private
case files (part 2's, unchanged; apof = part 1's with `n_best` 200, `held_out` 30; bgal + `damaged_movies`).

```bash
# per case (LSF): the selection and the RELION lists (CPU), RELION on each list (CPU), the arms (one GPU)
python scripts/gain_eval.py vsrelion CASES/<case>.json --root G/runs/<case> --prep-only
relion_estimate_gain --i set.star --o relion_set.mrc --j 8 [--dont_invert --eer_upsampling 1]   # and all.star
python scripts/gain_eval.py vsrelion CASES/<case>.json --root G/runs/<case> --out G/runs/<case>.json
# the record
python scripts/gain_eval.py record-vsrelion records/data/gain-vs-relion-2026-12.json G/runs/*/vsrelion.json \
  --npz records/data/gain-vs-relion-2026-12.npz --code "..."
```

## Results

Run 2026-12-02 / 03 on the cluster. Arms: RTX 4500 Ada (t20s, calhm1, apof, bgal_k3, apof_eer) or RTX A5000 (bgal,
apof_k3, apof_f4), one per case; RELION: 8 threads on one CPU node (Xeon Gold 6226R, Xeon Silver or EPYC 9174F, named
per run in the record). Record: records/data/gain-vs-relion-2026-12.json (+ .npz: central gain crops, held-out
spectra). Code: this branch at 2ce0de61 (bgal: 3a58e2db, the damaged-movie key; the arms' code is the same).

Deviations from the protocol (none changes a setting of the comparison):
- The first GPU jobs of t20s, bgal, calhm1 and apof_k3 started on 11 GB RTX 2080 Ti cards, outside the protocol's
  hardware; one ran out of memory in MotionCtf's own-rule record. All four were stopped before any arm finished,
  their partial projects set aside, and run again on the 24 GB cards (every later job restricted to them). The
  harness now keeps the gains on the host while the arms run.
- bgal: one pool movie does not decode (20170630_3_00198, a damaged TIFF strip; RELION stopped on it). A decode check of
  all 570 movies found only this one. It is in neither the set nor the held-out movies; it was left out of "all" for
  both programs (569 movies, recorded as `damaged_left_out`). No movie was downloaded again.
- apof: the set holds 68 movies (two of the 70 have no ranked particle), "all" 70, so relion_all / celeris_all ran
  (on two more movies than the set), as the protocol says for lists that differ.

Maps (each arm's own Refine3D: FSC 0.143 shell (interpolated) A, then the primary-band map-model FSC mean; floors from
the split_seed 2 repeats):

| case | reference, r0 (A) | primary band | floors: res A / band (repeat spread) | deposited | none | celeris | relion | celeris_all | relion_all |
|---|---|---|---|---|---|---|---|---|---|
| bgal | deposited 2.75 | 3.5-3 A | 0.05 / 0.01 (0.015 / 0.0006) | 2.75 (2.729) 0.828 | 2.89 (2.874) 0.782 | 2.73 (2.722) 0.832 | 2.73 (2.726) 0.830 | 2.73 (2.724) 0.832 | 2.73 (2.724) 0.833 |
| t20s | deposited 2.76 | 3.5-3 A | 0.136 / 0.01 (0.068 / 0.0008) | 2.76 (2.746) 0.749 | 2.71 (2.693) 0.752 | 2.71 (2.700) 0.751 | 2.76 (2.752) 0.752 | - | - |
| calhm1 | deposited 3.25 | 5-4 A | 0.25 / 0.01 (0.125 / 0.0048) | 3.25 (3.245) 0.817 | 3.25 (3.220) 0.818 | 3.22 (3.195) 0.815 | 3.16 (3.153) 0.814 | 3.22 (3.202) 0.820 | 3.29 (3.271) 0.815 |
| apof (null) | none 2.09 | 3-2.6 A | 0.05 / 0.01 (0.005 / 0.0006) | - | 2.09 (2.089) 0.866 | 2.09 (2.087) 0.866 | 2.08 (2.076) 0.867 | 2.08 (2.080) 0.866 | 2.08 (2.071) 0.867 |
| apof_k3 | deposited 2.04 | 2.6-2.2 A | 0.05 / 0.01 (0.009 / 0.0001) | 2.04 (2.033) 0.910 | 2.04 (2.039) 0.909 | 2.05 (2.052) 0.904 | 2.05 (2.048) 0.902 | 2.05 (2.052) 0.904 | 2.05 (2.047) 0.903 |
| bgal_k3 | none 2.96 | 4-3.5 A | 0.05 / 0.01 (0.006 / 0.0002) | - | 2.96 (2.958) 0.910 | 2.98 (2.972) 0.909 | 3.00 (2.982) 0.908 | 2.98 (2.963) 0.909 | 3.00 (2.980) 0.909 |
| apof_eer | deposited 2.15 | 3-2.6 A | 0.066 / 0.01 (0.033 / 0.0009) | 2.15 (2.143) 0.855 | 2.14 (2.126) 0.857 | 2.14 (2.126) 0.856 | 2.14 (2.124) 0.856 | 2.14 (2.125) 0.856 | 2.14 (2.126) 0.856 |
| apof_f4 | deposited 1.94 | 2.6-2.2 A | 0.05 / 0.01 (0.006 / 0.0012) | 1.94 (1.940) 0.881 | 1.83 (1.831) 0.905 | 1.84 (1.833) 0.905 | 1.83 (1.831) 0.904 | 1.83 (1.830) 0.904 | 1.83 (1.829) 0.904 |

Head-to-head (relion side - celeris side: interpolated FSC 0.143 A / primary band; verdict by the rule) and the
held-out fixed pattern (30 movies in no estimate; rms % per pixel at the micrographs' pixel, relion vs celeris):

| case | relion vs celeris | relion_all vs celeris_all | relion_all vs celeris | held-out: relion vs celeris | held-out: relion_all vs celeris_all |
|---|---|---|---|---|---|
| bgal | +0.004 / -0.003 similar | +0.000 / +0.000 similar | +0.002 / +0.000 similar | 1.04 vs 1.02 the same | 0.60 vs 0.58 the same |
| t20s | +0.052 / +0.001 similar | - | - | 1.54 vs 1.43 the same | - |
| calhm1 | -0.042 / -0.002 similar | +0.069 / -0.005 similar | +0.076 / -0.000 similar | 1.26 vs 0.89 RELION leaves more | 1.08 vs 0.82 RELION leaves more |
| apof (null) | -0.011 / +0.000 similar | -0.009 / +0.001 similar | -0.016 / +0.001 similar | 1.48 vs 0.12 RELION leaves more | 1.46 vs 0.12 RELION leaves more |
| apof_k3 | -0.004 / -0.002 similar | -0.005 / -0.001 similar | -0.005 / -0.001 similar | 1.23 vs 1.04 RELION leaves more | 1.07 vs 0.94 RELION leaves more |
| bgal_k3 | +0.010 / -0.001 similar | +0.017 / +0.000 similar | +0.008 / -0.001 similar | 1.18 vs 0.98 RELION leaves more | 1.02 vs 0.91 RELION leaves more |
| apof_eer | -0.002 / -0.000 similar | +0.001 / -0.000 similar | +0.000 / +0.000 similar | 2.70 vs 0.72 RELION leaves more | 2.34 vs 0.70 RELION leaves more |
| apof_f4 | -0.002 / -0.001 similar | -0.001 / -0.000 similar | -0.004 / -0.000 similar | 2.44 vs 0.88 RELION leaves more | 2.10 vs 0.88 RELION leaves more |

Held-out fixed pattern, every gain (rms %; as read / deposited / celeris / relion / celeris_all / relion_all):
bgal 6.82 / 2.09 / 1.02 / 1.04 / 0.58 / 0.60; t20s 2.19 / 4.24 / 1.43 / 1.54 / - / -; calhm1 1.58 / 1.14 / 0.89 / 1.26
/ 0.82 / 1.08; apof 0.12 / - / 0.12 / 1.48 / 0.12 / 1.46; apof_k3 2.89 / 1.25 / 1.04 / 1.23 / 0.94 / 1.07; bgal_k3 1.35
/ - / 0.98 / 1.18 / 0.91 / 1.02; apof_eer 0.75 / 0.79 / 0.72 / 2.70 / 0.70 / 2.34; apof_f4 1.81 / 0.61 / 0.88 / 2.44 /
0.88 / 2.10. Column lines (power on the ky = 0 axis over its neighbours), celeris / relion: calhm1 0.34 / 0.98
(as read 64, deposited 923), apof_k3 4.3 / 1.4, apof_eer 14 / 1.0, apof_f4 11 / 3.8 (as read 7,029).

The gains directly (r of the sensitivity deviations over a 129 px box at the frame pixel; defects = pixels
Celeris's gain-defect rule finds in each gain, the ones MotionCtf replaces; in brackets those shared with the deposited
gain's):

| case | r vs deposited: celeris / relion / celeris_all / relion_all | r relion vs celeris (set; all) | defects: deposited / celeris / relion | RELION's own marking |
|---|---|---|---|---|
| bgal | 0.946 / 0.945 / 0.949 / 0.944 | 0.9997; 0.9994 | 7 / 2,606 (4) / 613 (4) | 0 |
| t20s | 0.666 / 0.634 / - / - (bin 2: 0.22 / 0.25) | 0.959 | 0 / 354 / 4 | 0 |
| calhm1 | 0.655 / 0.622 / 0.678 / 0.657 | 0.957; 0.972 | 10,343 / 12,470 (4,297) / 12,886 (4,571) | 0 |
| apof (null) | - | 0.922; 0.920 | - / 0 / 0 | 0 |
| apof_k3 | 0.893 / 0.862 / 0.896 / 0.874 | 0.993; 0.996 | 0 / 163,694 / 171,870 | 0 |
| bgal_k3 (gain not usable) | 0.871 / 0.741 / 0.868 / 0.763 | 0.908; 0.932 | 0 / 12 / 12 | 0 |
| apof_eer | 0.227 / 0.195 / 0.275 / 0.222 | 0.640; 0.856 | 118 / 12 (2) / 75 (50) | 6 (zero) |
| apof_f4 | 0.407 / 0.392 / 0.453 / 0.444 | 0.873; 0.905 | 6,485 / 13,535 (5,871) / 14,073 (6,306) | 1,507 (zero) |

The rms difference against the deposited gain at the micrographs' pixel (the protocol's relative error) is 1.2 - 4.4 %
for every Celeris estimate; for RELION's (both estimates, `relion` and `relion_all`) it is 1.5 - 4.6 % on t20s, apof_k3, bgal_k3, apof_eer and apof_f4 but 172 -
7,029 % on bgal and calhm1 (data file, `gain_agreement`): RELION marks no defect (a pixel with no counts gets 1.0, a nearly dead one a gain of tens to
thousands), and a few such pixels dominate an unweighted rms. MotionCtf replaces them (the defect column), so the maps
do not see them; the correlations above leave them out.

Time to estimate (s; Celeris on one GPU, RELION on 8 CPU threads, different machines - not a controlled speed test):

| case | celeris (set) | relion (set) | celeris_all | relion_all | RELION peak RAM (GB) |
|---|---|---|---|---|---|
| bgal | 525 | 938 | 1,510 | 2,030 | 1.8 |
| t20s | 602 | 501 | - | - | 6.9 |
| calhm1 | 377 | 1,158 | 724 | 1,357 | 2.9 |
| apof | 171 | 632 | 160 | 632 | 2.2 |
| apof_k3 | 2,072 | 5,377 | 3,552 | 6,823 | 11.4 |
| bgal_k3 | 3,156 | 1,784 | 5,094 | 2,078 | 11.3 |
| apof_eer | 974 | 465 | 1,045 | 464 | 1.7 |
| apof_f4 | 1,237 | 462 | 1,580 | 618 | 1.7 |

MotionCtf's own rule on each RELION gain (orientation_scores on the set's first movie): the same orientation as the
gain check and "applied" on all 8 cases (z 75 - 833, lead 102 - 640), apof included, where that gain raises the
held-out pattern 0.12 -> 1.48 %. The judged movie is one of the estimate's own movies, whose counting noise the gain
carries, so the rule sees a drop it would not see on an independent movie (the same holds for the gain check's match
on t20s, whose probe movies are its set, 1.48, and for every *_all gain, whose "all" includes the probe movies: 1.39 -
10.3).

Motion and CTF: relion vs celeris CTF fit mean / median within 0.09 / 0.05 A on every case (largest: apof_eer mean
3.05 vs 2.96, apof median 3.17 vs 3.12); their frame shifts vs the reference arm within 0.15 A rms of each other, except
apof_k3 (K3 super-resolution CDS, 0.03 counts per super-resolution
pixel per frame): celeris 2.4 A rms off the deposited arm's shifts (drift 47 vs 27 A), relion 6.9 A (drift 86 A),
both with the same maps as the deposited arm (2.05 vs 2.04 A).

Reading (the rule fixed in advance):
- Maps: relion vs celeris is "similar" on all 8 cases (|d_res| 0.002 - 0.052 A against floors 0.05 - 0.25 A; |d_band|
  <= 0.003), and so are relion_all vs celeris_all and relion_all vs celeris (|d_res| <= 0.076 A, calhm1, floor 0.25 A).
  Every estimate is as good as the reference by part 2's rule and by the floors on every case. Only no gain fails, on
  bgal (+0.145 A, band -0.046), as in part 2.
- Held-out fixed pattern: RELION's gain leaves more than Celeris's on 6 of 8 cases (calhm1, apof, apof_k3, bgal_k3,
  apof_eer, apof_f4; 1.2 - 12.8x), the same on the two high-dose K2 sets (bgal, t20s); from all movies too (6 of 7
  more, bgal the same). relion_all vs celeris (each program as its user would run it here): RELION's leaves more on 4
  of 7 (calhm1, apof, apof_eer, apof_f4), the same on apof_k3 and bgal_k3, and less on bgal (0.60 vs 1.02 %: 569
  movies against the 200 of the set). On the null case and both EER sets RELION's gain leaves more pattern than no
  correction (apof 0.12 -> 1.48 %, apof_eer 0.75 -> 2.70 %, apof_f4 1.81 -> 2.44 %); Celeris's leaves the null case
  unchanged (0.12 %) and lowers both EER sets (0.72, 0.88 %).
- The two programs' gains agree (r 0.908 - 0.9997 between them) wherever the movies hold many counts per pixel; they
  differ where counts are few (EER, r 0.64 from the 200-movie set), which is where RELION's per-pixel inverse carries
  its counting noise and Celeris's shrinkage does not.
- At these set sizes (68 - 569 movies) the extra pattern does not reach the maps, as part 3 found for the estimate's
  own residual (a ~1 - 2.7 % per-pixel pattern is a small share of one micrograph's noise variance).

For the paper (if used): on eight public data sets, a gain estimated by relion_estimate_gain from the same movies gave
maps similar to those from Celeris's estimate by a rule fixed in advance (all eight), and both matched the deposited
gain or no correction; RELION's gain left more fixed pattern on 30 held-out movies on six of eight sets (on K3
super-resolution, K3 CDS-off and Falcon 4 EER movies, and on already-corrected Falcon III movies, where it added a
1.5 % pattern), and the same on the two high-dose K2 sets.

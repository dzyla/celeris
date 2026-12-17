# Comparison with cryoSPARC on the same particles

> CryoSPARC v5.0.6 (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Every Celeris refinement and movies-to-map time on this page was measured before the release defaults; Refine3D at
the release defaults takes about 1.6-2.1 times the time of the earlier defaults
([heldout-refine-current](../records/benchmarks/heldout-refine-current.md), "Time").

> Note: in version 1 (below), the Membrane or flexible preset also used a reference filter that the current code
> does not have; the version 3 rows use the current preset, which regularises the references locally (`local_reg`,
> [local-regularisation.md](local-regularisation.md)).

Every Celeris-vs-cryoSPARC number in the README and on the website comes from this page. Each row compares the two
programs on the same particles, with the conditions written down. In the summary, the cryoSPARC times are medians of
three runs (random seeds 1-3) on an idle machine ("cryoSPARC times on an idle machine"), except the rows of the
153,345-particle set, our set D and motion correction (one run each); the cryoSPARC maps are those of the recorded
runs. The Celeris times are medians of three runs on an idle machine; the Celeris refinement quality comes from one run
per arm at the benchmark tag ("Refinement quality at the benchmark tag"; record benchmark-tag), the 2D and
ab initio quality from the median run
of version 3. The per-set tables further down record the earlier runs as they were measured.

## How it was measured

- cryoSPARC v5.0.6 on one workstation. Jobs were queued through cryosparc-tools 5.0.3, each on one RTX PRO 4000
  Blackwell (24 GB) named explicitly. Each cryoSPARC job ran once and not on an idle machine: during every timed job,
  benchmark jobs of an earlier Celeris version ran on the workstation's other cards and shared its CPU, memory and
  disk; two cryoSPARC jobs (HCN1 homogeneous, beta-gal NU) overlapped for 125 s, and the 153k homogeneous refinement
  shared its card with a patch CTF job for 42 s. The load was not recorded, and CPU load lengthens cryoSPARC's times, so
  the cryoSPARC / Celeris ratios of the per-set tables may favour Celeris (records/jobs/README.md). The jobs of the
  summary were run again three times each on an idle machine ("cryoSPARC times on an idle
  machine"); the summary uses those medians. Each job used cryoSPARC's defaults except the symmetry and the K
  listed. Times are the job record's `started_at` to `completed_at`, so they leave out time spent in the queue
  (2-5 s per job; "Matched wall times" below).
- Celeris ran on the same machine and the same GPU model, one idle RTX PRO 4000 per job
  under a 64 GB memory cap with the GPU ledger on (commands under "Commands" below). Refine3D was run with the defaults and with the built-in High resolution preset, the one the form offers
  for this case. On membrane sets the preset Membrane or flexible was run as well (High resolution plus local regularisation of the
  references, the micelle weighted down in the alignment, a wider alignment band, noise spectra per micrograph, mask
  edges that tighten as the map improves, density-modified references; `celeris/jobpresets.py`). Its settings were
  chosen in tests that included the HCN1 and CB1-Gi particle sets of this page (with β-gal, T20S and INX-6), so on
  those two sets it is not a held-out result. Times are the
  job's `seconds`: from the start of the job's process (imports included) to the job's status finished, after the
  final FSC, sharpening, local resolution and every output file. The two programs' times therefore have the same
  boundaries ("Matched wall times" below).
- **Same particles, same start.** cryoSPARC imported the Celeris particle stacks and CTF from a RELION .star
  (`Import Particle Stack` with sign -1, because Celeris stacks hold white protein).
  Both programs started 3D refinements from the same map (imported into both) and used the published symmetry.
  cryoSPARC resamples a start map that has another box or pixel size itself.
- **One scoring for every map:**
  - Every map is put in the frame of a reference map: cryoSPARC's homogeneous refinement. `voltools.align_maps` is
    used locally; a global search (with the hand checked) is used where the frames differ. A flip or a shift is applied
    exactly; a rotation is interpolated only if it is larger than 2°.
  - There is one common mask for all maps of a set: `masks.auto_mask` of the summed, normalised half maps of
    every map. FSC is computed from the unfiltered half maps, by `sharpen.postprocess`: masked, corrected by
    phase randomisation, with the 0.143 crossing read by one rule (`maputil.resolution_from_fsc`, RELION's). Also
    given: FSC 0.5, the interpolated 0.143 crossing, the unmasked 0.143, the mean corrected FSC over a band near the
    resolution, and cFAR (`diagnostics.directional_fsc_3d`).
  - Map-model comparisons use the deposited model, docked by `modelfit.fit_model` into each map sharpened at one
    matched B (the mean of the maps' own fitted B). The hand is checked once on the reference, and a mirrored
    reference flips every map. Reported: the masked map-model FSC 0.5 and its mean over the band. The model is then
    refined into each map by `modelrefine.refine_model` at that map's own 0.143 resolution and scored by
    `modelval.report` (CC_mask / volume / peaks / box, Q of non-H atoms, Ramachandran, clashes, bond and angle rmsZ).
    This is done twice: once in Celeris's Sharpen at the matched B × the common mask, and once in each program's own
    sharpened map × the common mask. Masked maps are compared only with masked maps; none of the maps had exact zeros
    before masking.
- **cryoSPARC NU half maps.** In cryoSPARC v5.0.6 NU refinement writes its half maps after its adaptive filter (its
  outputs are map, half_A / B, map_sharp and masks). Inside the mask over outside, at 5.5-2.8 Å, the high-passed power
  of these half maps is 8.3 (HCN1); the half maps of a homogeneous reconstruction at the same poses give 1.9, and
  Celeris's unfiltered half maps 2.6-3.4. The FSC of the NU half maps is therefore the FSC of filtered half maps and is
  not measured the same way as an FSC of unfiltered half maps. Rows "cryoSPARC NU" give that FSC as cryoSPARC reports it. Rows "cryoSPARC
  reconstruct at NU poses" are `homo_reconstruct` at the NU job's poses, which gives raw halves; this is the
  half-map FSC to compare with Celeris's. Map quality of the cryoSPARC NU arm is judged on the final maps, against the model.
- 2D quality without a ground truth: odd / even
  class averages are rebuilt from each program's written alignments, and the FRC 0.143 is given per class.
- Ab initio maps are aligned (global search, both hands) to the final refined map and compared by FSC 0.5 against
  it, plus the map-model FSC 0.5 of the docked model.
- **Celeris versions.** Celeris was measured at three development versions, labelled 1 to 3: version 1 (the per-set
  tables below), version 2 (the preset rows marked ¹, with the angular-step hold) and version 3 (the re-runs and the
  idle-machine repeats, whose times the summary reports; record [csbench-rerun](../records/data/csbench-rerun.json)).
  Version 3 was run at three revisions with the same defaults, labelled 3a, 3b and 3c (3c adds `large_set`, on by
  default for sets of 50,000 particles or more). The defaults that differ between version 1 and version 3 are listed under "Re-run with
  version 3". The refinement arms of the summary were run once more with half-set masks (each half set's reference
  masked with its own solvent mask, and the masked FSC corrected a second time), and again at the benchmark tag
  (record benchmark-tag); the summary's refinement quality comes from the runs at the tag ("Refinement
  quality at the benchmark tag").
- **Our data sets.** Four unpublished data sets from our laboratory appear only as sets A (157k particles, C3), B (24k, C3), C
  (38k, D2) and D (283,498 particles, 2D classification only). They have no public model, so they are compared by
  half-map FSC only.

## Results

Every cryoSPARC and Celeris time below is from one RTX PRO 4000 Blackwell, unless a row says otherwise.

How to read the 3D tables:
- The first table of each set is half-map FSC in the common mask. Rows marked "NU-filtered halves" are not raw
  halves (see above); compare the "reconstruct at NU poses" row with Celeris.
- The second table is the deposited model refined into each map, scored by `modelval.report`. There are two lines per
  map: Celeris's Sharpen at the matched B × the common mask, and the program's own sharpened map × the common mask.
  Its `clash_score` column was recorded with the heavy-atom contact count that `modelval.report` gave at the time (no
  hydrogens, per 1000 heavy atoms): it is not MolProbity's clashscore, which the report gives now, and the values are
  not comparable with clashscores (not measured again).
- "map-model" columns are the docked deposited model's masked FSC against Celeris's Sharpen at the matched B.

### Summary

The Celeris times of the β-gal 4,452, T20S and HCN1 rows, of the 2D rows and of both CB1-Gi refinement rows are version 3
("Re-run with version 3", "CB1-Gi, Membrane or flexible, version 3"): medians of three runs on an idle machine. The
quality of the 2D and ab initio rows is that of the version 3 median run; the quality of the refinement rows of
β-gal 4,452, T20S, HCN1, CB1-Gi and β-gal 153k is that of one run per arm at the benchmark tag, scored
in one common mask with the row's cryoSPARC map ("Refinement quality at the benchmark tag"). Rows marked "version 1" were not run again and
carry the values of version 1. cryoSPARC: times are medians of three runs (random seeds 1-3) on an idle machine
("cryoSPARC times on an idle machine"), except the β-gal 153k, set D and motion rows (the recorded single runs); the
maps are those of the recorded runs. Half-map FSC 0.143 resolutions in this table are read by RELION's shell rule.

| Stage | Data set | cryoSPARC | Celeris | Faster | Map / class measures |
| :-- | :-- | --: | --: | :-: | :-- |
| 2D, K20 | β-gal 4,452 | 126 s | 33.1 s | Celeris 3.8× | Celeris (FRC 7.9 vs 10.9 Å with the diameter given; 8.1 Å without) |
| 2D, K50 | HCN1 39,352 | 146 s | 106.2 s | Celeris 1.4× | tie with the diameter given (9.4 vs 9.4 Å); cryoSPARC without it (10.0 Å) |
| 2D, K50 | T20S 10,113 | 138 s | 136.1 s | tie | tie with the diameter given (6.7 vs 6.6 Å); cryoSPARC without it (8.5 Å) |
| 2D, K100 | β-gal 348,241 at 64 px | 442 s | 441.1 s | tie | cryoSPARC, slightly (11.1 vs 11.8 Å; measured without the diameter only) |
| 2D, K50 | our set D 283,498 (version 1) | 214 s | 62 s | Celeris 3.5× | mixed: weighted mean Celeris (15.2 vs 16.3 Å), best classes and band FRC cryoSPARC |
| Ab initio | β-gal 4,452, D2 | 207 s | 120.0 s (Class2D 32.3 + InitialModel 87.7) | Celeris 1.7× | not compared: cryoSPARC at its default 12 Å maximum resolution (FSC 0.5 vs final map 12.3 Å; Celeris 5.7 Å, its box's Nyquist limit) |
| Ab initio | HCN1, C4 | 239 s | 239.3 s (103.8 + 135.5) | tie | not compared: cryoSPARC at its default 12 Å limit (11.5 Å; Celeris 5.9 Å) |
| Ab initio | T20S, D7 | 569 s (380-1,029 s) | 284.8 s (135.1 + 149.7) | Celeris 2.0× | not compared by resolution: cryoSPARC at its default 12 Å limit; in the one run scored its map did not match the final map (126 Å; model cc 0.19, Celeris 0.84) |
| Refinement, defaults | β-gal 4,452, D2 | homo 110 s | 44.5 s | Celeris 2.5× | cryoSPARC, slightly (half maps 3.03 vs 3.15 Å; map-model 0.652 vs 0.649) |
| Refinement, best arm | β-gal 4,452 | NU 199 s | High resolution 52.7 s | Celeris 3.8× | tie (3.03 vs 2.98 Å, map-model 0.651 vs 0.660) |
| CTF refinement + refinement | β-gal 4,452 (version 1) | - | 49 s | - | cryoSPARC (2.98 vs 3.03 Å, map-model 0.677 vs 0.664) |
| Refinement, defaults | T20S 10,113, D7 | homo 127 s | 67.5 s | Celeris 1.9× | tie (3.18 vs 3.13 Å, map-model 0.381 vs 0.376) |
| Refinement, best arm | T20S | NU 350 s | High resolution 100.0 s | Celeris 3.5× | tie (3.13 vs 3.10 Å, map-model 0.386 vs 0.390) |
| Refinement, defaults | HCN1 39,352, C4 | homo 203 s | 108.1 s | Celeris 1.9× | Celeris (3.78 vs 4.27 Å; map-model 0.662 vs 0.509) |
| Refinement, best arm | HCN1 | NU 412 s | Membrane or flexible 220.6 s | Celeris 1.9× | map-model 0.698 vs 0.680 (Celeris higher; preset tuned with this set); unfiltered halves 3.70 Å vs NU-filtered halves 3.74 Å |
| Refinement, defaults | CB1 90,992, C1 | homo 209 s | 190.9 s | Celeris 1.1× | Celeris (4.20 vs 3.81 Å, map-model 0.357 vs 0.592) |
| Refinement, best arm | CB1 | NU 362 s | Membrane or flexible 378.7 s | cryoSPARC 1.05× | map-model 0.640 vs 0.486 (Celeris higher; preset tuned with this set); unfiltered halves 3.64 Å vs NU-filtered halves 3.87 Å |
| Refinement, defaults | our set B 24k, C3 (version 1) | homo 247 s | 305 s | cryoSPARC 1.2× | tie (3.38 vs 3.41 Å) |
| Refinement, best arm | our set B (version 1) | NU 705 s | High resolution 749 s | tie | cryoSPARC (raw halves 3.27 vs 3.25 Å but band FSC 0.380 vs 0.341) |
| Refinement, defaults | our set A 157k, C3 (version 1) | homo 323 s | 1282 s (version 1, without the fused refinement kernels) | cryoSPARC 4.0× | tie (band 0.378 vs 0.370) |
| Refinement, best arm | our set A (version 1) | NU 498 s | High resolution, quality only (another GPU) | - | cryoSPARC (raw halves band 0.567 vs 0.482) |
| Refinement, defaults | our set C 38k, D2 (version 1) | homo 181 s | 179 s | tie | cryoSPARC (5.20 vs 5.63 Å) |
| Refinement, best arm | our set C (version 1) | NU 449 s | High resolution 311 s | Celeris 1.4× | cryoSPARC (raw halves 4.83 Å both, band 0.293 vs 0.247) |
| Refinement, defaults | β-gal 153,345 at 320 px, D2 | homo 374 s (one run) | 449.8 s without `large_set`; 406.7 s with it | cryoSPARC 1.20× (1.09× with `large_set`) | tie (2.67 vs 2.69 Å; map-model 0.597 and 0.596 vs 0.591, "Large set on one card") |
| Motion + CTF | EMPIAR-10025, 20 movies | + 235 s (one run) | 75.6 s | Celeris 3.1× | agree (defocus median difference 5 Å, version 1) |

In short:
- **Faster in Celeris:** 2D on β-gal 4.5k and HCN1 (3.8×, 1.4×; on T20S and the 348k set the times are within 2 %),
  and refinement of β-gal 4.5k, T20S 10k and HCN1 39k (1.9-3.8×). In version 1, on our sets B and C (24k, 38k), the times were within 1.4× of
  cryoSPARC's either way.
- **Ab initio:** Celeris ran Class2D, then InitialModel (which grows the map from the particle images); with both
  counted, β-gal 120.0 s, HCN1 239.3 s, T20S 284.8 s against cryoSPARC's ab initio with the same symmetry at 207, 239
  and 569 s: faster on β-gal and T20S, level on HCN1. The resolutions of the maps are not compared, because cryoSPARC's
  ab initio ran at its default maximum resolution of 12 Å ("Ab initio" below). cryoSPARC in C1 (one class): 202.7,
  212.8, 244.5 s (records/benchmarks/program-compare.md).
- **CB1-Gi 91k:** the default refinement is 1.10× faster than cryoSPARC's homogeneous refinement (190.9 vs 209.2 s);
  the Membrane or flexible preset takes 1.05× as long as NU refinement (378.7 vs 361.9 s).
- **Default refinement:** on β-gal 4.5k cryoSPARC's homogeneous refinement reached the higher half-map resolution (3.03 vs 3.15 Å) and
  a level map-model FSC (0.652 vs 0.649); T20S ties; on HCN1 and CB1 Celeris's map-model FSC was higher (each run found the micelle and
  turned on the membrane settings; CB1 map-model 0.592 vs 0.357). In version 1 cryoSPARC's half-map resolution was higher on our set C, and our sets A and B tied.
- **Best refinement arms:** on HCN1 and CB1 the Membrane or flexible preset gave a higher map-model FSC than cryoSPARC
  NU (0.698 vs 0.680, 0.640 vs 0.486); that preset's settings were chosen in tests that included these two particle
  sets. On T20S and β-gal 4.5k the High resolution preset ties NU in a third to a quarter
  of the time. In version 1, NU gave the higher unfiltered half-map FSC on our sets A, B and C (summary table, rows
  "Refinement, best arm").
- **Large sets:** on β-gal 153k cryoSPARC's homogeneous refinement (one run) is 1.20× faster than the Celeris default
  without `large_set` and 1.09× faster than with it ("Large set on one card"; `large_set` is described on the
  Refine3D wiki page, "Large sets"). Our set A 157k time (4.0×) is version 1, without the fused projection and insertion kernels
  and the 8-bit particle store (set A's particle stacks were deleted after version 1, so it cannot be timed again); on β-gal 153k version 1 took 1707 s on the same card, and on CB1 91k 309 s (version 3:
  190.9 s).
- **2D class sharpness:** mixed (table below).

### Refinement quality at the benchmark tag

Two changes to 3D refinement separate version 3 from the benchmark tag ("half-set masks"). With the dynamic solvent mask (`mask` auto, the
Refine3D default), each half set's reference is masked by its own mask (before, one mask of the average of the halves
was applied to both), and the corrected masked FSC is phase-randomised a second time from the unmasked FSC's 0.143
crossing. The Celeris refinement arms of the summary were run again with these changes, one run per arm:
the same particles, start maps, symmetry and settings (defaults; High resolution; Membrane or flexible), one RTX PRO
4000 Blackwell per run. The β-gal 4,452 and HCN1 stacks were read from copies of the original files (every slice of the
.star present; the code of version 3 on these copies gives the recorded β-gal maps to the printed digit). Each map is
scored with the row's recorded cryoSPARC map in a common mask of the two, as in "Re-run with version 3" (model docked
per map; CB1-Gi also in the common mask, after the slash; β-gal 153k with one placement for both maps). These runs give
map quality only; the summary keeps the version 3 times. The same arms were run once more at the benchmark tag
with the same inputs, GPUs and score configs, and scored in one session
by the tag's scorer, which gives the half-set-mask maps their earlier values within 0.0002, and again by the corrected
scorer for the maps it moves (record benchmark-tag).

FSC 0.143 by RELION's shell rule (interpolated crossing in parentheses), and map-model mean FSC over the band:

| Row, band | cryoSPARC (recorded map, scored in the tag's mask) | Celeris version 3 (median run) | Celeris, half-set masks | Celeris at the tag | Job's own FSC 0.143 (interpolated), version 3 → half-set masks → tag |
| :-- | :-- | :-- | :-- | :-- | :-- |
| β-gal 4,452, defaults vs homogeneous, 4.0-3.0 Å | 3.03 (3.03), 0.652 | 3.15 (3.13), 0.669 | 3.15 (3.13), 0.649 | 3.15 (3.13), 0.649 | 3.046 → 3.035 → 3.035 |
| β-gal 4,452, High resolution vs NU | 3.03 (3.01), 0.651 | 3.01 (2.98), 0.661 | 2.98 (2.98), 0.660 | 2.98 (2.98), 0.660 | 2.949 → 2.951 → 2.951 |
| T20S, defaults vs homogeneous, 3.6-2.9 Å | 3.18 (3.17), 0.381 | 3.16 (3.13), 0.375 | 3.13 (3.13), 0.376 | 3.13 (3.13), 0.376 | 3.063 → 2.957 → 2.957 |
| T20S, High resolution vs NU | 3.13 (3.12), 0.386 | 3.10 (3.08), 0.391 | 3.10 (3.08), 0.390 | 3.10 (3.08), 0.390 | 2.929 → 2.942 → 2.942 |
| HCN1, defaults vs homogeneous, 4.5-3.6 Å | 4.27 (4.25), 0.509 | 3.83 (3.78), 0.652 | 3.78 (3.76), 0.661 | 3.78 (3.77), 0.662 | 3.781 → 3.767 → 3.768 |
| HCN1, Membrane or flexible vs NU | 3.74 (3.72), 0.680 | 3.66 (3.63), 0.700 | 3.70 (3.67), 0.699 | 3.70 (3.66), 0.698 | 3.617 → 3.662 → 3.655 |
| CB1-Gi, defaults vs homogeneous, 4.5-3.6 Å | 4.20 (4.17), 0.357 / 0.252 | 3.81 (3.79), 0.596 / 0.510 | 3.81 (3.76), 0.593 / 0.508 | 3.81 (3.76), 0.592 / 0.507 | 3.766 → 3.75 → 3.757 |
| CB1-Gi, Membrane or flexible vs NU | 3.87 (3.84), 0.486 / 0.415 | 3.64 (3.60), 0.643 / 0.569 | 3.64 (3.61), 0.640 / 0.565 | 3.64 (3.61), 0.640 / 0.565 | 3.545 → 3.567 → 3.568 |
| β-gal 153k, defaults with `large_set` vs homogeneous, 3.2-2.6 Å, one placement | 2.69 (2.69), 0.591 / 0.549 | 2.67 (2.665), 0.596 / 0.562 | 2.67 (2.664), 0.596 / 0.562 | 2.67 (2.664), 0.596 / 0.562 | 2.663 → 2.662 → 2.663 |

- cryoSPARC's T20S maps differ from Celeris's by a 2-fold of D7 (179.98 deg). Scored again with the exact-operator
  scorer (scripts/csbench_score.py: a rotation within 2 deg of a
  grid rotation is applied as a voxel permutation when it fits the reference as well as the refined rotation), they
  are moved by the exact operator, not by resampling; the tag's own scorer resamples them. The homogeneous map's
  FSC 0.143 then reads 3.18 (3.17) Å instead of 3.16 (3.15) Å; its map-model value and the NU map's are unchanged.
- The cryoSPARC NU rows are NU-filtered halves. In the half-set-mask and tag masks the cryoSPARC maps score as in the version 3
  masks to 0.001 (HCN1 NU 3.73 → 3.72 Å interpolated; CB1-Gi homogeneous 0.358 / 0.253 → 0.357 / 0.252, NU 3.83 →
  3.84 Å interpolated; β-gal 153k 0.590 → 0.591).
- The β-gal 153k default refinement without `large_set` (2.66 Å interpolated, 0.597 / 0.563) was not run again.
- The scorer of the half-set-mask runs, applied to the version 3 maps of both programs, gives the same resolutions and map-model
  values to 0.001-0.003 and interpolated crossings within 0.005 Å, but a mean corrected FSC over the band (the "band
  FSC" of the per-set tables) lower by 0.003-0.015 (0.007-0.012 on cryoSPARC's NU-filtered halves, e.g. T20S NU 0.274
  → 0.265). Band FSC values on this page from the version 3 scorer are therefore 0.003-0.015 higher than the same maps
  score with that scorer.
- From the code just before the two changes to the half-set-mask runs, on the same GPU, inputs and scorer: β-gal defaults map-model
  0.669 → 0.649, High resolution 0.661 → 0.660, HCN1 defaults 0.652 → 0.661, HCN1 Membrane or flexible 0.700 → 0.699
  (with the two changes alone 0.650, 0.674, 0.660 and 0.702). The code before them gives the version 3 values, so the β-gal default
  change comes from the refinement change, not from the stack copies or the card.
- One run per arm. Repeats of one arm differed by 0.0003 in map-model on CB1-Gi Membrane or flexible (version 3);
  HCN1 runs of the code before the two changes on the stack copies landed within the spread of the recorded runs (Membrane
  or flexible 0.6998 against 0.6999, defaults 0.655 against 0.652).
- With these maps the version 3 conclusions hold except on β-gal 4,452 at the defaults, where Celeris is level with
  cryoSPARC's homogeneous refinement by the model (0.649 against 0.652) instead of ahead (0.669).

### cryoSPARC times on an idle machine

Each cryoSPARC job of the summary was made again with its recorded type, inputs and parameters and run three times
(random_seed 1, 2 and 3) on one RTX PRO 4000 Blackwell of the same workstation. Before every
run the last 5 minutes held 10-s samples with the 1-minute load average below 8 and no compute process on any GPU;
during the run no compute process other than the run's own used a GPU, and the particle cache was warm. Times are
`started_at` to `completed_at`, the process boundary of the tables below. The β-gal 4,452 and HCN1 particles were
imported again from copies of the same stack files (sign -1).

| Row | Job | Idle median s (range) | Recorded s (one run, other jobs on the machine) |
| :-- | :-- | --: | --: |
| 2D, β-gal 4,452 | K 20 | 125.7 (125.0-125.7) | 123.4 |
| 2D, HCN1 39,352 | K 50 | 146.2 (145.3-148.0) | 136.4 |
| 2D, T20S 10,113 | K 50 | 138.0 (137.7-138.5) | 132.4 |
| 2D, β-gal 348,241 at 64 px | K 100 | 442.2 (441.6-442.2) | 431.6 |
| Ab initio, β-gal 4,452 | D2 | 207.2 (205.7-208.3) | 193.8 |
| Ab initio, HCN1 | C4 | 238.9 (234.9-240.5) | 218.0 |
| Ab initio, T20S | D7 | 569.1 (380.1-1,029.2) | 1,370.8 |
| Refinement, β-gal 4,452 | NU, D2 | 199.0 (197.7-199.6) | 195.8 |
| Refinement, T20S | NU, D7 | 349.9 (347.2-350.0) | 342.1 |
| Refinement, HCN1 | NU, C4 | 412.2 (410.4-414.1) | 431.0 |
| Refinement, CB1-Gi 90,992 | NU, C1 | 361.9 (302.9-364.6) | 312.2 |
| Refinement, β-gal 4,452 | homogeneous, D2 | 109.5 (109.4-109.9) | 100.7 |
| Refinement, T20S | homogeneous, D7 | 127.1 (125.1-127.4) | 127.4 |
| Refinement, HCN1 | homogeneous, C4 | 203.4 (203.0-226.8) | 210.8 |
| Refinement, CB1-Gi | homogeneous, C1 | 209.2 (203.8-211.1) | 194.8 |

- The recorded times were within -14 % to +5 % of the idle medians, 11 of the 14 shorter (the largest difference CB1-Gi
  NU, 312.2 against 361.9 s). The exception is
  T20S ab initio (1,370.8 s recorded, 569.1 s idle median), whose three idle runs themselves span 380-1,029 s: the spread
  is that of cryoSPARC's ab initio on this set.
- During the NU refinements the 1-minute load reached 8.9-11.1 from cryoSPARC's own threads (other processes used less
  than one core), which the gate allows.
- Not run again: the β-gal 153k homogeneous (374 s) and NU (1,456 s) refinements, the motion correction and CTF of
  the 20 T20S movies (235 s), and our sets; their times are the recorded single runs.
- The cryoSPARC / Celeris ratios of the per-set tables, "Matched wall times" and "Repeats on an idle machine" use the
  recorded runs; those of the summary use the idle medians.

### β-galactosidase, EMPIAR-10204 (4,452 particles, D2, model 6CVM)

The particles are RELION 5 tutorial's curated set, extracted by Celeris (box 256 at 1.244 Å/px). The start map is a
Celeris ab initio map. Both are imported into cryoSPARC. Band 4.0-3.0 Å.

*Common mask 1373.8 nm³; matched B -59.6 Å².*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 4.0-3.0 Å | cFAR | B auto | map-model FSC 0.5 | map-model mean 4.0-3.0 Å |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 101 s | 3.03 (3.03) | 3.62 | 4.14 | 0.398 | 0.87 | -59 | 3.15 | 0.651 |
| cryoSPARC NU (NU-filtered halves) | 196 s | 3.03 (3.02) | 3.54 | 3.98 | 0.425 | 0.88 | -62 | 3.15 | 0.653 |
| cryoSPARC reconstruct at NU poses | 15 s | 3.03 (3.03) | 3.58 | 4.08 | 0.417 | 0.88 | -61 | 3.15 | 0.659 |
| cryoSPARC homo after global + local CTF refine | - | 2.98 (2.98) | 3.54 | 4.08 | 0.434 | 0.88 | -57 | 3.03 | 0.677 |
| Celeris default | 35 s | 3.15 (3.13) | 3.62 | 3.88 | 0.388 | 0.88 | -59 | 3.19 | 0.628 |
| Celeris High resolution | 70 s | 3.03 (3.02) | 3.54 | 3.71 | 0.425 | 0.88 | -61 | 3.15 | 0.653 |
| Celeris default after CtfRefine | 13 + 36 s | 3.03 (3.01) | 3.54 | 3.84 | 0.429 | 0.89 | -56 | 3.15 | 0.664 |

| map | model refined into | cc_mask | cc_volume | cc_peaks | cc_box | q_mean | rama_favoured_pct | rama_outliers_pct | clash_score | bond_rmsz | angle_rmsz | rotamer outliers % |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | Celeris Sharpen, matched B, common mask | 0.861 | 0.849 | 0.821 | 0.836 | 0.575 | 97.25 | 0.20 | 0.03 | 0.32 | 0.53 | 0.09 |
| cryoSPARC homo | own sharpened map x common mask | 0.868 | 0.859 | 0.833 | 0.844 | 0.573 | 97.40 | 0.20 | 0.06 | 0.32 | 0.52 | 0.11 |
| cryoSPARC NU (NU-filtered halves) | Celeris Sharpen, matched B, common mask | 0.863 | 0.853 | 0.828 | 0.841 | 0.576 | 97.30 | 0.20 | 0.03 | 0.32 | 0.52 | 0.09 |
| cryoSPARC NU (NU-filtered halves) | own sharpened map x common mask | 0.867 | 0.857 | 0.831 | 0.839 | 0.576 | 97.42 | 0.20 | 0.03 | 0.32 | 0.52 | 0.09 |
| cryoSPARC reconstruct at NU poses | Celeris Sharpen, matched B, common mask | 0.862 | 0.852 | 0.826 | 0.839 | 0.576 | 97.23 | 0.20 | 0.03 | 0.32 | 0.53 | 0.06 |
| cryoSPARC reconstruct at NU poses | own sharpened map x common mask | 0.867 | 0.856 | 0.830 | 0.838 | 0.573 | 97.33 | 0.20 | 0.09 | 0.32 | 0.53 | 0.11 |
| cryoSPARC homo after global + local CTF refine | Celeris Sharpen, matched B, common mask | 0.860 | 0.847 | 0.816 | 0.829 | 0.585 | 97.28 | 0.20 | 0.03 | 0.33 | 0.53 | 0.03 |
| cryoSPARC homo after global + local CTF refine | own sharpened map x common mask | 0.868 | 0.858 | 0.832 | 0.842 | 0.582 | 97.37 | 0.20 | 0.03 | 0.32 | 0.53 | 0.06 |
| Celeris default | Celeris Sharpen, matched B, common mask | 0.864 | 0.856 | 0.833 | 0.845 | 0.566 | 97.37 | 0.20 | 0.03 | 0.32 | 0.53 | 0.09 |
| Celeris default | own sharpened map x common mask | 0.864 | 0.855 | 0.832 | 0.844 | 0.566 | 97.45 | 0.20 | 0.03 | 0.32 | 0.53 | 0.11 |
| Celeris High resolution | Celeris Sharpen, matched B, common mask | 0.865 | 0.855 | 0.831 | 0.843 | 0.576 | 97.42 | 0.22 | 0.03 | 0.32 | 0.53 | 0.09 |
| Celeris High resolution | own sharpened map x common mask | 0.862 | 0.851 | 0.825 | 0.836 | 0.578 | 97.37 | 0.20 | 0.06 | 0.32 | 0.53 | 0.03 |
| Celeris default after CtfRefine | Celeris Sharpen, matched B, common mask | 0.862 | 0.850 | 0.822 | 0.834 | 0.579 | 97.33 | 0.22 | 0.03 | 0.33 | 0.53 | 0.03 |
| Celeris default after CtfRefine | own sharpened map x common mask | 0.862 | 0.851 | 0.825 | 0.837 | 0.579 | 97.25 | 0.22 | 0.00 | 0.33 | 0.53 | 0.03 |

The CTF rows are cryoSPARC's global (9.8 s) and local (10.4 s) CTF refinement, followed by homogeneous refinement
(its time is not given). The Celeris row is CtfRefine (12.6 s) followed by Refine3D (35.7 s) with the defaults.

### 20S proteasome, EMPIAR-10025 (10,113 particles, D7, model 3J9I)

Band 3.6-2.9 Å. cryoSPARC's D7 frame is turned 180/14 = 12.9° about z from RELION's and Celeris's. Its maps are
therefore rotated into the common frame by interpolation. One such interpolation changes the map-model band mean by
at most 0.001 ("Common-mask rescore of the timed refinement maps" below).

*Common mask 4037.9 nm³; matched B -85.5 Å².*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 3.6-2.9 Å | cFAR | B auto | map-model FSC 0.5 | map-model mean 3.6-2.9 Å |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 127 s | 3.16 (3.15) | 3.54 | 3.83 | 0.223 | 0.90 | -80 | 3.41 | 0.379 |
| cryoSPARC NU (NU-filtered halves) | 342 s | 3.13 (3.12) | 3.44 | 3.68 | 0.275 | 0.89 | -87 | 3.35 | 0.386 |
| cryoSPARC reconstruct at NU poses | 21 s | 3.16 (3.14) | 3.54 | 3.79 | 0.228 | 0.90 | -82 | 3.41 | 0.381 |
| Celeris default | 102 s | 3.13 (3.11) | 3.47 | 3.54 | 0.270 | 0.90 | -86 | 3.41 | 0.379 |
| Celeris High resolution | 163 s | 3.10 (3.10) | 3.38 | 3.38 | 0.322 | 0.90 | -90 | 3.41 | 0.390 |

| map | model refined into | cc_mask | cc_volume | cc_peaks | cc_box | q_mean | rama_favoured_pct | rama_outliers_pct | clash_score | bond_rmsz | angle_rmsz | rotamer outliers % |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | Celeris Sharpen, matched B, common mask | 0.840 | 0.820 | 0.746 | 0.761 | 0.534 | 95.71 | 1.35 | 0.02 | 0.33 | 0.48 | 0.66 |
| cryoSPARC homo | own sharpened map x common mask | 0.835 | 0.814 | 0.735 | 0.748 | 0.539 | 95.80 | 1.40 | 0.02 | 0.33 | 0.48 | 0.72 |
| cryoSPARC NU (NU-filtered halves) | Celeris Sharpen, matched B, common mask | 0.840 | 0.821 | 0.759 | 0.771 | 0.535 | 95.74 | 1.35 | 0.02 | 0.33 | 0.48 | 0.68 |
| cryoSPARC NU (NU-filtered halves) | own sharpened map x common mask | 0.832 | 0.810 | 0.745 | 0.752 | 0.537 | 95.71 | 1.38 | 0.00 | 0.34 | 0.48 | 0.80 |
| cryoSPARC reconstruct at NU poses | Celeris Sharpen, matched B, common mask | 0.841 | 0.822 | 0.749 | 0.764 | 0.533 | 95.73 | 1.35 | 0.00 | 0.33 | 0.48 | 0.70 |
| cryoSPARC reconstruct at NU poses | own sharpened map x common mask | 0.831 | 0.809 | 0.731 | 0.743 | 0.535 | 95.73 | 1.38 | 0.00 | 0.34 | 0.48 | 0.82 |
| Celeris default | Celeris Sharpen, matched B, common mask | 0.840 | 0.821 | 0.761 | 0.771 | 0.534 | 95.63 | 1.35 | 0.00 | 0.33 | 0.48 | 0.66 |
| Celeris default | own sharpened map x common mask | 0.835 | 0.816 | 0.752 | 0.763 | 0.536 | 95.63 | 1.37 | 0.00 | 0.34 | 0.48 | 0.66 |
| Celeris High resolution | Celeris Sharpen, matched B, common mask | 0.843 | 0.825 | 0.774 | 0.780 | 0.539 | 96.10 | 1.81 | 0.00 | 0.35 | 0.49 | 0.70 |
| Celeris High resolution | own sharpened map x common mask | 0.827 | 0.807 | 0.745 | 0.755 | 0.542 | 95.64 | 1.38 | 0.02 | 0.33 | 0.48 | 0.62 |

### The angular-step hold

The Refine3D arms of HCN1, CB1 and β-gal 4.5k were run again without and with the step hold: a refinement that
starts from a map alone keeps its starting angular step until iteration 4 (the default).
Without it, fewer than 30 % of the poses move off the grid centre after the global search, so the step halves from
iteration 2 and the refinement settles in a worse optimum. Each data set was scored again in one common mask (values
differ slightly from the tables below, which used another mask). Times are Refine3D seconds on one RTX PRO 4000
Blackwell. β-gal and CB1 runs repeated bit for bit (three runs each); HCN1 repeats spread 0.469-0.473.

Map-model mean FSC in the top band (HCN1 and CB1 4.5-3.6 Å, β-gal 4.0-3.0 Å), with FSC 0.143 (interpolated) and time:

| Data set | cryoSPARC NU | cryoSPARC at NU poses | Celeris arm | Without the step hold | With the step hold |
| :-- | --: | --: | :-- | --: | --: |
| HCN1 | 0.680, 3.72 Å | 0.663 | default | 0.469, 4.38 Å, 77 s | 0.516, 4.34 Å, 76 s |
| | | | High resolution | 0.500, 4.29 Å, 97 s | 0.571, 4.06 Å, 99 s |
| | | | Membrane or flexible | 0.592, 3.92 Å, 112 s | 0.612, 3.84 Å, 112 s |
| CB1 | 0.486, 3.83 Å | 0.465 | default | 0.429, 4.15 Å, 114 s | 0.457, 4.09 Å, 113 s |
| | | | High resolution | 0.503, 4.00 Å, 142 s | 0.526, 3.95 Å, 140 s |
| | | | Membrane or flexible | 0.528, 3.87 Å, 160 s | 0.545, 3.85 Å, 160 s |
| β-gal 4.5k | 0.652, 3.01 Å | 0.658 | default | 0.661, 3.13 Å, 18 s | 0.643, 3.13 Å, 21 s |
| | | | High resolution | 0.667, 2.97 Å, 25 s | 0.670, 2.99 Å, 29 s |
| | | | Membrane or flexible | 0.653, 3.00 Å, 26 s | 0.654, 3.01 Å, 29 s |

- The step hold gains on 8 of 9 arms. The loss is β-gal default (-0.018), where the half-map FSC (band mean 0.396
  with the hold, 0.393 without), the resolution and the model's Q (0.5734 with, 0.5729 without) are equal or better.
- With the step hold, Celeris's best arms lead cryoSPARC NU on CB1 (0.545 vs 0.486) and β-gal (0.670 vs 0.652); on
  HCN1 NU is ahead (0.680 vs 0.612).
- A global orientation search in every iteration up to 10 (`global_iters` 10, 12 Å) gives HCN1 Membrane or flexible
  0.620 alone and 0.627 with the step hold, CB1 0.557 / 0.548, β-gal Membrane or flexible 0.652 / 0.630 and High
  resolution 0.656 / 0.632, at 1.4-1.6x the time; it is not the default.
- Where HCN1's remaining gap is: a reconstruction at cryoSPARC NU's poses scores 0.663, and a Celeris
  Membrane-or-flexible refinement started from those poses 0.643. Most of the gap is in finding the poses; a small
  part is drift away from good ones.

### HCN1, EMPIAR-10081 (39,352 particles, C4, model 5U6O)

Band 4.5-3.6 Å. The start map has the mirrored hand, so all maps are mirrored the same way before
docking.

*Common mask 1538.7 nm³; matched B -126.3 Å².*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 4.5-3.6 Å | cFAR | B auto | map-model FSC 0.5 | map-model mean 4.5-3.6 Å |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 210 s | 4.27 (4.23) | 6.93 | 6.66 | 0.100 | 0.83 | -131 | 4.06 | 0.508 |
| cryoSPARC NU (NU-filtered halves) | 431 s | 3.74 (3.73) | 4.21 | 4.27 | 0.354 | 0.94 | -146 | 3.70 | 0.679 |
| cryoSPARC reconstruct at NU poses | 24 s | 3.96 (3.92) | 4.32 | 4.75 | 0.291 | 0.93 | -124 | 3.74 | 0.663 |
| Celeris default | 203 s | 4.27 (4.24) | 6.93 | 6.16 | 0.086 | 0.82 | -108 | 4.06 | 0.477 |
| Celeris Membrane-or-flexible | 454 s | 4.01 (3.99) | 4.44 | 4.62 | 0.215 | 0.91 | -137 | 3.87 | 0.591 |
| Celeris High resolution | 365 s | 4.16 (4.14) | 6.28 | 4.62 | 0.136 | 0.83 | -108 | 3.96 | 0.536 |

| map | model refined into | cc_mask | cc_volume | cc_peaks | cc_box | q_mean | rama_favoured_pct | rama_outliers_pct | clash_score | bond_rmsz | angle_rmsz | rotamer outliers % |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | Celeris Sharpen, matched B, common mask | 0.800 | 0.779 | 0.591 | 0.710 | 0.362 | 97.74 | 0.21 | 0.28 | 0.32 | 0.47 | 0.00 |
| cryoSPARC homo | own sharpened map x common mask | 0.806 | 0.791 | 0.602 | 0.722 | 0.358 | 97.95 | 0.21 | 1.73 | 0.38 | 0.50 | 0.00 |
| cryoSPARC NU (NU-filtered halves) | Celeris Sharpen, matched B, common mask | 0.818 | 0.790 | 0.666 | 0.751 | 0.436 | 97.64 | 0.42 | 2.97 | 0.41 | 0.48 | 0.60 |
| cryoSPARC NU (NU-filtered halves) | own sharpened map x common mask | 0.803 | 0.771 | 0.650 | 0.739 | 0.435 | 97.32 | 0.42 | 0.28 | 0.33 | 0.44 | 0.30 |
| cryoSPARC reconstruct at NU poses | Celeris Sharpen, matched B, common mask | 0.809 | 0.780 | 0.660 | 0.746 | 0.427 | 97.69 | 0.42 | 3.38 | 0.41 | 0.49 | 0.15 |
| cryoSPARC reconstruct at NU poses | own sharpened map x common mask | 0.799 | 0.770 | 0.647 | 0.734 | 0.437 | 97.27 | 0.42 | 1.93 | 0.40 | 0.48 | 0.37 |
| Celeris default | Celeris Sharpen, matched B, common mask | 0.799 | 0.782 | 0.587 | 0.711 | 0.355 | 97.69 | 0.21 | 0.35 | 0.32 | 0.47 | 0.00 |
| Celeris default | own sharpened map x common mask | 0.803 | 0.789 | 0.597 | 0.719 | 0.346 | 97.64 | 0.21 | 0.55 | 0.32 | 0.47 | 0.00 |
| Celeris Membrane-or-flexible | Celeris Sharpen, matched B, common mask | 0.813 | 0.788 | 0.654 | 0.748 | 0.403 | 97.79 | 0.21 | 4.70 | 0.40 | 0.50 | 0.15 |
| Celeris Membrane-or-flexible | own sharpened map x common mask | 0.807 | 0.781 | 0.649 | 0.744 | 0.407 | 97.90 | 0.21 | 3.66 | 0.40 | 0.50 | 0.15 |
| Celeris High resolution | Celeris Sharpen, matched B, common mask | 0.801 | 0.776 | 0.592 | 0.718 | 0.383 | 97.74 | 0.32 | 4.14 | 0.39 | 0.51 | 0.00 |
| Celeris High resolution | own sharpened map x common mask | 0.807 | 0.786 | 0.603 | 0.724 | 0.375 | 97.79 | 0.21 | 4.63 | 0.39 | 0.51 | 0.00 |

For HCN1:
- Celeris's best arm (Membrane or flexible) reaches 4.01 Å on its raw halves. cryoSPARC NU's raw-half equivalent
  reaches 3.96 Å.
- By map-model FSC 0.5, Celeris reaches 3.87 Å and cryoSPARC NU 3.70 Å.
- A plain reconstruction at NU's poses, without the NU filter, already has a map-model mean of 0.663, against
  0.679 for NU and 0.591 for Celeris. Most of the gap is therefore in the poses, not the filter.

### CB1-Gi, EMPIAR-10288 (90,992 particles, C1, model 6N4B)

Imports of two cryoSPARC jobs. Band 4.5-3.6 Å. The start map has the mirrored hand.

*Common mask 842.2 nm³; matched B -118.1 Å².*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 4.5-3.6 Å | cFAR | B auto | map-model FSC 0.5 | map-model mean 4.5-3.6 Å |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 195 s | 4.20 (4.18) | 6.52 | 6.52 | 0.099 | 0.47 | -121 | 4.27 | 0.358 |
| cryoSPARC NU (NU-filtered halves) | 312 s | 3.87 (3.83) | 4.34 | 4.34 | 0.291 | 0.56 | -139 | 4.06 | 0.486 |
| cryoSPARC reconstruct at NU poses | 22 s | 3.93 (3.93) | 4.42 | 4.86 | 0.232 | 0.55 | -121 | 4.13 | 0.466 |
| Celeris default | 309 s | 4.13 (4.10) | 6.69 | 4.76 | 0.120 | 0.49 | -102 | 4.35 | 0.362 |
| Celeris Membrane-or-flexible | 656 s | 4.00 (3.98) | 4.42 | 4.59 | 0.231 | 0.54 | -120 | 4.13 | 0.444 |
| Celeris High resolution | 542 s | 4.00 (3.96) | 4.59 | 4.59 | 0.200 | 0.48 | -107 | 4.13 | 0.438 |

| map | model refined into | cc_mask | cc_volume | cc_peaks | cc_box | q_mean | rama_favoured_pct | rama_outliers_pct | clash_score | bond_rmsz | angle_rmsz | rotamer outliers % |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | Celeris Sharpen, matched B, common mask | 0.804 | 0.790 | 0.627 | 0.739 | 0.377 | 98.27 | 0.45 | 0.24 | 0.31 | 0.48 | 0.12 |
| cryoSPARC homo | own sharpened map x common mask | 0.814 | 0.802 | 0.637 | 0.752 | 0.371 | 98.18 | 0.45 | 0.24 | 0.31 | 0.48 | 0.24 |
| cryoSPARC NU (NU-filtered halves) | Celeris Sharpen, matched B, common mask | 0.805 | 0.794 | 0.680 | 0.767 | 0.414 | 98.46 | 0.36 | 0.12 | 0.30 | 0.47 | 0.24 |
| cryoSPARC NU (NU-filtered halves) | own sharpened map x common mask | 0.784 | 0.772 | 0.661 | 0.738 | 0.420 | 98.37 | 0.54 | 0.00 | 0.30 | 0.47 | 0.00 |
| cryoSPARC reconstruct at NU poses | Celeris Sharpen, matched B, common mask | 0.799 | 0.786 | 0.669 | 0.754 | 0.411 | 98.46 | 0.36 | 0.24 | 0.30 | 0.47 | 0.00 |
| cryoSPARC reconstruct at NU poses | own sharpened map x common mask | 0.783 | 0.768 | 0.654 | 0.730 | 0.415 | 98.37 | 0.54 | 0.12 | 0.30 | 0.47 | 0.24 |
| Celeris default | Celeris Sharpen, matched B, common mask | 0.792 | 0.779 | 0.607 | 0.725 | 0.383 | 98.37 | 0.45 | 0.35 | 0.31 | 0.47 | 0.12 |
| Celeris default | own sharpened map x common mask | 0.802 | 0.790 | 0.620 | 0.739 | 0.380 | 98.37 | 0.45 | 0.24 | 0.31 | 0.48 | 0.24 |
| Celeris Membrane-or-flexible | Celeris Sharpen, matched B, common mask | 0.796 | 0.784 | 0.667 | 0.756 | 0.401 | 98.37 | 0.54 | 0.12 | 0.30 | 0.47 | 0.12 |
| Celeris Membrane-or-flexible | own sharpened map x common mask | 0.794 | 0.783 | 0.666 | 0.754 | 0.401 | 98.27 | 0.54 | 0.12 | 0.30 | 0.47 | 0.12 |
| Celeris High resolution | Celeris Sharpen, matched B, common mask | 0.788 | 0.775 | 0.620 | 0.736 | 0.398 | 98.37 | 0.54 | 0.24 | 0.30 | 0.47 | 0.00 |
| Celeris High resolution | own sharpened map x common mask | 0.796 | 0.783 | 0.627 | 0.745 | 0.396 | 98.18 | 0.54 | 0.35 | 0.30 | 0.47 | 0.00 |

### Our set B (24k particles, C3, no public model)

All its cryoSPARC jobs were run for this comparison. The
cryoSPARC maps came out rotated 180° from the same pseudo-symmetric start, so every map is aligned by a global search.
Band 4.0-3.2 Å.

*Common mask 1218.2 nm³; matched B -50.1 Å²; no model.*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 4.0-3.2 Å | cFAR | B auto | map-model FSC 0.5 | map-model mean 4.0-3.2 Å |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 247 s | 3.38 (3.37) | 4.13 | 6.29 | 0.235 | 0.77 | -40 | - | - |
| cryoSPARC NU (NU-filtered halves) | 705 s | 3.22 (3.21) | 3.69 | 4.01 | 0.418 | 0.84 | -51 | - | - |
| cryoSPARC reconstruct at NU poses | 26 s | 3.27 (3.26) | 3.75 | 6.20 | 0.380 | 0.84 | -42 | - | - |
| Celeris default | 305 s | 3.41 (3.40) | 4.09 | 6.20 | 0.225 | 0.79 | -50 | - | - |
| Celeris High resolution | 749 s | 3.25 (3.24) | 3.86 | 4.22 | 0.341 | 0.82 | -56 | - | - |

### Our set C (38k particles, D2, no public model)

Band 6.0-4.6 Å. The rest of the chain was timed on this set as well (cryoSPARC vs Celeris): 2D 139 s vs 130 s, ab initio
206 s vs 104 s, multi-model refinement 466 s vs 96 s; cryoSPARC's 3D classification took 71 s and its 3D variability
296 s.

*Common mask 2880.9 nm³; matched B -249.9 Å²; no model.*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 6.0-4.6 Å | cFAR | B auto | map-model FSC 0.5 | map-model mean 6.0-4.6 Å |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 181 s | 5.20 (5.12) | 7.04 | 6.90 | 0.171 | 0.86 | -265 | - | - |
| cryoSPARC NU (NU-filtered halves) | 449 s | 4.83 (4.78) | 5.73 | 5.63 | 0.323 | 0.84 | -252 | - | - |
| cryoSPARC reconstruct at NU poses | 19 s | 4.83 (4.82) | 5.93 | 6.14 | 0.293 | 0.85 | -231 | - | - |
| Celeris default | 179 s | 5.63 (5.54) | 7.19 | 6.50 | 0.132 | 0.83 | -274 | - | - |
| Celeris High resolution | 311 s | 4.83 (4.81) | 6.90 | 5.83 | 0.247 | 0.85 | -194 | - | - |

### Our set A (157k particles, C3, box 256 at 1.598 Å/px, no public model)

The cryoSPARC jobs (NU, homogeneous, reconstruct) ran on one RTX PRO 4000. The Celeris
default refinement ran on the same GPU model.

The Celeris High resolution arm did not fit the 64 GB host memory cap of that workstation. It
ran instead on another computer (one RTX 4500 Ada, same Celeris version), for quality only; the table gives no time
for it. Set A's particle stacks were deleted after version 1, so none of its arms can be run or timed again with
the same particles. The
Celeris maps sit 180° from the cryoSPARC ones about an axis off the grid axes, so they are interpolated into the
common frame. Every resolution here is close to the box's Nyquist (3.20 Å), so the band mean (3.8-3.25 Å) is the
number that separates the maps.

*Common mask 1252.7 nm³; matched B -74.4 Å²; no model.*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 3.8-3.25 Å | cFAR | B auto |
|---|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 323 s | 3.27 (3.25) | 3.82 | 4.09 | 0.378 | 0.54 | -56 |
| cryoSPARC NU (NU-filtered halves) | 498 s | 3.22 (3.22) | 3.35 | 3.59 | 0.639 | 0.70 | -80 |
| cryoSPARC reconstruct at NU poses | 29 s | 3.25 (3.23) | 3.44 | 4.01 | 0.567 | 0.69 | -68 |
| Celeris default | 1282 s | 3.25 (3.22) | 3.79 | 3.82 | 0.370 | 0.53 | -79 |
| Celeris High resolution (RTX 4500 Ada; quality only) | - | 3.22 (3.20) | 3.53 | 3.56 | 0.482 | 0.64 | -76 |

- The Celeris default ties cryoSPARC's homogeneous refinement on the half maps (band 0.370 vs 0.378) and takes 4.0×
  as long. That time is version 1, without the fused projection and insertion kernels and the 8-bit particle store;
  between version 1 and version 3 the default refinement of β-gal 153,345 (more particles, a larger box) went from
  1707 s to 449.8 s on the same card ("Large set on one card"). Set A could not be timed again (stacks deleted).
- cryoSPARC NU is ahead of the Celeris High resolution arm. Its raw halves at the NU poses give 0.567 against 0.482.

### β-galactosidase, EMPIAR-10204, large set (153,345 particles at 320 px, 1.245 Å/px, D2, model 6CVM)

Celeris picked and extracted these particles from the full EMPIAR-10204 movies; cryoSPARC imported them. The start
map is a Celeris ab initio map. Band 3.2-2.6 Å. Only the default refinement of Celeris is compared on this set (see
"Not part of this comparison").

*Common mask 1430.8 nm³; matched B -93.7 Å².*

| map | time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 3.2-2.6 Å | cFAR | B auto | map-model FSC 0.5 | map-model mean 3.2-2.6 Å |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | 374 s | 2.71 (2.69) | 2.99 | 3.32 | 0.382 | 0.92 | -93 | 2.77 | 0.592 |
| cryoSPARC NU (NU-filtered halves) | 1456 s | 2.65 (2.64) | 2.93 | 3.14 | 0.440 | 0.92 | -96 | 2.75 | 0.598 |
| cryoSPARC reconstruct at NU poses | 55 s | 2.65 (2.65) | 2.93 | 3.29 | 0.422 | 0.92 | -94 | 2.77 | 0.590 |
| Celeris default | 1707 s | 2.69 (2.68) | 2.97 | 3.19 | 0.381 | 0.92 | -92 | 2.82 | 0.541 |

| map | model refined into | cc_mask | cc_volume | cc_peaks | cc_box | q_mean | rama_favoured_pct | rama_outliers_pct | clash_score | bond_rmsz | angle_rmsz | rotamer outliers % |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cryoSPARC homo | Celeris Sharpen, matched B, common mask | 0.857 | 0.843 | 0.820 | 0.831 | 0.632 | 97.47 | 0.20 | 0.00 | 0.29 | 0.52 | 0.00 |
| cryoSPARC homo | own sharpened map x common mask | 0.857 | 0.841 | 0.815 | 0.821 | 0.635 | 97.35 | 0.25 | 0.00 | 0.29 | 0.51 | 0.03 |
| cryoSPARC NU (NU-filtered halves) | Celeris Sharpen, matched B, common mask | 0.860 | 0.848 | 0.828 | 0.837 | 0.639 | 97.35 | 0.27 | 0.00 | 0.33 | 0.54 | 0.03 |
| cryoSPARC NU (NU-filtered halves) | own sharpened map x common mask | 0.855 | 0.841 | 0.817 | 0.817 | 0.641 | 97.40 | 0.29 | 0.00 | 0.33 | 0.54 | 0.00 |
| cryoSPARC reconstruct at NU poses | Celeris Sharpen, matched B, common mask | 0.857 | 0.845 | 0.824 | 0.832 | 0.639 | 97.45 | 0.27 | 0.00 | 0.33 | 0.54 | 0.03 |
| cryoSPARC reconstruct at NU poses | own sharpened map x common mask | 0.853 | 0.839 | 0.814 | 0.814 | 0.640 | 97.42 | 0.29 | 0.00 | 0.34 | 0.54 | 0.03 |
| Celeris default | Celeris Sharpen, matched B, common mask | 0.859 | 0.846 | 0.823 | 0.834 | 0.635 | 97.45 | 0.27 | 0.00 | 0.33 | 0.53 | 0.06 |
| Celeris default | own sharpened map x common mask | 0.860 | 0.847 | 0.825 | 0.837 | 0.635 | 97.33 | 0.29 | 0.00 | 0.33 | 0.53 | 0.03 |

By half maps, the Celeris default map ties cryoSPARC's homogeneous refinement: 2.69 vs 2.71 Å, band 0.381 vs 0.382.
Against the docked model it is behind: map-model mean 0.541 vs 0.592. After the model is refined into each map the
two score the same (CC_mask 0.859 vs 0.857, Q 0.635 vs 0.632). This Celeris run (version 1, without the fused refinement
kernels) took 4.6× as long as cryoSPARC's homogeneous refinement; version 3 without `large_set`
takes 449.8 s on the same card (406.7 s with it) and scores 0.597
against cryoSPARC's 0.591 with one placement of the model for both maps ("Large set on one card").

### 2D classification

Both programs ran with their defaults and the same K. Each class's quality is the FRC 0.143 of odd / even half-set
averages rebuilt from the written alignments, with at most 500 particles per class (set D: 300; β-gal 4.5k: 1,000)
and the same mask diameter. Lower FRC values (Å) are better; for band FRC, higher is
better.

| Data set | K | Program | Time | FRC 0.143, population-weighted mean | median | best class | mean FRC 20 Å-Nyquist | effective classes |
| :-- | --: | :-- | --: | --: | --: | --: | --: | --: |
| β-gal 4,452 | 20 | cryoSPARC | 123 s | 10.9 Å | | | 0.081 | |
| | | Celeris | 26 s | 8.3 Å | | | 0.138 | |
| HCN1 39,352 | 50 | cryoSPARC | 136 s | 9.4 Å | 9.2 Å | 8.1 Å | 0.118 | 30.7 |
| | | Celeris | 90 s | 10.0 Å | 9.8 Å | 8.3 Å | 0.105 | 46.9 |
| T20S 10,113 | 50 | cryoSPARC | 132 s | 6.4 Å | 13.5 Å | 2.9 Å | 0.246 | 6.8 |
| | | Celeris | 147 s | 8.9 Å | 8.9 Å | 6.5 Å | 0.139 | 44.9 |
| β-gal 348,241 (64 px, Nyquist 10 Å) | 100 | cryoSPARC | 432 s | 11.1 Å | 10.3 Å | 10.0 Å | 0.590 | 67.3 |
| | | Celeris | 430 s | 11.8 Å | 11.4 Å | 10.0 Å | 0.555 | 92.3 |
| our set D 283,498 | 50 | cryoSPARC | 214 s | 16.3 Å | 15.4 Å | 8.4 Å | 0.207 | |
| | | Celeris | 62 s | 15.2 Å | 14.5 Å | 13.8 Å | 0.053 | |

The Celeris rows above were run without a particle diameter, so Class2D used its automatic mask (1.25 x 60 % of the
box: 239 Å on β-gal 4,452, 250 Å on HCN1, 284 Å on T20S), larger than the scoring mask. Rerun on the same stacks with
the scoring mask's diameter as Class2D `diameter_a` and cryoSPARC's number of classes (means of three seeds; times not
measured on an idle machine, so none are given): β-gal 4,452 7.86 Å (band FRC 0.147), HCN1 9.36 Å (0.126), T20S 6.68 Å
(0.226; median class 6.80 Å against cryoSPARC's 13.53 Å, best class 5.40 against 2.94 Å). Celeris is then ahead on
β-gal and level on HCN1 and T20S, where cryoSPARC's few large classes still give the finest single class. The
348,241-particle set was not rerun.

### Ab initio

Each ab initio map is aligned to the same set's final cryoSPARC NU map (global search, both hands) and compared by
FSC; the deposited model is docked into it. Both programs used their defaults and
the published symmetry. cryoSPARC's ab initio ran at its default maximum resolution of 12 Å (`abinit_max_res` 12.0 in
each job.json, records/jobs/cryosparc-P2/J66, J99 and J101), and Celeris's InitialModel to the Nyquist limit of its
working box. The cryoSPARC values near 12 Å reflect that limit, not what its ab initio reaches with a higher one, so
these resolutions are not a comparison of map quality; the times are compared. In version 1, Celeris's InitialModel ran from the particles through its own 2D classes; that 2D time is
listed separately where it is known.

| Data set | Program | Time | FSC 0.5 vs final map (masked) | Nyquist of its box | model cc after docking |
| :-- | :-- | --: | --: | --: | --: |
| β-gal 4,452, D2 | cryoSPARC | 194 s | 12.3 Å (11.8) | 5.0 Å | 0.65 |
| | Celeris | 21 s (+ 26 s 2D) | 5.7 Å (5.6) | 5.7 Å | 0.92 |
| HCN1, C4 | cryoSPARC | 218 s | 11.5 Å (11.5) | 5.2 Å | 0.66 |
| | Celeris | 100 s | 5.8 Å (5.8) | 5.7 Å | 0.77 |
| T20S, D7 | cryoSPARC | 1371 s | 126 Å (126) | 5.9 Å | 0.19 |
| | Celeris | 78 s | 95 Å (63) | 5.7 Å | 0.23 |

On T20S, neither of these two runs matches the final map. The shared start map of the T20S refinements came
from another Celeris InitialModel run on the same particles, at box 64 and 5.27 Å/px. Scored the same way, that
map reaches FSC 0.5 of 10.5 Å against the final map, with a model cc of 0.88. So Celeris's T20S ab initio succeeds
on some runs and fails on others; one run per program is not enough to rank them on this set.

### Motion correction and CTF, EMPIAR-10025 (20 movies)

The movies are super-resolution at 0.6575 Å/px. Both programs binned them to 1.315 Å/px.
- cryoSPARC: patch motion (181 s) + patch CTF (54 s), after import.
- Celeris: one MotionCtf job (78 s).

Per micrograph, matched by name:

| | |
| :-- | :-- |
| Mean defocus, Celeris − cryoSPARC | median +5 Å, median absolute 9 Å, largest 27 Å (defocus 12,000-22,000 Å) |
| Astigmatism | median 193 Å (Celeris) vs 192 Å (cryoSPARC), median absolute difference 12 Å |
| CTF fit resolution | 3.55 Å (Celeris) vs 3.17 Å (cryoSPARC), each by its own definition, so not comparable |

### Matched wall times

Every job of the comparison was timed again from its records, both programs on the same boundaries.
Three intervals are given, in seconds:
- **Outer**: from the request to the last output written. cryoSPARC: `queued_at` to `completed_at`. Celeris: the job's
  creation in the project catalog (the harness made each job after its inputs had finished) to `run_finished` (the
  status finished, after every output file).
- **Process**: from the start of the job's process to the same end. cryoSPARC: `started_at` to `completed_at`.
  Celeris: `run_started` (set when the scheduler starts the job's process, so Python imports count) to `run_finished`.
  These are the times used everywhere else on this page.
- **Internal** (Celeris only): the algorithm's own logged time. Class2D: the "[done] N iterations in X s" line.
  Refine3D and InitialModel: from the log line "particles loaded" to the line "final resolution" (1 s resolution). It
  leaves out the process start, reading the particles, the final FSC, sharpening, local resolution and writing.

The Celeris `seconds` of a finished job is not the refinement function's own timer: when the job finishes, it is
replaced by the time since the job's process started. For every job
below with a kept record, `seconds` equals `run_finished - run_started` within 0.1 s. For example, the HCN1
refinement started its process at 21:24:47, finished reading the 39,352 particles at
21:24:51, ended its global search at 21:24:57, reported the final FSC at 21:27:45 and finished sharpening and local
resolution at 21:27:50: 183.2 s, the time this page gives.

The outer time is taken from the job's creation in the project catalog. The β-galactosidase 348k and 153k rows and
the movie row are version 3 runs: the records of their version 1 runs kept only the process time (version 1: 430, 1707
and 78 s). The CB1-Gi row is the version 3 run with the median time of "CB1-Gi, Membrane or flexible, version 3" (the
version 2 run of this row, 323.6 s, is not used: its machine's load was not logged). The 348k row is the run with the median time of three on an idle machine ("Repeats on an idle machine"); the 153k row is the run with the median time
of three on an idle machine ("Large set on one card"); the movie row is the run with the median time of a second set of
three MotionCtf runs on an idle machine (64.5, 66.8 and 67.0 s). MotionCtf has no internal time of the kind defined
above.

| Row | Celeris outer | Celeris process | Celeris internal | cryoSPARC outer | cryoSPARC process |
| :-- | --: | --: | --: | --: | --: |
| 2D, β-gal 4,452, K 20 | 28.0 | 25.7 | 23.4 | 125.8 | 123.4 |
| 2D, HCN1 39,352, K 50 | 90.1 | 90.0 | 87.2 | 139.4 | 136.4 |
| 2D, T20S 10,113, K 50 | 146.8 | 146.8 | 144.3 | 134.5 | 132.4 |
| 2D, β-gal 348,241 at 64 px, K 100 (version 3) | 441.4 | 441.1 | 425.3 | 434.4 | 431.6 |
| Ab initio + its 2D, β-gal, D2 | 48.7 | 46.2 | 38.4 | 196.9 | 193.8 |
| Ab initio + its 2D, HCN1, C4 | 191.4 | 190.2 | 179.2 | 220.3 | 218.0 |
| Refinement, β-gal 4,452: High resolution vs NU | 30.1 | 28.9 | 23.0 | 198.1 | 195.8 |
| Refinement, T20S: High resolution vs NU | 163.2 | 163.1 | 155.0 | 345.1 | 342.1 |
| Refinement, HCN1: Membrane or flexible vs NU | 183.3 | 183.2 | 174.0 | 433.8 | 431.0 |
| Refinement, CB1-Gi: Membrane or flexible vs NU (version 3) | 380.1 | 378.7 | 367 | 315.3 | 312.2 |
| Refinement, β-gal 153,345, defaults vs homogeneous (version 3) | 450.6 | 449.8 | 428 | 376.7 | 373.8 |
| β-gal 153,345, cryoSPARC NU | - | - | - | 1459.3 | 1456.4 |
| Motion + CTF, 20 T20S movies (version 3) | 68.0 | 66.8 | - | 243.5 | 235.4 |

- The outer time exceeds the process time by 0.0-2.3 s per Celeris job and by 2.1-5.0 s per cryoSPARC job (the
  cryoSPARC import of the 20 movies, 19.9 s, is not counted, as the Celeris row counts MotionCtf only). On the
  outer boundary the time ratios move by 0.4-6.4 %; the largest change is the shortest job, 2D of β-gal 4,452 (4.8x
  on the process boundary, 4.5x on the outer one).
- The Celeris internal time is 2.3-14.6 s (2-20 %) shorter than its process time; the difference is reading the
  particles, the final FSC, sharpening and local resolution.
- The β-galactosidase 4.5k refinement row is the High resolution preset with the step hold ("The angular-step hold"
  above); the T20S, HCN1 and CB1-Gi rows are the final preset runs.

### Common-mask rescore of the timed refinement maps

Scored without refining the model, with one docking (commands under "Commands"). The common mask of a row is made from that row's maps
only. Map-model values are given two ways: the model docked into each map separately (as in the tables above), and
one placement for both maps (the model docked once into the mean of the row's maps, sharpened at the matched B).
Each is computed in the model mask (as above) and in the common solvent mask.

**HCN1** (band 4.5-3.6 Å; common mask of the two maps, 1551 nm³; matched B -125.3 Å²):

| map | process time | FSC 0.143 (interp.) | mean FSC 4.5-3.6 Å | map-model, docked per map: model mask / common mask | one placement: model mask / common mask |
| :-- | --: | --: | --: | --: | --: |
| cryoSPARC NU (NU-filtered halves) | 431 s | 3.74 (3.725) | 0.352 | 0.679 / 0.609 | 0.680 / 0.609 |
| Celeris Membrane or flexible | 183 s | 3.74 (3.715) | 0.373 | 0.658 / 0.582 | 0.652 / 0.578 |

With cryoSPARC's reconstruction at the NU poses in the mask as well (1550 nm³), the two maps above keep the same
values to 0.001, and the reconstruction gives 3.96 Å (3.931), band 0.288, map-model 0.663 / 0.551 (one placement
0.658 / 0.547). The timed Celeris refinement thus gives 3.72 Å (interpolated, common mask), map-model 0.658, 183 s.

**CB1-Gi** was not rescored: the maps of the timed run were not kept. CB1-Gi refinements of version 2 repeated bit
for bit ("The angular-step hold" above). The row was run again with version 3 instead ("CB1-Gi, Membrane or flexible,
version 3" below), whose repeats are not bit-identical (half maps correlate at 0.981-0.983) but score the same.

**T20S, the 12.9° interpolation.** The maps of the timed T20S run were not kept either; the test used another Celeris
T20S refinement from the same particles and start map (3.13 Å), with cryoSPARC NU and the reconstruction at its poses
(band 3.6-2.9 Å; model 3J9I docked per map):

| map | frame | interpolated | FSC 0.143 (interp.) | mean FSC 3.6-2.9 Å | map-model, model mask / common mask |
| :-- | :-- | :-- | --: | --: | --: |
| cryoSPARC NU | Celeris | yes | 3.13 (3.123) | 0.2609 | 0.3865 / 0.3234 |
| cryoSPARC NU | cryoSPARC | no | 3.13 (3.125) | 0.2580 | 0.3861 / 0.3219 |
| Celeris | Celeris | no | 3.16 (3.136) | 0.2326 | 0.3761 / 0.3017 |
| Celeris | cryoSPARC | yes | 3.13 (3.125) | 0.2492 | 0.3761 / 0.3096 |

The two frames have different masks (4691 and 4649 nm³). A control in one mask rotates each map by one D7 symmetry
operation (2π/7 about z, with the same interpolation, `voltools.transform_map`), which leaves it in its own frame.
Before → after that rotation: Celeris 3.116 → 3.114 Å (interpolated crossing), band 0.2713 → 0.2734, map-model
0.3756 → 0.3747; cryoSPARC NU 3.129 → 3.127 Å, band 0.2478 → 0.2510, map-model 0.3857 → 0.3851.

- One interpolation into the common frame changes the map-model band mean by at most 0.001 and does not lower the
  half-map FSC; it raised the band mean by 0.002-0.017. The T20S difference of 0.390 vs 0.386 is therefore not an
  interpolation effect, and it is below the 0.004 by which repeats of one job differ.
- The choice of mask moves these numbers more than the interpolation: the same Celeris map gives a band mean of 0.233
  in the three-map mask and 0.271 in the two-map mask, which is why each row needs one mask for both of its maps.

### Re-run with version 3

The Celeris side of the 2D rows (β-galactosidase 4,452 and 348,241, T20S, HCN1) and of the ab initio and refinement
rows of β-galactosidase 4,452, T20S and HCN1 was run again with version 3. The inputs were the
same: the same particle stacks (every slice named in the .star files that cryoSPARC imported is present), the same
start maps, the published symmetry and the same K. The arms were the same: defaults, and the preset of each refinement
row (High resolution; Membrane or flexible on HCN1). Each job ran alone on one RTX PRO 4000 Blackwell of the same
workstation, under the 64 GB memory cap and the GPU ledger. Scoring was the same as above (2D class averages, ab
initio against the NU map, refinements in one common mask without refining the model). The cryoSPARC results are
those recorded above.
CB1-Gi and the β-galactosidase 153,345 default refinement were run again separately and are not part of this section
("CB1-Gi, Membrane or flexible, version 3"; "Large set on one card").

**Conditions.** During every job of this re-run other jobs loaded the workstation's CPUs (1-minute load average
74-114 on its 32 hardware threads). No other program used the job's GPU while it ran. These runs give map quality
only; times come from three repeats on an idle machine (below).

**Defaults that differ between the versions.** Every row ran with each version's defaults, so these differences are
part of the comparison:

| Job | Version 1 | Version 3 |
| :-- | :-- | :-- |
| Class2D | K as given | at least 250 particles per class (`min_per_class`): β-gal 4,452 ran with 17 classes for K 20, T20S with 40 for K 50 |
| Class2D | duplicates kept | duplicates removed before the half split (`keep_duplicates` off): T20S 10,074 of 10,113 particles |
| Class2D | - | a noise null after the classification (each image and a phase-randomised copy scored against the other half's classes): 2-12 s |
| InitialModel | grows from the 2D classes it is given | grows from the particles (`start` auto): 80 projection-matching rounds to 10 Å, three random starts, the best kept by held-out particles; the 2D classes it is given are not used |
| Refine3D | no local regularisation | local regularisation of the references (`local_reg`), and the micelle / flexible-part check (`membrane` auto) |
| Refine3D | the angular step may halve from iteration 2 | from a map alone, the starting step is held until iteration 4 ("The angular-step hold") |
| High resolution | marginalisation over 4 poses, density-modified references, contrast scale per particle, MTF | in addition: a soft final iteration, noise spectra per micrograph, mask edges that tighten with the resolution, Ewald correction when a CtfRefine measured it |
| Membrane or flexible | High resolution + a reference filter since removed | local regularisation with the micelle weighted down (mask floor 0.6), a 2× alignment band, noise per micrograph, mask edges that tighten, the soft final iteration |

**Map quality.** Refinements: corrected masked FSC 0.143 (interpolated crossing) and the docked model's mean FSC over
the band, in one common mask of the row's two maps (cryoSPARC's and the version 3 map, as in "Common-mask rescore
of the timed refinement maps"). The recorded Celeris values are those of the tables above (another mask), so the
cryoSPARC map is listed in both masks.

| Row | cryoSPARC, as recorded (in the version 3 mask) | Celeris version 1 (or 2 ¹) | Celeris version 3 |
| :-- | :-- | :-- | :-- |
| 2D β-gal 4,452, K 20: FRC 0.143 (population-weighted), band FRC | 10.9 Å, 0.081 | 8.3 Å, 0.138 | 8.1 Å, 0.146 (17 classes) |
| 2D HCN1 39,352, K 50 | 9.4 Å, 0.118 | 10.0 Å, 0.105 | 10.0 Å, 0.102 |
| 2D T20S 10,113, K 50 | 6.4 Å, 0.246 (6.6 Å, 0.248 scored again) | 8.9 Å, 0.139 | 8.5 Å, 0.157 (40 classes) |
| 2D β-gal 348,241 at 64 px, K 100 | 11.1 Å, 0.590 | 11.8 Å, 0.555 | 11.8 Å, 0.549 |
| Ab initio β-gal, D2: FSC 0.5 against the NU map (masked), model cc; cryoSPARC at its default 12 Å maximum resolution | 12.3 Å (11.8), 0.65 | 5.7 Å (5.6), 0.92 | 5.7 Å (5.6), 0.92 |
| Ab initio HCN1, C4 | 11.5 Å (11.5), 0.66 | 5.8 Å (5.8), 0.77 | 5.9 Å (5.8), 0.77 |
| Ab initio T20S, D7 | 126 Å (126), 0.19 | 95 Å (63), 0.23 | 5.7 Å (5.7), 0.84 |
| Refinement β-gal, defaults vs homogeneous, 4.0-3.0 Å: FSC 0.143, map-model | 3.03 Å, 0.651 (3.03 Å, 0.652) | 3.13 Å, 0.628 | 3.13 Å, 0.669 |
| Refinement β-gal, High resolution vs NU | 3.01 Å, 0.652 (3.01 Å, 0.651) | 2.99 Å, 0.670 ¹ | 2.98 Å, 0.661 |
| Refinement T20S, defaults vs homogeneous, 3.6-2.9 Å | 3.15 Å, 0.379 (3.15 Å, 0.381) | 3.11 Å, 0.379 | 3.13 Å, 0.375 |
| Refinement T20S, High resolution vs NU | 3.12 Å, 0.386 (3.12 Å, 0.386) | 3.10 Å, 0.390 | 3.08 Å, 0.391 |
| Refinement HCN1, defaults vs homogeneous, 4.5-3.6 Å | 4.23 Å, 0.508 (4.25 Å, 0.509) | 4.24 Å, 0.477 | 3.79 Å, 0.655 |
| Refinement HCN1, Membrane or flexible vs NU | 3.73 Å, 0.679 (3.73 Å, 0.680) | 3.72 Å, 0.658 ¹ (3.71 Å, 0.658) | 3.63 Å, 0.701 |

¹ The preset rows of version 2; the other Celeris values of that column are version 1 (the tables above, each in
its own common mask).

- The cryoSPARC NU rows are NU-filtered halves (see "How it was measured"). The recorded HCN1 map, scored in the
  same mask as the version 3 map and cryoSPARC's, gives the values in brackets. The recorded β-gal and T20S maps were
  not kept.
- Version 1, run again on β-gal and scored in one mask with the version 3 map and cryoSPARC's: defaults
  3.13 Å, map-model 0.628, the recorded value (version 3: 3.13 Å, 0.669; cryoSPARC 3.03 Å, 0.652); High resolution
  3.01 Å, 0.665 (recorded 3.02 Å, 0.653 in another mask; version 3: 2.98 Å, 0.661; cryoSPARC NU 3.01 Å, 0.651).
- Docked once into the mean of the two maps instead of per map, the map-model values move by at most 0.021 (β-gal
  defaults 0.648 vs cryoSPARC 0.641; HCN1 defaults 0.666 vs 0.516; HCN1 Membrane or flexible 0.694 vs 0.680) and
  keep the order of every row.
- Map quality: the version 3 defaults are level with cryoSPARC's homogeneous refinement on β-gal (map-model 0.669 vs
  0.652) and T20S (0.375 vs 0.381), and ahead on HCN1 (0.655 vs 0.509; 3.79 vs 4.25 Å): the run found the micelle
  (27.5 % of the solvent mask with density without signal at iteration 5) and turned on the membrane settings. The
  presets are level with cryoSPARC NU on β-gal (0.661 vs 0.651) and T20S (0.391 vs 0.386) and ahead on HCN1 (0.701 vs
  0.680; 3.63 vs 3.73 Å), where version 2 was behind (0.658).
- 2D: the version 3 class averages of β-gal 4,452 and T20S are sharper than version 1's, HCN1's and β-gal 348k's
  equal. Without a particle diameter cryoSPARC's are sharper on HCN1 and T20S; with the diameter given (see "2D
  classification") Celeris is level on both and ahead on β-gal 4,452.
- Ab initio: the version 3 T20S map is usable (FSC 0.5 against the final map 5.7 Å, model cc 0.84), version 1's
  was not. β-gal and HCN1 are the same in both versions; all three Celeris values lie at the Nyquist limit of the working box (5.7-5.9 Å) and are bounds.

Times measured under that load are not used. A first timing pass in a window with a 1-minute load average of 3-11
was not used either; every Celeris time of this page comes from the repeats on an idle machine below (and, for CB1-Gi
and the 153,345-particle set, from their own sections).

- The maps of that window are the maps of the loaded runs: the 2D jobs gave the same class and in-plane angle for
  every particle; the β-gal and T20S refinements and the β-gal ab initio map agree to float rounding; the HCN1
  refinements score 3.78 Å, map-model 0.652 (defaults) and 3.63 Å, 0.701 (Membrane or flexible), against 3.79 Å,
  0.655 and 3.63 Å, 0.701 under load (same masks); the T20S ab initio map came out in the other hand (the hand is
  arbitrary) with the same FSC 0.5 against the final map (5.65 Å) and model cc (0.84), HCN1's with 5.94 Å and 0.77.

**Repeats on an idle machine.** Three runs of every short job of the table with version 3 (same defaults), in one
night. Before each job the machine had to be idle: the 1-minute load
average below 8 in every 10-s sample of the 5 minutes before, no program on the job's RTX PRO 4000 and no other
benchmark run (the CB1-Gi end-to-end timing has priority). A run counts when no other program used its GPU during the
job; three runs that did not (another program on the GPU, or a run made while the gate was being tightened) were run
again and are not counted. Times on the process boundary; load: the 1-minute load average during the job, including
the job's own threads. cryoSPARC / Celeris uses the median.

| Row | cryoSPARC, as recorded (one run, other jobs on the machine) | Celeris: median (range), 3 runs | load during the jobs | cryoSPARC / Celeris: median (range) |
| :-- | --: | --: | --: | --: |
| 2D β-gal 4,452, K 20 | 123.4 | 33.1 (31.0-39.8) | 2.1-4.5 | 3.7 (3.1-4.0) |
| 2D HCN1 39,352, K 50 | 136.4 | 106.2 (104.8-106.6) | 2.6-4.0 | 1.28 (1.28-1.30) |
| 2D T20S 10,113, K 50 | 132.4 | 136.1 (135.8-141.6) | 2.5-3.5 | 0.97 (0.94-0.97) |
| 2D β-gal 348,241 at 64 px, K 100 ² | 431.6 | 441.1 (440.3-441.1) | 0.8-2.9 | 0.98 (0.98-0.98) |
| Ab initio β-gal ¹ | 193.8 | 87.6 (84.9-96.6) | 2.6-4.9 | 2.2 (2.0-2.3) |
| Ab initio HCN1 ¹ | 218.0 | 136.9 (134.4-138.0) | 2.8-4.0 | 1.59 (1.58-1.62) |
| Ab initio T20S ¹ | 1371 | 153.2 (152.3-154.6) | 3.1-4.5 | 8.9 (8.9-9.0) |
| Refinement β-gal, defaults vs homogeneous | 101 | 44.5 (34.1-44.6) | 3.0-4.1 | 2.3 (2.3-3.0) |
| Refinement β-gal, High resolution vs NU | 195.8 | 52.7 (49.2-56.8) | 2.7-4.0 | 3.7 (3.4-4.0) |
| Refinement T20S, defaults vs homogeneous | 127 | 67.5 (63.3-78.2) | 3.1-3.2 | 1.9 (1.6-2.0) |
| Refinement T20S, High resolution vs NU | 342.1 | 100.0 (93.1-106.9) | 2.7-4.8 | 3.4 (3.2-3.7) |
| Refinement HCN1, defaults vs homogeneous | 210 | 108.1 (107.4-122.3) | 2.7-4.0 | 1.9 (1.7-2.0) |
| Refinement HCN1, Membrane or flexible vs NU | 431.0 | 220.6 (220.1-223.0) | 2.9-6.8 | 1.95 (1.93-1.96) |

¹ InitialModel starts from the particles and does not use 2D classes. With the median 2D time of the same
set added: β-gal 120.7 s (cryoSPARC / Celeris 1.6), HCN1 243.1 s (0.90), T20S 289.3 s (4.7). ² Run separately
(version 3, revision 3a) under a stricter gate: no process on any of the workstation's GPUs in the 5 minutes
before a job. A first run (443.6 s) is not counted: another session's job ran on another GPU during its first 50 s.
Every run gave every particle the same class and in-plane angle as the run whose class averages are scored (FRC
11.8 Å).

- Run-to-run spread (range over median): 27 % on β-gal 2D, 24 % on the β-gal default refinement, 22 % on the T20S
  default refinement, 1-14 % on the other rows.
- Maps: the repeats give the same resolutions as the other runs of version 3 (β-gal defaults 3.046 Å and High
  resolution 2.949 Å in all three; HCN1 Membrane or flexible 3.617-3.619 Å; ab initio 5.79, 5.94 and 5.83 Å), and the
  β-gal High resolution half map correlates with the loaded run's at 0.99996-1.00000. One T20S default refinement
  ended at 2.954 Å against 3.063 Å in the other two runs.

**Time and quality from the same run.** For each row, the repeat with the median time, scored as the tables are:
2D with the same diameters and particles per class as "2D classification", ab initio against the set's cryoSPARC NU
map, refinements in a common mask of that map and the row's cryoSPARC map, with the model docked per map.
cryoSPARC's values are from the same scoring.

| Row | Celeris time, median (range), s | Median run: quality | cryoSPARC, same scoring | Against the first re-run of this version |
| :-- | --: | :-- | :-- | :-- |
| 2D β-gal 4,452, K 20 (17 classes): FRC 0.143, band FRC | 33.1 (31.0-39.8) | 8.1 Å, 0.146 | 10.9 Å, 0.081 | same |
| 2D HCN1 39,352, K 50 | 106.2 (104.8-106.6) | 10.0 Å, 0.102 | 9.4 Å, 0.118 | same |
| 2D T20S 10,113, K 50 (40 classes) | 136.1 (135.8-141.6) | 8.5 Å, 0.157 | 6.6 Å, 0.248 | same |
| Ab initio β-gal: FSC 0.5 against the NU map (masked), model cc; cryoSPARC at its default 12 Å maximum resolution | 87.6 (84.9-96.6) | 5.69 Å (5.59), 0.92 | 12.3 Å (11.8), 0.65 | same |
| Ab initio HCN1 | 136.9 (134.4-138.0) | 5.94 Å (5.84), 0.77 | 11.5 Å (11.5), 0.66 | same; the job's own FSC 0.143 was 5.94 Å in this run and the loaded one, 5.84 Å in the quieter window's |
| Ab initio T20S | 153.2 (152.3-154.6) | 5.65 Å (5.65), 0.84 | 126 Å (126), 0.19 | same values, map in the other hand |
| Refinement β-gal, defaults: FSC 0.143 (interpolated), map-model 4.0-3.0 Å | 44.5 (34.1-44.6) | 3.15 Å (3.13), 0.669 | homogeneous 3.03 Å (3.03), 0.652 | same |
| Refinement β-gal, High resolution | 52.7 (49.2-56.8) | 3.01 Å (2.98), 0.661 | NU 3.03 Å (3.01), 0.651 | same |
| Refinement T20S, defaults, 3.6-2.9 Å | 67.5 (63.3-78.2) | 3.16 Å (3.13), 0.375 | homogeneous 3.16 Å (3.15), 0.381 | same; another of the three runs ended at 2.954 Å (job's own FSC) against 3.063 Å |
| Refinement T20S, High resolution | 100.0 (93.1-106.9) | 3.10 Å (3.08), 0.391 | NU 3.13 Å (3.12), 0.386 | same |
| Refinement HCN1, defaults, 4.5-3.6 Å | 108.1 (107.4-122.3) | 3.83 Å (3.78), 0.652 | homogeneous 4.27 Å (4.25), 0.509 | 3.79 Å, 0.655 in the first re-run; 3.78 Å, 0.652 in the quieter window |
| Refinement HCN1, Membrane or flexible | 220.6 (220.1-223.0) | 3.66 Å (3.63), 0.700 | NU 3.74 Å (3.73), 0.680 | 0.701 in the first re-run |

Docked once into the mean of the two maps, the refinement rows move by at most 0.021 (β-gal defaults 0.648 vs 0.641)
and keep their order.

**Reconstructions at cryoSPARC NU's poses**, version 3 (no timing): each set's cryoSPARC NU particles
(poses and half sets) imported into Celeris and reconstructed (`Reconstruct`, defaults), and scored in one common
mask of three maps: the NU map, cryoSPARC's
reconstruction at the NU poses, and Celeris's.

| Set, band | cryoSPARC NU (NU-filtered halves) | cryoSPARC reconstruct at NU poses | Celeris Reconstruct at NU poses |
| :-- | --: | --: | --: |
| β-gal 4,452, 4.0-3.0 Å: FSC 0.143 (interpolated), map-model | 3.03 Å (3.01), 0.652 | 3.03 Å (3.02), 0.658 | 3.06 Å (3.06), 0.637 |
| CB1-Gi 90,992, 4.5-3.6 Å | 3.87 Å (3.83), 0.486 | 4.00 Å (3.95), 0.466 | 3.93 Å (3.92), 0.488 |

The cryoSPARC reconstructions repeat the values quoted with the refinement table (map-model 0.658 and 0.465; CB1-Gi
3.93 Å there, in a mask of all that set's maps, 4.00 Å (3.95) in this three-map mask).

**Motion correction and CTF, 20 T20S movies** (the row of "Matched wall times"; super-resolution TIFF, binned 2,
same gain and dose as cryoSPARC's import), version 3, idle gate as above, times on the process
boundary for MotionCtf (20 micrographs at 1.315 Å/px): three clean runs, 62.6, 75.6 and 86.3 s (median 75.6 s; load
1.2-4.5), against 78 s recorded for version 1 and 235.4 s for cryoSPARC's patch motion and patch CTF
(cryoSPARC / Celeris 3.1 at the median, 2.7-3.8). The movies are read from a hard disk.

**Commands.** Paths are placeholders.

```bash
# one arm per call, each on an idle RTX PRO 4000 (the ledger holds it), under the memory cap
systemd-run --user --scope -p MemoryMax=64G -p MemorySwapMax=0 env CELERIS_GPU_LOCKS=on PYTHONPATH=. \
  python scripts/csbench_celeris.py PROJECT --star particles.star --project-dir STACKS --map start.mrc --sym D2 \
  --k2d 20 --gpu N --arms class2d          # then abinitio, refine, hr (mf on HCN1)
# 2D: odd / even class averages from the written alignments (Celeris jobs exported with export.cryosparc_array);
# these diameters reproduce the recorded cryoSPARC values
python scripts/evaluate_cs.py particles.cs --per-class 1000 --diameter 200       # β-gal 4,452
python scripts/evaluate_cs.py particles.cs --per-class 500 --diameter 160        # HCN1, T20S
python scripts/evaluate_cs.py particles.cs --per-class 500 --diameter 200        # β-gal 348,241
# ab initio against the cryoSPARC NU map of the set
python scripts/csbench_abinitio.py nu_map.mrc OUT.json "cryoSPARC=abinit.mrc" "Celeris=j_map.mrc" --model model.cif --sym D2
# refinements: one common mask of the row's maps, model docked per map and once
python scripts/csbench_score.py ROW.json OUT.json --no-refine --dock-once
```

### CB1-Gi, Membrane or flexible, version 3

Celeris Refine3D of the 90,992 particles with the preset Membrane or flexible (C1, 10 iterations, start at
30 Å, local regularisation and density-modified references on), version 3 at revision 3b (the CB1-Gi runs were
made with this revision; the other version 3 rows with 3a). The particles and start map are those of the row's
cryoSPARC NU refinement: the same stacks and .star file as before, and a start map whose voxel values are identical to
that refinement's start volume. Each job ran on one RTX PRO 4000 Blackwell held through the GPU ledger, under a 48 GB
memory cap. Record [csbench-cb1-idle](../records/data/csbench-cb1-idle.json) (times and scores of
the repeats); [csbench-cb1-rerun](../records/data/csbench-cb1-rerun.json) (the first run).

**Time.** Three runs on an idle machine, from a source archive of revision 3b. Before each run the 1-minute load
average had to stay below 8 in every 10-s sample of the 5 minutes before, with no compute process on any of the
workstation's four GPUs in those 5 minutes. During the runs no other process used any GPU of the machine. Times on the
process boundary; load: the 1-minute load average including the job's own threads.

| Run | Process time | 1-minute load: 5 min before / during / 2 min after | job's GPU, mean utilisation during | FSC 0.143 (interp.), common mask | map-model, docked per map: model mask / common mask |
| :-- | --: | :-- | --: | --: | --: |
| 1 | 381.4 s | 0.6-1.6 / 0.9-4.0 / 0.9-2.1 | 93 % | 3.59 (3.589) | 0.643 / 0.569 |
| 2 (median) | 378.7 s | 0.7-2.1 / 1.6-2.9 / 0.6-1.4 | 95 % | 3.64 (3.599) | 0.643 / 0.569 |
| 3 | 376.7 s | 0.4-1.3 / 0.4-3.0 / 1.5-2.1 | 95 % | 3.64 (3.594) | 0.643 / 0.568 |

Median 378.7 s (376.7-381.4 s): cryoSPARC's NU refinement (312 s, one run with other jobs on the machine) / Celeris 0.82;
with cryoSPARC's idle median (361.9 s, "cryoSPARC times on an idle machine") 0.96. The first run of
this revision took 531.8 s on a workstation whose other jobs loaded all its CPUs and its other GPUs (1-minute load
average about 80 on 32 hardware threads); its per-iteration statistics are the same as those of idle runs 1 and 2 at
the printed precision (run 3 differs in one value), so the difference in time is the load.

The runs are not bit-identical: the unfiltered half maps of the four runs of this revision correlate at 0.981-0.983,
and the job's own FSC 0.143 was 3.54 Å in run 1 and 3.59 Å in runs 2 and 3 and in the first run. Scored as below,
the four runs give map-model 0.6427-0.6430 (model mask) and band FSC 0.393-0.395. One run of a later development version (other defaults;
not the code of this comparison), same gate: 376.1 s, 3.59 Å (3.589), map-model 0.643 / 0.569.

**Score.** One common mask, model docked per map and once, against the cryoSPARC NU refinement's final iteration (band 4.5-3.6 Å; model
6N4B; common mask of the two maps, 848.9 nm³; matched B -110.5 Å²). The hand check found the start map mirrored
(correlation 0.795 vs 0.273 for the other hand), so both maps are mirrored the same way before docking. The Celeris
map was 0.88° and 0.25 Å from the cryoSPARC map's frame (alignment score 0.917, same hand), below the thresholds for moving a map
(2°, 0.3 pixel), so both maps were scored as written, without interpolation. The single placement for both maps was docked into the mean of the matched-B
sharpened maps (cc 0.718). Celeris row: the run with the median time; the first run, scored again by the same command,
gives the same values to the third decimal (0.643 / 0.568).

| map | process time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 4.5-3.6 Å | cFAR | map-model, docked per map: model mask / common mask | one placement: model mask / common mask | map-model FSC 0.5 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| cryoSPARC NU (NU-filtered halves) | 312 s (one run, other jobs on the machine) | 3.87 (3.830) | 4.35 | 4.35 | 0.290 | 0.11 | 0.486 / 0.415 | 0.486 / 0.415 | 4.06 |
| Celeris Membrane or flexible | 378.7 s (median of three, idle machine) | 3.64 (3.599) | 4.20 | 4.13 | 0.393 | 0.24 | 0.643 / 0.569 | 0.641 / 0.567 | 3.70 |

- The job's own report (its own mask), run with the median time: 3.59 Å (3.545 interpolated), unmasked 4.13 Å, loose
  mask 3.87 Å (the same as the first run).
- A version 2 run with the same settings gave map-model 0.588; its maps were not kept, so the two are not compared
  map by map.

### CB1-Gi, defaults, version 3

Refine3D at its defaults (revision 3a, as the other version 3 default rows), the same particles and start map,
three runs under the same gate, 64 GB memory cap. Each run found the micelle at iteration 4 (29.9 % of the solvent
mask held density without signal) and turned on the membrane settings. Scored with cryoSPARC's homogeneous refinement
(final iteration) in a common mask of the two maps (846.7 nm³; matched B -97.5 Å²; same hand check; one placement
docked into the mean, cc 0.746).

| map | process time | FSC 0.143 (interp.) | FSC 0.5 | unmasked 0.143 | mean FSC 4.5-3.6 Å | cFAR | map-model, docked per map: model mask / common mask | one placement: model mask / common mask | map-model FSC 0.5 |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| cryoSPARC homo | 195 s (one run, other jobs on the machine) | 4.20 (4.166) | 6.69 | 6.52 | 0.098 | 0.09 | 0.358 / 0.253 | 0.357 / 0.253 | 4.27 |
| Celeris default, median of 190.6 / 190.9 / 191.2 s | 190.9 s | 3.81 (3.788) | 4.27 | 4.42 | 0.318 | 0.10 | 0.596 / 0.510 | 0.587 / 0.502 | 3.81 |

1-minute load 0.4-3.0 in the 5 minutes before the runs and 0.8-4.0 during them; no other process on any GPU.
cryoSPARC / Celeris 1.02 (version 1: 309 s, 0.63); with cryoSPARC's idle median (209.2 s) 1.10. The three runs scored 0.596-0.597 (model mask).

### Not part of this comparison

- **β-gal 153k, the other Celeris arms.** Only the default refinement is compared on this set; a version 1
  run of the other arms stopped at iteration 8 of 10, most likely out of host memory.
- **INX-6** (EMPIAR-10291) was not part of this comparison.
- **Helical and negative-stain** comparisons were not run.

### Caveats

- **Interpolated maps.** Maps rotated into the common frame by interpolation are cryoSPARC's on T20S and Celeris's
  on sets A and B. The interpolation is a trilinear one on a 2× Fourier-upsampled copy. On T20S it changed the
  map-model band mean by at most 0.001 and raised the half-map band mean by 0.002-0.017 ("Common-mask rescore of the
  timed refinement maps").
- **One run per arm.** The FSC differences of 0.01-0.03 Å here are within run-to-run noise. A single phase-randomisation
  draw alone moves the 0.143 crossing by up to 0.05 Å; four draws are averaged here.
- **Celeris times depend on the version.** The summary gives version 3 on an idle machine. The re-run of version 3
  under CPU load ("Re-run with version 3") gives map quality only.

### Large set on one card

β-galactosidase, EMPIAR-10204, 153,345 particles at 320 px, D2, model 6CVM, band 3.2-2.6 Å; the same particles, start
map and symmetry as cryoSPARC's homogeneous refinement above, on the same RTX PRO 4000 Blackwell. Celeris Refine3D at
its defaults, three runs without `large_set` (version 3, revision 3b, without the option) and three runs
with it (revision 3c, where it is on by default for sets of 50,000 particles or more), stacks and projects on
local NVMe, under a 64 GB memory cap. Each run started after the 1-minute load average had stayed below 8 in every 10-s
sample of the 5 minutes before, with no process on any of the workstation's GPUs; none appeared on the job's GPU during
any run (1-minute load during the runs 0.4-5.8 on 32 hardware threads, the job's own threads included). Each median
run is scored with cryoSPARC's map in one common mask with one placement of the model for both maps. Record
[csbench-cb1-idle](../records/data/csbench-cb1-idle.json) ("b153").

| | Time | FSC 0.143 (interpolated) | Map-model, model mask | Map-model, common mask |
| :-- | --: | --: | --: | --: |
| Celeris without `large_set`, median of 452.3 / 449.8 / 449.6 s | 449.8 s | 2.66 Å | 0.597 | 0.563 |
| Celeris with `large_set` (five probes), median of 407.6 / 406.7 / 405.0 s | 406.7 s | 2.67 Å | 0.596 | 0.562 |
| cryoSPARC homogeneous refinement (one run, other jobs on the machine; 42 s with a CTF job on its card) | 373.8 s | 2.69 Å | 0.590-0.591 | 0.549 |

(cryoSPARC's value differs by 0.001 between the two scorings because the shared placement is docked into the mean of
the two maps of each pair.) cryoSPARC / Celeris: 0.83 without `large_set`, 0.92 with it. An earlier set of three runs
without `large_set` (474.0, 460.5, 467.4 s; median 467.4 s, published before) ran with the refinement's stage timers on,
which synchronise the GPU at every stage; the maps are the same (2.66 Å, 0.597 / 0.563).

Celeris searched the poses of every particle twelve times without `large_set` (a global and a local search in its
first iteration, eight further local iterations, two rescue passes); cryoSPARC's homogeneous refinement about three
times, its first iterations on subsets. With `large_set` each pass at the finest step first searches a quarter of the
particles as a probe and searches the rest only when the half maps' FSC still rises. These runs do not separate how
much of the remaining time difference the pass count accounts for.

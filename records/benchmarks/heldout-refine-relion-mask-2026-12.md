# E1 addendum: RELION 5 with a solvent mask, and with a solvent mask and Blush (2026-12)

Referee point (major issue 2.3 of the 2026-12-02 review): E1's RELION 5 arm ran at GUI defaults, with no solvent mask
during refinement and Blush off. On two sets its maps score 0.036 (EMPIAR-10253) and 0.047 (EMPIAR-12180) in band 1,
against 0.19-0.26 for the other programs: these are failed or under-converged refinements. "Celeris ahead of RELION
on 8 of 9" therefore does not measure RELION 5 as an experienced user runs it. This addendum adds two RELION arms on
the same nine sets, from the same particles and start maps, scored by the same scorer and read by the same rule.

E1: records/benchmarks/heldout-refine-2026-11.md (protocol, amendments, results); data
records/data/heldout-refine-2026-11.json. Driver of this addendum: scripts/heldout_relion_mask.py (it calls
scripts/heldout_refine.py for the RELION command, relion_postprocess and the scorer). Data:
records/data/heldout-refine-relion-mask-2026-12.json (written by `heldout_relion_mask.py record`, no paths).

## 1. Protocol (written and committed before any run of this addendum)

### Sets, inputs, seeds

- The nine E1 sets as scored in E1 (10470, 12708, 10253, 10722, 10309, 12180, 10166, 10482, 11797); 10126 stays
  replaced (E1 amendment 7).
- Inputs: E1's prep files, read through links: the same particles.star (the same rows after E1's duplicate,
  degenerate-image and missing-stack rules), the same start map (deposited EMDB map on the particle grid, low-passed to
  30 A), the same symmetry, the same particle diameter.
- Seeds S = 1, 2, 3 per arm and set (`--random_seed S`; RELION draws its half split from the seed, as in E1).

### Arms

Both arms run E1's RELION command unchanged (scripts/heldout_refine.py `RELION_CMD`: RELION 5.0.1 on the cluster,
`mpirun -np 3`, 6 threads, two GPUs with one per follower (E1 amendment 4), `--pool 30 --pad 2`, pre-read up to 16 GB
else the node's scratch disk (E1 amendment 1), `--firstiter_cc --ini_high 30 --trust_ref_size`, healpix 2, local
searches from order 4, offset range 5 / step 2, `--flatten_solvent --zero_mask --norm --scale --ctf`,
`--low_resol_join_halves 40`), plus:

- **RELION mask**: `--solvent_mask mask.mrc --solvent_correct_fsc` (GUI: Reference mask = the mask, Use
  solvent-flattened FSCs = Yes).
- **RELION mask Blush**: the same plus `--blush` (GUI: Use Blush regularisation = Yes; spectral trailing on, the
  default). Blush runs as RELION starts it (relion_python_blush of the build, weights relion_blush v1.0), on the GPU
  RELION gives it (the follower's own). The cluster's GPUs are in exclusive-process mode by default, which would stop
  the Blush process from opening the follower's GPU; these jobs therefore ask LSF for the job's GPUs in shared mode
  (`-gpu "num=2:mode=shared"`), as on a workstation. Each run records the device Blush reported and the number of
  iterations RELION logged "with Blush regularization".

Every other option is E1's (the GUI defaults). Both arms start from the same 30 A start map as E1's default arm (the
like-for-like start of relion-compare-2026-11.md "Solvent mask, 30 A start"), not from the first refinement's map.

### Mask (one per set, made the standard RELION way)

- Source: E1's RELION default refinement of seed 1 (Refine3D run_class001.mrc), the "first refinement" a RELION user
  has. The same mask serves seeds 1-3 of both arms (one MaskCreate per set, as a user makes one); the seed spread of
  the arms is therefore refinement variation given the mask.
- relion_mask_create (RELION 5.0.1) with the settings of RELION 5's tutorial MaskCreate (job020): `--lowpass 15
  --extend_inimask 3 --width_soft_edge 8` (pixels), and `--ini_threshold` = 0.3393 x the maximum of the map
  low-passed at 15 A. 0.3393 is the tutorial's threshold (0.01) as a share of its own map's 15 A low-pass maximum
  (0.02947), the rule of relion-compare-2026-11.md (`mask_threshold`).
- Check before use, in place of a user's look at the mask over the map: the deposited model is docked into the same
  seed-1 map (Celeris modelfit.fit_model, global search, both hands, the set's symmetry); at least 99 % of its atoms
  must lie inside the mask (value >= 0.5). If fewer do, the threshold is multiplied by 0.8 and the mask made again, at
  most 5 times; every try is recorded (threshold, coverage, volume). A mask that still covers < 99 % after 5 steps is
  used as it is and reported.
- Recorded per set: threshold, coverage, soft volume and volume above 0.5 (nm^3), the docking's correlation and hand.

### PostProcess

- Each map of the two arms: `relion_postprocess --mask mask.mrc --i half1 --i2 half2 --auto_bfac --autob_lowres 10`
  with the set's RELION mask (RELION's own reported resolution, rlnFinalResolution). E1's three default RELION maps of
  the set are postprocessed with the same mask as well, so all three RELION arms have a resolution in the RELION mask.
  These resolutions are secondary and are not used in the reading.

### Scoring (E1's scorer, unchanged)

- scripts/heldout_refine.py `score` at the E1 scorer (bf89342f: csbench_score.py `--no-refine --dock-once`, both
  bands, relion_postprocess in the common mask), run on a copy of E1's rows with the new arms' rows added, in this
  study's own folder.
- The common scoring mask, the matched B factor and the docked-once placement of the model are made from E1's
  protocol maps only (`mask_from` = the 27 Celeris, RELION and cryoSPARC maps; the new arms are scored in that mask and
  with that placement, as E1's extra arm "Celeris main" was). The reference frame stays E1's (the first RELION map).
  The new arms' maps are moved into it by the scorer's own rule (E1 amendment 9).
- All maps of a set are rescored together. Control: E1's 27 protocol maps per set must reproduce their recorded band-1
  values (docked once and per map); every difference above 0.002 is reported. The tables use this rescoring for every
  arm.
- Primary score: band-1 map-model FSC (band [1.25 d, d], d = the EMDB entry's resolution) in the common mask, docked
  once; with it the per-map placement (E1 amendment 11), band 2, map-model FSC 0.5 and relion_postprocess in the
  common mask.

### Reading

1. Frozen E1 rule, unchanged: per set and pair, "A ahead" when A's worst seed is above B's best seed in band 1, common
   mask, under both placements (docked once and per map); otherwise "within the spread"; cnga1 cryoSPARC "not read"
   (E1 amendment 8).
2. With an effect-size floor: per set and pair, F = 2 x the larger of the two arms' seed spreads (max - min over the 3
   seeds of band 1, docked once). "A ahead" additionally needs both median differences (docked once and per map) to be
   at least F; a pair ahead by rule 1 but not by F is "within the floor".
3. Pairs: Celeris vs each RELION arm (default, mask, mask Blush); cryoSPARC NU vs each RELION arm; RELION mask and
   mask Blush vs RELION default; mask Blush vs mask. And Celeris / cryoSPARC vs "RELION best configured": per set, the
   one of the two configured arms with the higher median band 1. Choosing RELION's better arm per set after seeing it
   favours RELION; it is used only to make the claim harder for Celeris, never easier.
4. Across sets: counts ahead / within / behind for each pair under rules 1 and 2. The statistical unit is the set
   (n = 9; 8 for pairs with cryoSPARC); counts describe these sets, not a population.

### How the result changes the paper's claim (fixed now)

- The sentence "ahead of RELION 5 on 8 of 9" is retired whatever the outcome. Against RELION, the paper reports
  Celeris's counts against "RELION best configured" under rule 2 (with rule 1 beside it), named as "RELION 5 with a
  solvent mask (and Blush where better)". The default-arm counts are quoted only as "RELION 5 at GUI defaults, no
  solvent mask, Blush off".
- If Celeris is ahead (rule 2) on more sets than it is behind against RELION best configured, the summary may say
  Celeris was ahead on k of 9 sets (behind on m, the rest within the floor or spread). If it is ahead on as many or
  fewer, the abstract and summary make no claim of being ahead of RELION; the counts stay in the results.
- The same counts are given for cryoSPARC NU vs RELION best configured.
- Nothing about Celeris vs cryoSPARC changes (the same maps and scorer; any change from the rescoring control is
  reported).

### Failures, times

- A run that fails is reported with its error and run again once with the same seed; a second failure stays in the
  table as a failure. A failure of the cluster rather than of RELION (a node's GPU busy or unavailable at start, a
  host out-of-memory kill, a Blush process that cannot open its GPU) is run again on another node and recorded.
- Wall time per run (process start to exit, two cluster GPUs), not idle-protocol, as in E1 section "Time": it
  describes these runs, not a speed comparison.

### Compute

The cluster's LSF, GPU queue, two GPUs per refinement (`-gpu "num=2:mode=shared"`), memory by a limit
(`-M`, no reservation), run limit 96 h; mask and scoring jobs as E1's (scoring on one GPU). A waiter checks every job
and alerts on PEND > 15 min, UNKWN or SSUSP. Work folder: a copy for this study only (E1's folders are read through
links, never written).

### Amendments

1. (2026-12-02 14:10, during the runs, before any refinement of this addendum finished) Nodes. The refinements were
   submitted without E1's node list. One Blush run (rnap0 seed 3) went to a node with 11 GB RTX 2080 Ti / TITAN RTX
   cards and failed at its first Blush call (relion_python_blush exited with an error after selecting its GPU,
   iteration 1, 385 s). It is recorded as failed, counted as a cluster failure, and run again. From now on the
   refinements run only on nodes with 24 GB or larger cards: E1's nodes (RTX 4500 Ada, RTX PRO 4500 Blackwell) and
   two nodes with RTX A5000 cards. Two RELION mask runs (rnap0 seeds 1 and 2) had started on the 11 GB node. They
   were stopped before they finished, wrote no result, and were started again on the listed nodes.
2. (2026-12-02 16:00, on request; no a2a result of this addendum existed) Host. The cluster's GPUs stayed
   full for most of the day, so one whole set, a2a (EMPIAR-10309, box 150), moved to the workstation. All six of its
   runs (both arms, seeds 1-3) run there. Two of its Blush runs had just started on the cluster (seed 1 about 25 min
   earlier, seed 2 a few minutes earlier). They were stopped, wrote no result, and run again on the workstation.
   Differences, recorded per run (`site`, `gpus_used`, `read`, `relion_build`):
   - Build: RELION 5.0.1-commit-f6d3ad, the same commit, CUDA 12.8 libraries, Blush environment and weights (md5)
     as the cluster's, compiled for the workstation's Blackwell cards (sm_120). The cluster build is sm_75 + PTX,
     gcc 8.5; the workstation build uses gcc 13, Open MPI 4.1 and FFTW 3.3.10.
   - One GPU per run (RTX PRO 4000 Blackwell 24 GB or RTX PRO 6000 Blackwell): the leader, both followers and Blush
     share it (`--gpu "0"`, the GUI default), where the cluster runs have two.
   - Images are read from the local NVMe scratch disk (`--scratch_dir`) instead of pre-read (16 GB host-memory cap
     per run on the shared workstation). This is I/O only.
   - Particle images: the same stack files (rsync copy). particles.star differs only in the stack paths
     (the cluster's copy is kept beside it). The start map and mask are the same files.
   - At most two runs at a time; each GPU is held through the workstation's GPU ledger.
   None of these changes RELION's algorithm. The GPU count and build can change the floating-point order and so the
   result of one seed, as different cards already did in E1.
3. (2026-12-02 16:20, on request, before any iswi run of this addendum was submitted anywhere) iswi
   (EMPIAR-10482, box 240) also moves to the workstation, under the terms of amendment 2. Its six runs start there
   after a2a's runs, still at most two at a time, with the GPU ledger deciding which GPU each run gets.
4. (2026-12-04 11:10, on request, before any fas run of this addendum was submitted anywhere) fas
   (EMPIAR-10470, box 320) also moves to the workstation, under the terms of amendment 2 (one GPU per run, scratch-disk
   reads, 15 GB host-memory cap). At box 320, two followers and Blush may not fit on one 24 GB card, so all six fas
   runs use only the 96 GB RTX PRO 6000 Blackwell, in one lane, taken through the ledger. When that card is held,
   the run waits for it.
5. (2026-12-04, no effect on results) Memory limit. On the cluster `-M` is in GB, so the refinements submitted with
   `-M 120000` had no effective memory limit. Jobs submitted or still pending from 2026-12-04 10:00 use `-M 64`.
6. (2026-12-04 17:00, no fas result existed) fas goes back to the cluster, reversing amendment 4. The first fas run
   on the workstation (Blush seed 1) was killed after 15 min, in its first Blush call, by the 15 GB host-memory cap:
   the Blush process alone held 9 GB beside RELION's three ranks. The 40 GB lane needs at least 70 GB MemAvailable,
   and the shared workstation had 31 GB. That run wrote no result. It counts as a host failure and runs again. The
   remaining fas runs on the workstation were stopped before any of them started. All six fas runs now run on the
   cluster under section 1 (two GPUs per run, E1's read rule, `-M 64`).

## 2. Results

Half-map resolutions in this record are all from relion_postprocess (RELION 5.0.1). Each is the corrected masked FSC
0.143 (noise substitution by phase randomisation beyond the mask's randomisation resolution, RELION's shell rule),
for every program's maps, in either the common mask or the set's RELION mask. No program's own reported resolution
is compared across programs. Celeris's job summaries carry a leakage-corrected FSC and, from main 2cbe3a20, a
RELION-style `resolution_relion_a`; neither is used here. The primary score is map-model FSC from the one scorer.

<!-- results -->
Status: 9 of 9 sets scored (10470, 12708, 10253, 10722, 10309, 12180, 10166, 10482, 11797).

Control (E1's protocol maps rescored with the new arms): 162 band-1 values (27 maps per set, docked once and per map) against the E1 record; largest difference 0.0106 (fas, RELION seed 1, per map); 11 above 0.002: fas RELION seed 1 docked once 0.0040; fas RELION seed 1 per map 0.0106; fas RELION seed 2 docked once 0.0039; fas RELION seed 3 docked once 0.0041; fas cryoSPARC seed 1 docked once 0.0023; fas cryoSPARC seed 1 per map 0.0080; fas cryoSPARC seed 2 docked once 0.0032; fas cryoSPARC seed 3 per map 0.0077; fas Celeris seed 1 docked once 0.0035; fas Celeris seed 3 docked once 0.0034; fas Celeris seed 2 docked once 0.0035.

Summary (band-1 map-model FSC, common mask, docked once, median of 3 seeds; reading with the 2x-seed-spread floor, rule 2; the frozen rule 1 where it differs):

| EMPIAR | Sample | RELION default | RELION mask | RELION mask + Blush | cryoSPARC NU | Celeris | Celeris vs RELION best configured | cryoSPARC vs RELION best configured |
|---|---|---|---|---|---|---|---|---|
| 10470 | yeast fatty acid synthase | 0.628 | 0.641 | 0.660 | 0.650 | 0.663 | within the spread, +0.004 / -0.001, floor 0.015 | within the spread, -0.009 / -0.007, floor 0.015 |
| 12708 | ROOL RNA nanocage | 0.171 | 0.204 | 0.232 | 0.233 | 0.225 | RELION best configured ahead, -0.006 / -0.005, floor 0.003 | within the floor (rule 1: cryoSPARC ahead), +0.001 / +0.002, floor 0.001 |
| 10253 | TRPV5 W583A in nanodiscs | 0.036 | 0.079 | 0.079 | 0.190 | 0.237 | Celeris ahead, +0.158 / +0.129, floor 0.019 | cryoSPARC ahead, +0.111 / +0.070, floor 0.019 |
| 10722 | human CNGA1 channel | 0.391 | 0.412 | 0.403 | -0.074 | 0.461 | Celeris ahead, +0.049 / +0.054, floor 0.029 | not read |
| 10309 | adenosine A2A receptor - mini-Gs - Nb35 | 0.238 | 0.325 | 0.031 | 0.007 | 0.007 | RELION best configured ahead, -0.317 / -0.458, floor 0.022 | RELION best configured ahead, -0.318 / -0.452, floor 0.081 |
| 12180 | sulfite reductase minimal dimer | 0.047 | 0.111 | 0.132 | 0.259 | 0.209 | Celeris ahead, +0.077 / +0.045, floor 0.031 | cryoSPARC ahead, +0.127 / +0.103, floor 0.031 |
| 10166 | human 26S proteasome with oprozomib | 0.291 | 0.418 | 0.455 | 0.481 | 0.515 | within the spread, +0.061 / -0.024, floor 0.049 | within the spread, +0.026 / -0.054, floor 0.049 |
| 10482 | ISWI - nucleosome | 0.319 | 0.367 | 0.393 | 0.363 | 0.398 | within the spread, +0.005 / -0.005, floor 0.005 | RELION best configured ahead, -0.030 / -0.038, floor 0.023 |
| 11797 | E. coli RNA polymerase elongation complex | 0.121 | 0.151 | 0.142 | 0.185 | 0.146 | within the floor (rule 1: RELION best configured ahead), -0.005 / -0.028, floor 0.017 | within the floor (rule 1: cryoSPARC ahead), +0.034 / +0.006, floor 0.026 |

(Median differences: docked once / per map; best configured RELION arm per set in the per-set tables.)

Across the scored sets (from the summary file):

- Celeris vs RELION: rule 1 Celeris ahead 8, RELION ahead 1; rule 2 (floor) Celeris ahead 7, RELION ahead 1, within the floor 1
- Celeris vs RELION mask: rule 1 Celeris ahead 7, RELION mask ahead 2; rule 2 (floor) Celeris ahead 7, RELION mask ahead 1, within the floor 1
- Celeris vs RELION mask Blush: rule 1 Celeris ahead 3, RELION mask Blush ahead 2, within the spread 4; rule 2 (floor) Celeris ahead 3, RELION mask Blush ahead 2, within the spread 4
- Celeris vs RELION best configured: rule 1 Celeris ahead 3, RELION best configured ahead 3, within the spread 3; rule 2 (floor) Celeris ahead 3, RELION best configured ahead 2, within the floor 1, within the spread 3
- cryoSPARC vs RELION: rule 1 RELION ahead 1, cryoSPARC ahead 7, not read 1; rule 2 (floor) RELION ahead 1, cryoSPARC ahead 7, not read 1
- cryoSPARC vs RELION mask: rule 1 RELION mask ahead 1, cryoSPARC ahead 6, not read 1, within the spread 1; rule 2 (floor) RELION mask ahead 1, cryoSPARC ahead 5, not read 1, within the floor 1, within the spread 1
- cryoSPARC vs RELION mask Blush: rule 1 RELION mask Blush ahead 1, cryoSPARC ahead 4, not read 1, within the spread 3; rule 2 (floor) RELION mask Blush ahead 1, cryoSPARC ahead 2, not read 1, within the floor 2, within the spread 3
- cryoSPARC vs RELION best configured: rule 1 RELION best configured ahead 2, cryoSPARC ahead 4, not read 1, within the spread 2; rule 2 (floor) RELION best configured ahead 2, cryoSPARC ahead 2, not read 1, within the floor 2, within the spread 2
- RELION mask vs RELION: rule 1 RELION mask ahead 8, within the spread 1; rule 2 (floor) RELION mask ahead 7, within the floor 1, within the spread 1
- RELION mask Blush vs RELION: rule 1 RELION ahead 1, RELION mask Blush ahead 8; rule 2 (floor) RELION ahead 1, RELION mask Blush ahead 6, within the floor 2
- RELION mask Blush vs RELION mask: rule 1 RELION mask Blush ahead 5, RELION mask ahead 1, within the spread 3; rule 2 (floor) RELION mask Blush ahead 3, RELION mask ahead 1, within the floor 2, within the spread 3

Per set (seeds 1 / 2 / 3; generated by `heldout_relion_mask.py table`):

### 10470 yeast fatty acid synthase, 2.6 MDa (D3; band 1 3.62-2.9 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.664 / 0.663 / 0.663 | 0.663 | 0.000 | 0.656 / 0.657 / 0.657 | 0.885 / 0.885 / 0.885 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | - / - / - | 532 / 319 / 316 |
| RELION | 0.628 / 0.629 / 0.626 | 0.628 | 0.003 | 0.638 / 0.640 / 0.627 | 0.877 / 0.878 / 0.875 | 3.03 / 3.03 / 3.03 | 2.98 / 3.00 / 3.00 | - / - / - | 3354 / 3372 / 3252 |
| RELION mask | 0.644 / 0.639 / 0.641 | 0.641 | 0.004 | 0.641 / 0.638 / 0.640 | 0.883 / 0.882 / 0.883 | 3.00 / 3.00 / 3.00 | 2.98 / 2.98 / 2.98 | 2.98 / 2.98 / 3.00 | 9649 / 5739 / 7789 |
| RELION mask Blush | 0.655 / 0.660 / 0.663 | 0.660 | 0.007 | 0.667 / 0.656 / 0.658 | 0.887 / 0.888 / 0.888 | 3.00 / 3.00 / 3.00 | 2.98 / 2.98 / 2.98 | 2.98 / 2.98 / 2.98 | 8458 / 13281 / 14453 |
| cryoSPARC | 0.650 / 0.652 / 0.650 | 0.650 | 0.002 | 0.659 / 0.651 / 0.651 | 0.873 / 0.874 / 0.872 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | - / - / - | 1032 / 1092 / 1088 |

Reading: Celeris vs RELION: Celeris ahead / with floor Celeris ahead (median difference +0.035 once, +0.019 per map, floor 0.007); Celeris vs RELION mask: Celeris ahead / with floor Celeris ahead (median difference +0.022 once, +0.017 per map, floor 0.008); Celeris vs RELION mask Blush: within the spread / with floor within the spread (median difference +0.004 once, -0.001 per map, floor 0.015); Celeris vs RELION best configured: within the spread / with floor within the spread (median difference +0.004 once, -0.001 per map, floor 0.015); cryoSPARC vs RELION: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.022 once, +0.014 per map, floor 0.007); cryoSPARC vs RELION mask: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.009 once, +0.011 per map, floor 0.008); cryoSPARC vs RELION mask Blush: within the spread / with floor within the spread (median difference -0.009 once, -0.007 per map, floor 0.015); cryoSPARC vs RELION best configured: within the spread / with floor within the spread (median difference -0.009 once, -0.007 per map, floor 0.015); RELION mask vs RELION: within the spread / with floor within the spread (median difference +0.013 once, +0.002 per map, floor 0.008); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.031 once, +0.020 per map, floor 0.015); RELION mask Blush vs RELION mask: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.019 once, +0.018 per map, floor 0.015)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 12708 ROOL RNA nanocage, 1.7 MDa (D4; band 1 3.88-3.1 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.225 / 0.226 / 0.225 | 0.225 | 0.001 | 0.226 / 0.225 / 0.225 | 0.583 / 0.583 / 0.583 | 3.88 / 3.88 / 3.88 | 3.69 / 3.71 / 3.74 | - / - / - | 257 / 248 / 251 |
| RELION | 0.172 / 0.171 / 0.171 | 0.171 | 0.002 | 0.177 / 0.175 / 0.175 | 0.553 / 0.550 / 0.552 | 4.13 / 4.13 / 4.13 | 3.88 / 3.91 / 3.91 | - / - / - | 1592 / 1764 / 1729 |
| RELION mask | 0.204 / 0.203 / 0.204 | 0.204 | 0.001 | 0.206 / 0.206 / 0.207 | 0.568 / 0.567 / 0.569 | 3.91 / 3.91 / 3.91 | 3.85 / 3.82 / 3.85 | 3.66 / 3.77 / 3.77 | 6453 / 5445 / 3092 |
| RELION mask Blush | 0.231 / 0.232 / 0.232 | 0.232 | 0.001 | 0.229 / 0.230 / 0.231 | 0.595 / 0.595 / 0.595 | 3.85 / 3.85 / 3.85 | 3.69 / 3.71 / 3.69 | 3.63 / 3.66 / 3.61 | 7218 / 5768 / 13988 |
| cryoSPARC | 0.233 / 0.233 / 0.233 | 0.233 | 0.001 | 0.232 / 0.233 / 0.233 | 0.589 / 0.589 / 0.590 | 3.85 / 3.85 / 3.85 | 3.69 / 3.69 / 3.69 | - / - / - | 2227 / 1242 / 2531 |

Reading: Celeris vs RELION: Celeris ahead / with floor Celeris ahead (median difference +0.054 once, +0.050 per map, floor 0.004); Celeris vs RELION mask: Celeris ahead / with floor Celeris ahead (median difference +0.021 once, +0.019 per map, floor 0.003); Celeris vs RELION mask Blush: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference -0.006 once, -0.005 per map, floor 0.003); Celeris vs RELION best configured: RELION best configured ahead / with floor RELION best configured ahead (median difference -0.006 once, -0.005 per map, floor 0.003); cryoSPARC vs RELION: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.062 once, +0.057 per map, floor 0.004); cryoSPARC vs RELION mask: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.029 once, +0.026 per map, floor 0.002); cryoSPARC vs RELION mask Blush: cryoSPARC ahead / with floor within the floor (median difference +0.001 once, +0.002 per map, floor 0.001); cryoSPARC vs RELION best configured: cryoSPARC ahead / with floor within the floor (median difference +0.001 once, +0.002 per map, floor 0.001); RELION mask vs RELION: RELION mask ahead / with floor RELION mask ahead (median difference +0.033 once, +0.031 per map, floor 0.004); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.061 once, +0.055 per map, floor 0.004); RELION mask Blush vs RELION mask: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.028 once, +0.024 per map, floor 0.002)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 10722 human CNGA1 channel, apo (C4; band 1 3.25-2.6 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.460 / 0.461 / 0.461 | 0.461 | 0.001 | 0.468 / 0.470 / 0.470 | 0.847 / 0.846 / 0.847 | 2.76 / 2.76 / 2.73 | 2.86 / 2.86 / 2.89 | - / - / - | 305 / 564 / 560 |
| RELION | 0.391 / 0.390 / 0.392 | 0.391 | 0.002 | 0.396 / 0.392 / 0.392 | 0.827 / 0.830 / 0.833 | 2.83 / 2.79 / 2.83 | 2.96 / 2.96 / 2.96 | - / - / - | 7668 / 7046 / 8525 |
| RELION mask | 0.420 / 0.412 / 0.405 | 0.412 | 0.015 | 0.424 / 0.416 / 0.412 | 0.838 / 0.836 / 0.831 | 2.76 / 2.79 / 2.83 | 2.96 / 2.96 / 2.89 | 2.83 / 2.83 / 2.83 | 17527 / 9410 / 18438 |
| RELION mask Blush | 0.403 / 0.392 / 0.404 | 0.403 | 0.012 | 0.442 / 0.439 / 0.434 | 0.810 / 0.799 / 0.818 | 2.86 / 2.86 / 2.83 | 2.89 / 2.93 / 2.89 | 2.83 / 2.83 / 2.83 | 20053 / 15228 / 27591 |
| cryoSPARC | -0.074 / -0.074 / -0.074 | -0.074 | 0.000 | -0.074 / -0.074 / -0.073 | 0.112 / 0.111 / 0.111 | 4.26 / 4.26 / 4.26 | 3.24 / 3.24 / 3.24 | - / - / - | 916 / 805 / 827 |

Reading: Celeris vs RELION: Celeris ahead / with floor Celeris ahead (median difference +0.070 once, +0.077 per map, floor 0.004); Celeris vs RELION mask: Celeris ahead / with floor Celeris ahead (median difference +0.049 once, +0.054 per map, floor 0.029); Celeris vs RELION mask Blush: Celeris ahead / with floor Celeris ahead (median difference +0.058 once, +0.030 per map, floor 0.023); Celeris vs RELION best configured: Celeris ahead / with floor Celeris ahead (median difference +0.049 once, +0.054 per map, floor 0.029); cryoSPARC vs RELION: not read / with floor not read; cryoSPARC vs RELION mask: not read / with floor not read; cryoSPARC vs RELION mask Blush: not read / with floor not read; cryoSPARC vs RELION best configured: not read / with floor not read; RELION mask vs RELION: RELION mask ahead / with floor within the floor (median difference +0.022 once, +0.024 per map, floor 0.029); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor within the floor (median difference +0.012 once, +0.047 per map, floor 0.023); RELION mask Blush vs RELION mask: within the spread / with floor within the spread (median difference -0.009 once, +0.023 per map, floor 0.029)

Best configured RELION arm on this set (higher median): RELION mask.

### 10309 adenosine A2A receptor - mini-Gs - Nb35, 137 kDa (C1; band 1 5.14-4.11 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.010 / 0.007 / 0.002 | 0.007 | 0.008 | 0.004 / 0.007 / 0.002 | 0.042 / 0.036 / 0.028 | 12.35 / 12.35 / 12.35 | 10.03 / 10.03 / 8.92 | - / - / - | 97 / 140 / 139 |
| RELION | 0.238 / 0.236 / 0.252 | 0.238 | 0.016 | 0.337 / 0.336 / 0.362 | 0.442 / 0.467 / 0.457 | 7.64 / 7.64 / 7.30 | 4.72 / 4.72 / 4.72 | - / - / - | 3762 / 5038 / 2968 |
| RELION mask | 0.327 / 0.325 / 0.315 | 0.325 | 0.011 | 0.468 / 0.462 / 0.462 | 0.497 / 0.499 / 0.493 | 6.98 / 6.17 / 6.98 | 4.46 / 4.46 / 4.46 | 4.34 / 4.46 / 4.46 | 20873 / 17427 / 13218 |
| RELION mask Blush | 0.031 / 0.033 / 0.023 | 0.031 | 0.009 | 0.023 / 0.032 / 0.029 | 0.062 / 0.060 / 0.057 | 16.05 / 16.05 / 16.05 | 3.82 / 3.73 / 3.65 | 3.57 / 3.42 / 3.42 | 34156 / 76897 / 79908 |
| cryoSPARC | 0.036 / -0.005 / 0.007 | 0.007 | 0.041 | 0.044 / -0.003 / 0.010 | 0.129 / 0.046 / 0.059 | 11.46 / 13.38 / 13.38 | 7.29 / 9.44 / 9.44 | - / - / - | 301 / 160 / 140 |
| Celeris main (after the tag, not the frozen arm; not read) | 0.245 / 0.240 / 0.256 | 0.245 | 0.016 | 0.378 / 0.372 / 0.400 | 0.313 / 0.311 / 0.328 | 9.44 / 9.44 / 8.92 | 4.22 / 4.34 / 4.34 | - / - / - | 626 / 627 / 596 |

Reading: Celeris vs RELION: RELION ahead / with floor RELION ahead (median difference -0.230 once, -0.333 per map, floor 0.032); Celeris vs RELION mask: RELION mask ahead / with floor RELION mask ahead (median difference -0.317 once, -0.458 per map, floor 0.022); Celeris vs RELION mask Blush: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference -0.023 once, -0.026 per map, floor 0.019); Celeris vs RELION best configured: RELION best configured ahead / with floor RELION best configured ahead (median difference -0.317 once, -0.458 per map, floor 0.022); cryoSPARC vs RELION: RELION ahead / with floor RELION ahead (median difference -0.231 once, -0.327 per map, floor 0.081); cryoSPARC vs RELION mask: RELION mask ahead / with floor RELION mask ahead (median difference -0.318 once, -0.452 per map, floor 0.081); cryoSPARC vs RELION mask Blush: within the spread / with floor within the spread (median difference -0.024 once, -0.019 per map, floor 0.081); cryoSPARC vs RELION best configured: RELION best configured ahead / with floor RELION best configured ahead (median difference -0.318 once, -0.452 per map, floor 0.081); RELION mask vs RELION: RELION mask ahead / with floor RELION mask ahead (median difference +0.087 once, +0.125 per map, floor 0.032); RELION mask Blush vs RELION: RELION ahead / with floor RELION ahead (median difference -0.207 once, -0.308 per map, floor 0.032); RELION mask Blush vs RELION mask: RELION mask ahead / with floor RELION mask ahead (median difference -0.294 once, -0.432 per map, floor 0.022)

Best configured RELION arm on this set (higher median): RELION mask.

### 12180 sulfite reductase minimal dimer, 124 kDa (C1; band 1 3.47-2.78 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.210 / 0.209 / 0.201 | 0.209 | 0.009 | 0.209 / 0.211 / 0.199 | 0.782 / 0.779 / 0.783 | 3.45 / 3.45 / 3.45 | 3.35 / 3.35 / 3.40 | - / - / - | 366 / 367 / 431 |
| RELION | 0.043 / 0.047 / 0.047 | 0.047 | 0.004 | 0.052 / 0.053 / 0.050 | 0.476 / 0.477 / 0.476 | 4.08 / 4.08 / 4.08 | 3.83 / 3.89 / 3.83 | - / - / - | 5531 / 4319 / 5813 |
| RELION mask | 0.111 / 0.107 / 0.113 | 0.111 | 0.005 | 0.145 / 0.145 / 0.140 | 0.580 / 0.577 / 0.607 | 3.82 / 3.82 / 3.77 | 3.60 / 3.55 / 3.55 | 3.45 / 3.50 / 3.45 | 5642 / 9597 / 9246 |
| RELION mask Blush | 0.132 / 0.120 / 0.136 | 0.132 | 0.016 | 0.165 / 0.162 / 0.165 | 0.672 / 0.637 / 0.683 | 3.60 / 3.65 / 3.55 | 3.45 / 3.45 / 3.45 | 3.35 / 3.35 / 3.40 | 6737 / 7842 / 7193 |
| cryoSPARC | 0.267 / 0.259 / 0.258 | 0.259 | 0.009 | 0.269 / 0.267 / 0.265 | 0.834 / 0.819 / 0.820 | 3.31 / 3.35 / 3.35 | 3.18 / 3.18 / 3.18 | - / - / - | 822 / 812 / 807 |

Reading: Celeris vs RELION: Celeris ahead / with floor Celeris ahead (median difference +0.162 once, +0.157 per map, floor 0.019); Celeris vs RELION mask: Celeris ahead / with floor Celeris ahead (median difference +0.099 once, +0.064 per map, floor 0.019); Celeris vs RELION mask Blush: Celeris ahead / with floor Celeris ahead (median difference +0.077 once, +0.045 per map, floor 0.031); Celeris vs RELION best configured: Celeris ahead / with floor Celeris ahead (median difference +0.077 once, +0.045 per map, floor 0.031); cryoSPARC vs RELION: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.212 once, +0.215 per map, floor 0.019); cryoSPARC vs RELION mask: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.148 once, +0.122 per map, floor 0.019); cryoSPARC vs RELION mask Blush: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.127 once, +0.103 per map, floor 0.031); cryoSPARC vs RELION best configured: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.127 once, +0.103 per map, floor 0.031); RELION mask vs RELION: RELION mask ahead / with floor RELION mask ahead (median difference +0.064 once, +0.093 per map, floor 0.011); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.085 once, +0.113 per map, floor 0.031); RELION mask Blush vs RELION mask: RELION mask Blush ahead / with floor within the floor (median difference +0.021 once, +0.019 per map, floor 0.031)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 10166 human 26S proteasome with oprozomib (C1; band 1 4.75-3.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.515 / 0.516 / 0.515 | 0.515 | 0.000 | 0.511 / 0.514 / 0.511 | 0.681 / 0.681 / 0.681 | 4.10 / 4.10 / 4.10 | 4.03 / 4.06 / 4.03 | - / - / - | 1066 / 590 / 583 |
| RELION | 0.284 / 0.291 / 0.296 | 0.291 | 0.012 | 0.352 / 0.354 / 0.351 | 0.524 / 0.534 / 0.541 | 6.47 / 6.37 / 6.37 | 4.45 / 4.35 / 4.45 | - / - / - | 27218 / 26944 / 29342 |
| RELION mask | 0.422 / 0.418 / 0.414 | 0.418 | 0.008 | 0.450 / 0.449 / 0.451 | 0.621 / 0.618 / 0.614 | 4.31 / 4.31 / 4.35 | 4.18 / 4.18 / 4.14 | 4.14 / 4.10 / 4.10 | 62994 / 105035 / 112297 |
| RELION mask Blush | 0.455 / 0.472 / 0.448 | 0.455 | 0.025 | 0.536 / 0.530 / 0.535 | 0.617 / 0.633 / 0.612 | 4.27 / 4.18 / 4.27 | 4.03 / 4.03 / 4.03 | 3.95 / 4.03 / 3.99 | 166166 / 136662 / 138281 |
| cryoSPARC | 0.493 / 0.480 / 0.481 | 0.481 | 0.012 | 0.493 / 0.481 / 0.481 | 0.677 / 0.672 / 0.671 | 4.18 / 4.22 / 4.22 | 4.06 / 4.10 / 4.10 | - / - / - | 868 / 672 / 672 |

Reading: Celeris vs RELION: Celeris ahead / with floor Celeris ahead (median difference +0.224 once, +0.160 per map, floor 0.024); Celeris vs RELION mask: Celeris ahead / with floor Celeris ahead (median difference +0.097 once, +0.061 per map, floor 0.016); Celeris vs RELION mask Blush: within the spread / with floor within the spread (median difference +0.061 once, -0.024 per map, floor 0.049); Celeris vs RELION best configured: within the spread / with floor within the spread (median difference +0.061 once, -0.024 per map, floor 0.049); cryoSPARC vs RELION: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.190 once, +0.130 per map, floor 0.025); cryoSPARC vs RELION mask: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.062 once, +0.031 per map, floor 0.025); cryoSPARC vs RELION mask Blush: within the spread / with floor within the spread (median difference +0.026 once, -0.054 per map, floor 0.049); cryoSPARC vs RELION best configured: within the spread / with floor within the spread (median difference +0.026 once, -0.054 per map, floor 0.049); RELION mask vs RELION: RELION mask ahead / with floor RELION mask ahead (median difference +0.127 once, +0.098 per map, floor 0.024); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.163 once, +0.183 per map, floor 0.049); RELION mask Blush vs RELION mask: RELION mask Blush ahead / with floor within the floor (median difference +0.036 once, +0.085 per map, floor 0.049)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 10482 ISWI - nucleosome, ADP-BeF (crosslinked) (C1; band 1 4.21-3.37 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.398 / 0.399 / 0.398 | 0.398 | 0.002 | 0.396 / 0.398 / 0.396 | 0.784 / 0.784 / 0.784 | 3.83 / 3.83 / 3.83 | 3.89 / 3.83 / 3.89 | - / - / - | 177 / 256 / 252 |
| RELION | 0.319 / 0.318 / 0.320 | 0.319 | 0.002 | 0.318 / 0.319 / 0.318 | 0.741 / 0.739 / 0.744 | 3.95 / 3.95 / 3.95 | 4.01 / 4.01 / 4.01 | - / - / - | 2611 / 2361 / 1884 |
| RELION mask | 0.365 / 0.367 / 0.367 | 0.367 | 0.002 | 0.367 / 0.368 / 0.367 | 0.766 / 0.766 / 0.768 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.95 | 3.83 / 3.78 / 3.78 | 8683 / 15009 / 13002 |
| RELION mask Blush | 0.394 / 0.391 / 0.393 | 0.393 | 0.002 | 0.401 / 0.403 / 0.400 | 0.776 / 0.771 / 0.776 | 3.83 / 3.83 / 3.83 | 3.83 / 3.83 / 3.83 | 3.78 / 3.72 / 3.67 | 17872 / 7292 / 20168 |
| cryoSPARC | 0.362 / 0.363 / 0.374 | 0.363 | 0.011 | 0.363 / 0.363 / 0.374 | 0.784 / 0.784 / 0.792 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.89 | - / - / - | 332 / 316 / 373 |

Reading: Celeris vs RELION: Celeris ahead / with floor Celeris ahead (median difference +0.080 once, +0.078 per map, floor 0.004); Celeris vs RELION mask: Celeris ahead / with floor Celeris ahead (median difference +0.031 once, +0.029 per map, floor 0.004); Celeris vs RELION mask Blush: within the spread / with floor within the spread (median difference +0.005 once, -0.005 per map, floor 0.005); Celeris vs RELION best configured: within the spread / with floor within the spread (median difference +0.005 once, -0.005 per map, floor 0.005); cryoSPARC vs RELION: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.044 once, +0.045 per map, floor 0.023); cryoSPARC vs RELION mask: within the spread / with floor within the spread (median difference -0.004 once, -0.004 per map, floor 0.023); cryoSPARC vs RELION mask Blush: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference -0.030 once, -0.038 per map, floor 0.023); cryoSPARC vs RELION best configured: RELION best configured ahead / with floor RELION best configured ahead (median difference -0.030 once, -0.038 per map, floor 0.023); RELION mask vs RELION: RELION mask ahead / with floor RELION mask ahead (median difference +0.049 once, +0.049 per map, floor 0.004); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.075 once, +0.083 per map, floor 0.005); RELION mask Blush vs RELION mask: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.026 once, +0.034 per map, floor 0.005)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 11797 E. coli RNA polymerase elongation complex, untilted collection (C1; band 1 3.88-3.1 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.146 / 0.147 / 0.144 | 0.146 | 0.003 | 0.148 / 0.162 / 0.154 | 0.343 / 0.364 / 0.359 | 10.36 / 9.25 / 10.36 | 3.75 / 3.75 / 3.87 | - / - / - | 317 / 276 / 276 |
| RELION | 0.133 / 0.121 / 0.118 | 0.121 | 0.014 | 0.135 / 0.121 / 0.120 | 0.302 / 0.290 / 0.289 | 10.79 / 10.79 / 10.79 | 3.70 / 3.70 / 3.75 | - / - / - | 5329 / 3904 / 3888 |
| RELION mask | 0.147 / 0.151 / 0.155 | 0.151 | 0.008 | 0.176 / 0.182 / 0.184 | 0.346 / 0.339 / 0.352 | 10.36 / 10.36 / 10.36 | 3.65 / 3.60 / 3.65 | 3.50 / 3.50 / 3.55 | 6024 / 9264 / 6014 |
| RELION mask Blush | 0.138 / 0.142 / 0.148 | 0.142 | 0.010 | 0.177 / 0.177 / 0.179 | 0.324 / 0.336 / 0.332 | 10.36 / 10.36 / 10.36 | 3.65 / 3.65 / 3.65 | 3.60 / 3.55 / 3.60 | 15329 / 16408 / 15101 |
| cryoSPARC | 0.182 / 0.196 / 0.185 | 0.185 | 0.013 | 0.184 / 0.195 / 0.188 | 0.397 / 0.399 / 0.401 | 8.09 / 9.25 / 8.09 | 3.55 / 3.45 / 3.55 | - / - / - | 461 / 363 / 444 |

Reading: Celeris vs RELION: Celeris ahead / with floor within the floor (median difference +0.025 once, +0.033 per map, floor 0.029); Celeris vs RELION mask: RELION mask ahead / with floor within the floor (median difference -0.005 once, -0.028 per map, floor 0.017); Celeris vs RELION mask Blush: within the spread / with floor within the spread (median difference +0.004 once, -0.023 per map, floor 0.020); Celeris vs RELION best configured: RELION best configured ahead / with floor within the floor (median difference -0.005 once, -0.028 per map, floor 0.017); cryoSPARC vs RELION: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.065 once, +0.067 per map, floor 0.029); cryoSPARC vs RELION mask: cryoSPARC ahead / with floor within the floor (median difference +0.034 once, +0.006 per map, floor 0.026); cryoSPARC vs RELION mask Blush: cryoSPARC ahead / with floor within the floor (median difference +0.043 once, +0.011 per map, floor 0.026); cryoSPARC vs RELION best configured: cryoSPARC ahead / with floor within the floor (median difference +0.034 once, +0.006 per map, floor 0.026); RELION mask vs RELION: RELION mask ahead / with floor RELION mask ahead (median difference +0.030 once, +0.061 per map, floor 0.029); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor within the floor (median difference +0.021 once, +0.056 per map, floor 0.029); RELION mask Blush vs RELION mask: within the spread / with floor within the spread (median difference -0.009 once, -0.005 per map, floor 0.020)

Best configured RELION arm on this set (higher median): RELION mask.

### 10253 TRPV5 W583A in nanodiscs (C1; band 1 3.5-2.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | PostProcess own RELION mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0.237 / 0.239 / 0.237 | 0.237 | 0.002 | 0.252 / 0.253 / 0.253 | 0.712 / 0.713 / 0.711 | 3.39 / 3.39 / 3.39 | 3.35 / 3.35 / 3.39 | - / - / - | 352 / 352 / 270 |
| RELION | 0.053 / 0.036 / 0.036 | 0.036 | 0.017 | 0.061 / 0.067 / 0.065 | 0.307 / 0.266 / 0.252 | 7.97 / 8.22 / 8.22 | 3.99 / 3.99 / 3.99 | - / - / - | 9877 / 9609 / 11308 |
| RELION mask | 0.084 / 0.074 / 0.079 | 0.079 | 0.010 | 0.124 / 0.118 / 0.124 | 0.417 / 0.396 / 0.400 | 6.61 / 6.95 / 6.78 | 3.62 / 3.62 / 3.66 | 3.57 / 3.57 / 3.57 | 25225 / 25682 / 17383 |
| RELION mask Blush | 0.080 / 0.079 / 0.078 | 0.079 | 0.003 | 0.121 / 0.125 / 0.123 | 0.451 / 0.444 / 0.445 | 6.78 / 6.95 / 6.78 | 3.62 / 3.62 / 3.62 | 3.57 / 3.57 / 3.57 | 22528 / 31194 / 28954 |
| cryoSPARC | 0.193 / 0.190 / 0.185 | 0.190 | 0.007 | 0.195 / 0.192 / 0.194 | 0.666 / 0.661 / 0.654 | 3.52 / 3.52 / 3.52 | 3.39 / 3.39 / 3.39 | - / - / - | 472 / 452 / 420 |

Reading: Celeris vs RELION: Celeris ahead / with floor Celeris ahead (median difference +0.201 once, +0.188 per map, floor 0.034); Celeris vs RELION mask: Celeris ahead / with floor Celeris ahead (median difference +0.158 once, +0.129 per map, floor 0.019); Celeris vs RELION mask Blush: Celeris ahead / with floor Celeris ahead (median difference +0.159 once, +0.130 per map, floor 0.005); Celeris vs RELION best configured: Celeris ahead / with floor Celeris ahead (median difference +0.158 once, +0.129 per map, floor 0.019); cryoSPARC vs RELION: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.154 once, +0.129 per map, floor 0.034); cryoSPARC vs RELION mask: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.111 once, +0.070 per map, floor 0.019); cryoSPARC vs RELION mask Blush: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.112 once, +0.071 per map, floor 0.015); cryoSPARC vs RELION best configured: cryoSPARC ahead / with floor cryoSPARC ahead (median difference +0.111 once, +0.070 per map, floor 0.019); RELION mask vs RELION: RELION mask ahead / with floor RELION mask ahead (median difference +0.043 once, +0.059 per map, floor 0.034); RELION mask Blush vs RELION: RELION mask Blush ahead / with floor RELION mask Blush ahead (median difference +0.042 once, +0.058 per map, floor 0.034); RELION mask Blush vs RELION mask: within the spread / with floor within the spread (median difference -0.000 once, -0.001 per map, floor 0.019)

Best configured RELION arm on this set (higher median): RELION mask.

<!-- notes -->

### Reading against the pre-registered claim rule

Celeris (the frozen tag) against RELION best configured, rule 2 (2x seed-spread floor), over the 9 sets:
- Celeris ahead on 3: 10253, 10722, 12180.
- RELION ahead on 2: 10309 (mask arm) and 12708 (mask + Blush, -0.006 / -0.005 against a floor of 0.003).
- Within the floor or spread on 4: 10470, 10166, 10482, 11797.

Rule 1 (frozen E1 rule): ahead 3, behind 3, within 3.

Celeris is ahead on more sets than it is behind (3 against 2). By section 1 the summary may therefore say "ahead on 3
of 9 sets, behind on 2, within the floor or spread on 4, against RELION 5 with a solvent mask (and Blush where
better)". The sentence "ahead of RELION 5 on 8 of 9" is retired. Against RELION at GUI defaults (no solvent mask,
Blush off) the rescoring gives the same verdicts as E1 under rule 1: ahead 8, behind 1. Under rule 2 the count is
ahead 7, behind 1, within the floor 1 (11797).

cryoSPARC NU against RELION best configured, rule 2, over 8 read sets:
- cryoSPARC ahead on 2: 10253, 12180.
- RELION ahead on 2: 10309, 10482.
- Within on 4: 10470, 12708, 10166, 11797.
- 10722 is not read.

RELION's own arms:
- The solvent mask beat the default arm on 7 of 9 sets (rule 2; within on 2).
- Mask + Blush beat the default on 6. On 10309 Blush lost to the default.
- Mask + Blush beat mask alone on 3, lost on 1 (10309), and was within on 5.

The unit is the set (n = 9; 8 with cryoSPARC). These counts describe these sets, not a population.

### Notes

- 10309 (a2a), Blush failure. RELION mask + Blush failed on all three seeds: band 1 0.023-0.033, map-model FSC 0.5
  16.05 A. RELION's own masked resolution reads 3.34-3.65 A and relion_postprocess in the common mask 3.65-3.82 A.
  The half maps agree with each other but not with the deposited model, so features made by the denoiser read as
  resolution. Each run logged only 8 Blush iterations. One seed ran on the RTX PRO 6000 (34 ks) and two on RTX PRO
  4000 cards (77-80 ks), all with the same outcome. The mask arm without Blush is RELION's best configuration on
  this set (0.325).
- 10309 (a2a), Celeris after the tag (not the frozen arm, not read). E1's extra arm "Celeris main" (1dd9c9fb, E1
  section 2) reads 0.245 / 0.240 / 0.256 in this rescoring (row "Celeris main" in the per-set table).
  A development comparison of Refine3D settings reads 0.253 / 0.247 / 0.246 for main cc7d7ee1 with its quick scorer. Current Celeris on
  this set is therefore about 0.25, against 0.325 for RELION mask. The frozen reading uses the tag (0.007).
- 10253 (trpv5). Both configured RELION arms stay at 0.079 (map-model FSC 0.5 6.6-7.0 A), while RELION's own masked
  resolution is 3.52-3.57 A: the half maps agree with each other but not with the model, as with Blush on 10309.
- 10166 (p26s). Mask + Blush scores 0.448-0.472 docked once but 0.530-0.536 per map, above Celeris per map
  (0.511-0.514). With the model docked once into the mean map, Celeris is ahead by +0.061; per map, Blush is ahead
  by 0.024. The two placements disagree, so the reading is "within the spread". Blush's seed spread docked once is
  0.025, the largest of any arm.
- Control. On 8 of 9 sets the rescoring reproduces E1's band-1 values to <= 0.0009. On 10470 (fas) the common mask is
  identical, but the docked-once placement moved (fit correlation 0.7798 against 0.7818). Docked-once values moved by
  +0.0034 to +0.0041 for Celeris and RELION and by -0.0023 to -0.0032 for cryoSPARC. Per-map values moved by up to
  0.0106 (RELION seed 1). The E1 verdicts on 10470 are unchanged under both rules. On this set the scorer's own
  placement noise is comparable to the floors.
- Masks: all nine passed the 99 % coverage check, eight at the first threshold. fas needed 5 lowering steps
  (coverage 0.940 -> 0.999, 7,934 nm^3).
- Wall time per run (median of 3; not idle-protocol; two cluster GPUs, except 10309 and 10482 on one workstation
  GPU):

  | Set | RELION default (E1) | RELION mask | RELION mask + Blush |
  |---|---|---|---|
  | 10470 | 3,354 s | 7,789 s | 13,281 s |
  | 12708 | 1,729 s | 5,445 s | 7,218 s |
  | 10253 | 9,877 s | 25,225 s | 28,954 s |
  | 10722 | 7,668 s | 17,527 s | 20,053 s |
  | 10309 (workstation) | 3,762 s | 17,427 s | 76,897 s |
  | 12180 | 5,531 s | 9,246 s | 7,193 s |
  | 10166 | 27,218 s | 105,035 s | 138,281 s |
  | 10482 (workstation) | 2,361 s | 13,002 s | 17,872 s |
  | 11797 | 3,904 s | 6,024 s | 15,329 s |

  The new arms ran with other jobs on the same nodes and GPUs. Celeris took 97-1,066 s per run (E1).
- Housekeeping. tests/test_public_record.py was run once on the coordinating machine by mistake (8 passed), against
  the rule that tests run only on the compute hosts. No result of this record is affected. The workstation run
  folders were archived (job settings, summaries, logs, FSC curves, figures) and then deleted. The cluster copies are kept.

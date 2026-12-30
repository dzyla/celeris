# Subtomogram averaging on public benchmarks: Celeris vs RELION 5 (pre-registered)

Status: PROTOCOL, fixed before any decisive run (this section is not edited after its commit; results are appended
below it, deviations listed as such).

Question: on public subtomogram-averaging (STA) data with published RELION 5 / Warp-M results and deposited maps or
models, is a Celeris map from the same tilt series better than RELION 5's, measured one way for every arm?

## Benchmarks

| Case | Data | Role for Celeris | Published (paper, EMDB) |
|---|---|---|---|
| A | EMPIAR-10164, the five tilt series of the RELION 5 tutorial (TS_01, TS_03, TS_43, TS_45, TS_54): HIV-1 CA-SP1 in immature Gag VLPs, 0.675 A super-resolution movies (8 frames), 3 e/A^2 per tilt, +-60 deg / 3 deg, gold fiducials, C6 | development case of the tomography defaults (records/benchmarks/sta-hiv-gap.md): not held out | RELION 5 3.3 A, 9,053 particles, EMD-50672 (Burt et al. 2024, 10.1002/2211-5463.13873); RELION 4 3.2 A, 12,910, EMD-16207 (Zivanov et al. 2022, 10.7554/eLife.83724); Warp-RELION-M + Dynamo 3.4 A (Burt et al. 2021, 10.1371/journal.pbio.3001319); Warp 3.8 A (Tegunov & Cramer 2019, 10.1038/s41592-019-0580-y); NovaCTF 3.9 A (Turonova et al. 2017, 10.1016/j.jsb.2017.07.007) - as quoted by Burt et al. 2024 |
| B | EMPIAR-10499: 65 tilt series of chloramphenicol-treated *M. pneumoniae* cells, 70S ribosome, 1.7005 A, 12-frame TIFF movies, 3.25 e/A^2 per tilt, +-60 deg / 3 deg, no gold | held out: no Celeris STA run on it before (one tilt-axis check on TS_01) | M 3.5 A, 17,890 of 24,202 picks, C1, EMD-11650 (Tegunov et al. 2021, 10.1038/s41592-020-01054-7); "Warp and RELION alone" 10 A (same paper, Fig. 7: 10.8 A) |

Independent models (not built into any arm's map): A = PDB 5L93 (Schur et al. 2016, 10.1126/science.aaf9620; built
into EMD-4015, CA-SP1 + bevirimat from the full EMPIAR-10164 collection); B = PDB 8P7X (Xue et al. 2024,
10.1038/s41594-024-01441-0; EMD-17132, 3.0 A, Cm-treated *M. pneumoniae* 70S from the same laboratory's in-cell data -
independent of every arm here, not of the specimen). All DOIs checked against Crossref.

## Arms

Code: Celeris at this branch's base (main dd4b246f), frozen for every Celeris arm; RELION 5.0.1 (commit f6d3ad20, the
cluster build of records heldout-refine; relion-compare used build d476e6f with Open MPI 5.0.8), ctffind 4.1.14, IMOD 4.11.

### Case A

- **C-def** (primary Celeris arm, seeds 0 and 1): the built-in workflow *Tilt series to a refined map* from the movies
  and the EMPIAR mdoc files, every setting at its default except what the workflow asks: `dose_per_tilt` 3, `bin` 2,
  `radius_min_a` 330, `radius_max_a` 530 (docs/guide-sta.md), `sym` C6, `diameter_a` 230. Seed = TomoPick `seed` (the
  sphere particles' in-plane angles: the only random input of the chain). Its own sphere picks (no manual step).
- **C-same** (same inputs as R, seeds 0 and 1): R's tilt series after its AlignTiltSeries (RELION motion correction,
  CTFFIND, tilt exclusion, IMOD fiducial alignment) imported by TomoImport; TomoReconstruct preset *For looking and
  picking*; TomoPick on the tutorial's 47 annotated spheres (its Picks/job009 annotation files, 60 A spacing as RELION's
  sampler); then the built-in workflow *Picks to a refined map* (`sym` C6, `diameter_a` 230, everything else default).
- **R** (RELION 5, run for this record): the tutorial's own job sequence, replayed command by command from its job files
  (records/jobs/relion5-hiv-tutorial: Import job001 ... Reconstruct job078; every setting as there: MotionCorr own,
  bin 2; CTFFIND 4; IMOD fiducials 10 nm; tomograms at 10 A; sphere picks at 60 A; Extract bin 6 / 2 / 1; Refine3D at
  bin 6 (diameter 500), bin 2, bin 1 with mask_align.mrc; duplicates 30 / 50 A; Class3D K 9; five cycles of CtfRefine
  (defocus, scale) + Polish (motion, s_vel 0.2, s_div 5000) + extraction + Refine3D; Select remove duplicates 50 A;
  Reconstruct with the last Polish's motion.star). Forced deviations, fixed now:
  1. ExcludeTiltImages (manual in napari): a tilt is excluded when its motion-corrected mean is below 0.5 x its
     series' median tilt mean (the paper: "dark images ... manually excluded from the first two tilt series").
  2. cryoCARE (Denoise job007 / 008) is not run: it only feeds the tomograms on which the spheres were clicked; every
     later job that names Denoise/job008/tomograms.star gets Tomograms/job006's (same tilt series; no denoised file
     is read by those programs). The tutorial's sphere annotation files are reused, not clicked again.
  3. Class3D selection (manual in the tutorial; the paper kept "the best two classes"): the two classes with the
     finest rlnEstimatedResolution at iteration 25, ties to the larger class; the class table is archived before the
     next job.
  4. One GPU (the tutorial used two): relion_refine_mpi with 3 MPI ranks (leader + 2 followers) on the one RTX 5090,
     `--j 6` as in the tutorial; CPU programs with the tutorial's `--j`.
  5. CtfRefine job027 read "Select/remove-dups2/particles.star" (a by-hand file); here Select/job024's.
  6. Masks mask_align.mrc / mask_fsc.mrc: the tutorial's (its precalculated results), as the tutorial uses them.
  If R has not finished by a fixed cut-off date, the last finished cycle is reported (its Reconstruct with that cycle's
  motion.star), labelled with the cycle count.
- **Published / deposited** (not run here, labelled so): the numbers in the table above; the deposited half maps of
  EMD-50672 (RELION 5) and EMD-16207 (RELION 4) are scored with the same scorer ("deposited, rescored").
- **Warp / M: not run here.** WarpTools / MTools have Linux builds, but a Warp-M arm is a third full chain (Warp
  preprocessing, RELION refinement, M) on the same single GPU as R and C; it does not fit the ~3-day budget beside R.
  Reduced comparison stated now: Warp / M = published numbers only (case A), and for case B the deposited M map
  (EMD-11650) rescored.

### Case B

- **C-def** (two replicates, `seed` 0 and 1 where a job has one; template picks have no random input, so the two
  runs measure the rerun spread only and the floor below decides): TomoImport (mdoc, TIFF movies, gain
  CountRef_TS_01_001_-0.0.dm4, `dose_per_tilt` 3.25) -> TomoMotionCtf -> TomoAlign -> TomoReconstruct (preset *For
  looking and picking*) -> TomoPick template matching with EMD-10683 (Cm-treated *M. pneumoniae* 70S, 6.5 A, O'Reilly
  et al. 2020, 10.1126/science.abb3758: other data than EMPIAR-10499), settings default -> *Picks to a refined map*
  (`sym` C1, `diameter_a` 280). Any setting the workflow or TomoImport asks for that the files cannot give is
  recorded below with its value.
- **R on B: not run.** 65 in-cell tilt series with no RELION template picker; with R on case A it does not fit the
  budget. Comparison = the deposited M map (EMD-11650, half maps) rescored, plus the published numbers.

## Scoring (one scorer for every arm, deposited maps included)

Case A (box 192 at 1.35 A, the tutorial's final box and pixel):
- frame map = EMD-50672 (deposited RELION 5 tutorial map); mask = the tutorial's mask_fsc.mrc (checked to lie on
  EMD-50672; if it does not, it is moved with the map's alignment, recorded); every arm's unfiltered half maps
  resampled onto this grid and aligned (local rigid, <= 5 deg / 15 A, in the mask) onto the frame
  (scripts/tomo_gap_score.py, unchanged scoring).
- half-map: corrected masked FSC 0.143, interpolated and by RELION's shell rule, never bridged; mean FSC 4.5-3.5 A;
  and relion_postprocess (`--mask mask_fsc.mrc --auto_bfac --autob_lowres 10`, the tutorial's job079) on the aligned
  halves: rlnFinalResolution.
- map-model: 5L93 docked once (rigid, C6) into EMD-50672's half-map average; each arm's average aligned onto it; FSC
  0.5 and mean FSC 4.5-3.5 A and 6-4 A in the model mask (3 A).
- local resolution: relion_postprocess `--locres` with the same mask on the aligned halves; median and 10 / 90 %
  inside mask_fsc > 0.5.
- time: wall time per job and in total; GPU-hours = summed wall time of the jobs that hold the GPU (RTX 5090, one
  card, through the machine's GPU ledger); CPU-only time separately. Blackout pauses (a daily window without GPU work on that
  machine) are excluded and listed.

Case B (all maps on a 1.7005 A grid, box 190 = 323 A; Nyquist 3.40 A for every arm, the M map included):
- frame = EMD-11650's half maps Fourier-cropped from 0.85025 A to 1.7005 A; mask = relion_mask_create on their
  average low-passed to 15 A, binarised at the level enclosing 2.96e6 A^3 (2.4 MDa at 0.81 Da/A^3), extended 3 px,
  soft edge 6 px; model 8P7X docked once into the frame average; map-model FSC 0.5 and mean FSC 8-6 / 6-4.5 /
  4.5-3.5 A; half-map as case A in this mask; local resolution as case A.

## Reading rule

- Primary metric: map-model mean FSC 4.5-3.5 A (A) / 6-4.5 A (B). Secondary: corrected half-map FSC 0.143 in the
  common mask (interpolated). Also reported, not decisive: relion_postprocess resolution, local resolution, FSC 0.5,
  particles, times.
- Celeris value = the mean over its seeds; spread = max - min over its seeds (>= 2 seeds).
- Celeris is **ahead** of an arm on a metric when the gap in its favour exceeds max(2 x spread, floor), floor 0.005
  for mean FSC and 0.05 A for resolutions (the size of FSC noise and of reruns in earlier records); **behind** for
  the same gap the other way; **level** otherwise.
- Overall "Celeris ahead" on a case only if ahead on the primary metric and not behind on the secondary. Each Celeris
  arm (C-def, C-same) is read on its own against R and against the deposited maps. A comparison with a published
  number that was not rescored is descriptive only.

## Noise control (honesty rule)

On case A, C-def seed 0: its motion-corrected tilt images with the phases past 8 A replaced by white-noise phases
(Chen et al. 2013 substitution at the image level: `scripts/tomo_split_overlap.py randomise`, seed 0); the final
extraction cut again from them with its own settings (project copy), and the final TomoRefine3D run with its own
settings from its own start (refine1's map). Pass: the job's reported resolution (its corrected FSC 0.143) is not finer
than 7.0 A (8 A cut minus the ~1.2 A substitution leak measured in records/benchmarks/tomo-split-overlap.md), and the
mean corrected FSC 6-4 A in mask_fsc is <= 0.02. A fail is reported as such and voids any "ahead" verdict.

## Compute and data

- Case A on one RTX 5090 (machine GPU ledger), <= 40 GB host RAM per process group, no GPU work in a daily window.
  Case B on one workstation GPU (ledger, one UUID), <= 15 GB host RAM.
- Data: EMPIAR-10164 TS_01 / TS_03 movies and the five mdoc files from the PDBj mirror (<= 100 Mb/s, one transfer);
  TS_43 / TS_45 / TS_54 movies and EMPIAR-10499 copied from earlier downloads of the same EMPIAR files (sizes checked);
  the tutorial's annotation files and masks from its precalculated results; EMDB maps and PDB models from PDBj.
- Records: this file and records/data/sta-public-2026-12.json (public IDs, no paths).

## Amendments (each committed before the runs or scores it changes)

1. (Scorer; after the first scores of C-def s0 and C-same s0, before any arm is compared) The
   protocol's "aligned (local rigid, <= 5 deg / 15 A)" assumes every map already lies near the frame. The deposited
   EMD-16207 does not (its own origin: 71 deg about the six-fold, 9 A along it), so the scorer first tried a global
   placement (one hand) for every map. On C-same s0 that global search took a wrong optimum of the lattice (18 deg;
   model FSC ~0), whereas a sweep of rotation about the six-fold x shift along it x hand puts the map on the frame at
   0 deg / -8 A, this hand (NCC 0.905 at 4 A voxels). Rule from now on, the same for every map (deposited ones
   included): placement = the better, by masked NCC with the frame after the local alignment, of (a) no placement and
   (b) the global placement (this hand only). Both NCCs and the choice are recorded per map. No arm, setting or run is
   changed by this.
2. (Compute) R moved from the 5090 to a cluster (2 GPUs of 24-32 GB on one node, LSF
   memory limit 120 GB) at bin-6 Refine3D iteration 19; same RELION 5.0.1 commit. R's later times are on that node
   and are reported apart from the 5090 times. The daily window without GPU work on the 5090 is kept, from 15 min
   before its start.
3. (Scorer; after C-def s1's first score) Amendment 1's two placements both failed on C-def s1 (masked
   NCC with the frame after the local step 0.10 / 0.07, model FSC ~0, while its halves read 3.65 A in mask_fsc): a
   lattice map whose in-plane register is off by more than the local search covers. Added for case A (maps with the
   six-fold along z), the same for every map: a third candidate placement, a sweep of rotation about z (0-60 deg, 3 deg)
   x shift along z (+-48 A, at 4 A voxels), this hand only, then the local step; the placement used is still the one
   with the highest masked NCC with the frame after the local step. All case A maps (deposited ones included) are
   scored again with this rule; the earlier scores are superseded. No arm or setting changes.
4. Diagnostic ablation, outside the reading rule: D1 = Celeris' own tilt-series chain (as
   C-def) + the tutorial's annotations as RELION sampled them (R's Picks/job009, TomoPick star); D2 = R's tilt series
   (as C-same) + Celeris' own sphere picks (as C-def, seed 0); "Picks to a refined map" after each. C-same s1, D1 and
   D2 run on the cluster (one GPU each, same frozen Celeris code); their times are not compared.
5. (R, I/O only) R's Refine3D / Class3D jobs had been run without the tutorial's
   `--scratch_dir` (particles read from the cluster file system: bin-2 Refine3D ~3.9 h per iteration against the
   tutorial's ~19 min). From Refine3D/job015's last iteration on, every relion_refine call gets `--scratch_dir` on the
   node's local disk, as the tutorial's job files have it. Nothing that affects results changes. The formal RELION
   comparison stays the deposited EMD-50672 (and EMD-16207), scored with the same scorer; R's stage at the cut-off
   is reported as it stands.
6. (Diagnostic D1; before D1b's results) D1 as first run stopped at 17.3 A (bin 2): RELION's picks are
   coordinates in RELION's (IMOD's) alignment frame, and Celeris' own alignment of the same tilts differs from it by
   a 3D move of the volume (the gauge; per series z -535 / +70 / +75 / -234 / +120 A), which TomoPick's star import
   does not apply. D1b = D1 with each series' picks moved by that series' gauge move (from the two alignments' shifts,
   tomo_align.gauge_difference; the sign is the one under which Celeris' own spheres match the annotations: 40 / 47 vs
   9 / 47). D1 is reported as run (diagnostic of the frame mismatch), D1b as the tilt-chain diagnostic.

## Results

Every number below the protocol line is one of three kinds, named where quoted:
- *scorer*: scripts/tomo_gap_score.py on the arm's unfiltered halves placed on the frame (amendments 1 and 3), corrected
  masked FSC with RELION's PostProcess correction (phase-randomised masked halves), no bridge, in the common mask; map-model FSC in the model mask (3 A).
- *pp*: relion_postprocess 5.0.1 on the same placed halves, same mask (`--auto_bfac --autob_lowres 10`, `--locres`).
- *job*: the arm's own TomoRefine3D headline (Celeris at dd4b246f: corrected masked FSC 0.143 with the leakage
  correction on top of RELION's, in the job's own automatic solvent mask; stricter than RELION's correction alone in
  tight masks), or the published number.

### Case A (EMPIAR-10164, five tutorial tilt series; frame EMD-50672, mask_fsc, 5L93)

| Map | particles in the map | job (A) | scorer FSC 0.143 interp / shell (A) | scorer half-map mean FSC 4.5-3.5 | map-model FSC 0.5 (A) | map-model mean FSC 4.5-3.5 | map-model mean FSC 6-4 | pp (A) | pp local res. median (p10-p90) | placement used (masked NCC) |
|---|---|---|---|---|---|---|---|---|---|---|
| EMD-50672 (RELION 5, deposited) | 9,053 | 3.3 (paper) | 3.305 / 3.323 | 0.519 | 4.009 | 0.4687 | 0.668 | 3.323 | 3.39 (3.28-3.97) | local (1.000) |
| EMD-16207 (RELION 4, deposited) | 12,910 | 3.2 (paper) | 3.362 / 3.366 | 0.584 | 4.027 | 0.4595 | 0.642 | 3.240 | 3.34 (3.25-3.83) | global (0.840) |
| C-def s0 | 19,458 of 24,325 | 7.20 | 5.590 / 5.635 | 0.039 | 9.378 | 0.0675 | 0.125 | 5.635 | 5.78 (5.12-7.50) | axis sweep (0.370) |
| C-def s1 | 20,163 of 25,205 | 3.98 | 3.643 / 3.651 | 0.261 | 4.149 | 0.3974 | 0.611 | 3.651 | 3.76 (3.64-4.35) | axis sweep (0.739) |
| C-same s0 | 16,830 of 21,038 | 3.88 | 3.621 / 3.651 | 0.344 | 4.081 | 0.4259 | 0.632 | 3.551 | 3.67 (3.54-4.25) | axis sweep (0.767) |
| C-same s1 (cluster) | 16,831 of 21,040 | 3.83 | 3.612 / 3.651 | 0.359 | 4.089 | 0.4202 | 0.629 | 3.600 | 3.64 (3.54-4.17) | axis sweep (0.780) |
| R (RELION 5, run for this record), final state at the record's close | - | bin-2 Refine3D job015 done (RELION 5.49 A unmasked, Nyquist 5.4 A); Class3D job017 at iteration 19 of 25; no CtfRefine / Polish cycle | - (past the bin-2 Nyquist: not quotable) | - | 6.15 (bin-2 map) | - | - | - | - | axis sweep (0.607) |
| Warp-RELION-M + Dynamo / Warp / NovaCTF | - | 3.4 / 3.8 / 3.9 (published, not rescored) | - | - | - | - | - | - | - | - |

Reading rule (primary map-model mean FSC 4.5-3.5 A; secondary scorer FSC 0.143 interpolated):
- C-same: 0.4231 (spread 0.0057, threshold 0.0114) vs EMD-50672 0.4687 (gap -0.046) and EMD-16207 0.4595 (gap
  -0.036): **behind** both; secondary 3.617 A (spread 0.009, threshold 0.05 A) vs 3.305 / 3.362: **behind**.
- C-def: 0.2325 (spread 0.330, threshold 0.660) vs 0.4687 / 0.4595: **level** by the rule (the spread swallows the
  gap), with both seeds below both deposited maps (s1 by 0.07, s0 by 0.40); secondary 4.62 A (spread 1.95):
  **level** by the rule. The seed spread is itself the finding (below).
- R: closed before the cut-off (compute quota) at the stage above, under the protocol's
  fallback; no cycle finished, so the formal RELION comparison is the deposited EMD-50672 / EMD-16207. R's bin-2 map
  (job015) scores map-model FSC 0.5 6.15 A (Nyquist 5.4 A), against C-same s0's bin-2 6.17 A (job).
- Verdict case A: Celeris is **not ahead**. On RELION's own tilt series and the tutorial's annotations (C-same) it is
  behind the deposited RELION 5 map by 0.3 A (scorer) and 0.046 in map-model FSC 4.5-3.5 A; from movies with its own
  chain (C-def) one seed lands near C-same (3.64 A) and the other stops at 5.6 A.

C-def seed sensitivity: the only difference between C-def s0 and s1 is TomoPick `seed` (the in-plane angles drawn
for the sphere particles; same 40,467 picks). s0: de novo 18.08 A, refine2 8.23, refine1 7.20, final 7.20 A (job);
s1: de novo 16.54 A, refine2 5.57, refine1 4.11, final 3.98 A (job). The split happens before the bin-1 refinements:
the s0 de novo / bin-2 map stays at the lattice's low-resolution register and every later step refines around it.

### Case A diagnostics (amendments 4 and 6; outside the reading rule)

| Map | tilt series | picks | job (A) | scorer FSC 0.143 (A) | map-model FSC 0.5 (A) | map-model mean FSC 4.5-3.5 | pp (A) | pp local res. median (p10-p90) |
|---|---|---|---|---|---|---|---|---|
| C-same s0 / s1 (above) | RELION | annotations | 3.88 / 3.83 | 3.621 / 3.612 | 4.081 / 4.089 | 0.4259 / 0.4202 | 3.551 / 3.600 | 3.67 / 3.64 |
| D1 (as run) | Celeris | annotations, RELION frame | 17.28 at bin 2, stopped | - | - | - | - | - |
| D1b | Celeris | annotations moved by the gauge | 4.03 | 3.634 | 4.097 | 0.4140 | 3.651 | 3.77 (3.65-4.36) |
| D2 | RELION | Celeris spheres (seed 0) | 4.32 | 4.131 | 4.350 | 0.3002 | 3.988 | 4.14 (3.96-4.85) |
| C-def s1 (above) | Celeris | Celeris spheres (seed 1) | 3.98 | 3.643 | 4.149 | 0.3974 | 3.651 | 3.76 |

Per step, Celeris' own chain vs RELION's on the same movies (diag_steps):
- tilt-series alignment after removing the gauge move: 1.9 / 6.2 / 2.3 / 2.9 / 2.5 A rms (TS_01 / 03 / 43 / 45 / 54);
  gauge z move -535 / +70 / +75 / -234 / +120 A; tilt-axis angle <= 0.22 deg, tilt angles 0.08-0.23 deg rms apart.
- per-tilt defocus: r 0.48 / 0.58 / 0.84 / 0.57 / 0.81, rms difference 469 / 407 / 287 / 331 / 370 A.
- spheres (gauge-corrected): 40 of 47 annotated spheres found, 20 extra spheres, centre error median 62 A, radius -6 A;
  picks 40,467 vs RELION's 36,088.
Reading: the tilt chain alone costs little (D1b 0.414 vs C-same 0.423-0.426 map-model; 3.63 vs 3.62 A); RELION's tilt
series with Celeris' sphere picks lose most (D2 0.300). The picks / starting register, not alignment or CTF, separate
C-def from C-same; C-same's remaining gap to EMD-50672 lies in the refinement chain itself (same tilt series, same
annotations).

### CTF / alignment downstream diagnostic (for records/benchmarks/tomo-ctf-align-2026-12.md; outside the reading rule)

R's tilt series TS_45 + TS_54 (RELION motion correction); picks = C-same s0's refined annotation picks of those two
series (6,988, in R's alignment frame; imported with TomoPick star at c2ce4b9d); half sets random per particle,
seed 0 / 1; TomoExtract preset *Bin 1 for high resolution*; TomoRefine3D preset *Bin 1 from a bin-2 refinement*
(C6, 230 A, start = C-same s0's bin-2 map, 6.17 A). Only the tilt series' CTF or alignment differs. Code c2ce4b9d
(aln_base: TomoAlign at ef12a675). One RTX PRO 4000 Blackwell (GPU ledger; jobs waited behind other jobs).

| Arm | CTF | alignment | job (A) s0 / s1 | scorer FSC 0.143 (A) s0 / s1 | map-model FSC 0.5 (A) s0 / s1 | map-model mean FSC 8-5 s0 / s1 (mean, spread) |
|---|---|---|---|---|---|---|
| ctf_relion (= aln_relion) | RELION (CTFFIND 4) | RELION (IMOD fiducials) | 7.01 / 6.65 | 5.566 / 5.589 | 7.128 / 7.100 | 0.404 / 0.399 (0.401, 0.005) |
| ctf_strip | Celeris, from the tilt images | RELION | 7.20 / 7.01 | 5.662 / 5.693 | 7.136 / 7.093 | 0.366 / 0.373 (0.370, 0.007) |
| ctf_series | Celeris, `ctf_method` series | RELION | 7.01 / 6.82 | 5.673 / 5.626 | 7.131 / 7.065 | 0.369 / 0.387 (0.378, 0.018) |
| aln_base | RELION | Celeris TomoAlign (ef12a675) | 6.32 / 5.89 | 4.629 / 4.535 | 7.018 / 6.398 | 0.463 / 0.487 (0.475, 0.024) |
| aln_cand | Celeris, from the tilt images | Celeris TomoAlign (c2ce4b9d) | 6.32 / 5.89 | 4.836 / 4.706 | 6.554 / 6.346 | 0.474 / 0.504 (0.489, 0.030) |

- CTF arms: compared at ~7 A (map-model FSC 0.5 7.07-7.14 A); low power for CTF differences. RELION's CTF reads
  0.023-0.031 higher at 8-5 A than either Celeris CTF, over 2 x spread (0.014 / 0.036) for ctf_strip only.
- Alignment arms: both Celeris alignments read higher than RELION's IMOD fiducial alignment of the same tilts (8-5 A
  +0.074 / +0.088, over 2 x spread 0.048 / 0.060; scorer 4.5-4.8 vs 5.6 A). aln_cand vs aln_base: +0.014 at 8-5 A,
  within 2 x spread: level (aln_cand also carries the Celeris CTF, which reads lower than RELION's in the CTF arms).
- Stall: every arm's refinement converges at ~6-7 A by its own FSC. For ctf_relion s0 (settings res_start_a 8,
  no max_res, step 1.0 -> 0.25 deg, step_rule moved, ref_denmod from 6 A, 10 iterations): align limit 6.4 A (it 1),
  5.1 A (it 2-7), 5.4 A (it 8-10); step 1.00 deg it 1-5, 0.50 it 6, 0.25 it 7-10, offsets 0.68 A; median pose
  change 1.00 / 0.03 / 0 deg from it 1 / 2 / 3 on (converged, not stopped by the iteration count); reported 6.17 A
  it 1-6, 6.65 A it 7-10, final 6.82 / 7.01 A. Start-map test (same series, picks, extraction, preset): start
  low-passed to 10 A -> 7.20 A; the 6.17 A start -> 6.82 A; C-same s0's bin-1 map (4.05 A) -> 6.82 A. Every start
  reads 6.17 A at iteration 1 (the 10 A start too): that number is the iteration's measurement ceiling (working box 150
  at 1.728 A), not the start map's resolution. Not a start-map limit: on raw tilt series (no CtfRefine / Polish),
  2 series, ~7k particles, the bin-1 refinement stops at ~7 A whatever the start.


### CTF / alignment downstream diagnostic at 44a067e5b (0.4.4; records/data/sta-ctfaln-diagnostic-044.json)

The five arms of the diagnostic above, rerun at the release code 44a067e5b with the same inputs (R's TS_45 + TS_54, the
6,988 C-same s0 picks with half-set seeds 0 / 1, TomoExtract preset *Bin 1 for high resolution*, TomoRefine3D preset *Bin
1 from a bin-2 refinement*, C6, 230 A, start = C-same s0's bin-2 map) and the same scorer (case A's frame, 5L93 docked
once, --global-first --axis-sweep). aln_base is TomoAlign at the release with its defaults (re-tracking off) on RELION's
CTF; aln_cand is Celeris's CTF (TomoMotionCtf, no movies) with TomoAlign re-tracking on. Bundle
<development scripts>/tomo044/ctfaln_arm.py / ctfaln.sh; cluster job 97162 (CTF arms, one RTX 2080 Ti) and 97163 (alignment
arms, one RTX PRO 4500 Blackwell), shared nodes.

| Arm | CTF | alignment | job (A) s0 / s1 | scorer FSC 0.143 (A) s0 / s1 | map-model FSC 0.5 (A) s0 / s1 | map-model mean FSC 8-5 s0 / s1 (mean, spread) | Δ vs ctf_relion |
|---|---|---|---|---|---|---|---|
| ctf_relion (= aln_relion) | RELION (CTFFIND 4) | RELION (IMOD fiducials) | 7.01 / 6.65 | 5.578 / 5.618 | 7.119 / 7.109 | 0.403 / 0.398 (0.400, 0.005) | 0 |
| ctf_strip | Celeris, from the tilt images | RELION | 7.20 / 7.01 | 5.657 / 5.909 | 7.151 / 7.107 | 0.358 / 0.373 (0.365, 0.016) | -0.035 |
| ctf_series | Celeris, `ctf_method` series | RELION | 7.01 / 6.82 | 5.664 / 5.640 | 7.141 / 7.064 | 0.372 / 0.386 (0.379, 0.014) | -0.021 |
| aln_base | RELION | Celeris TomoAlign (re-tracking off) | 6.32 / 5.63 | 4.647 / 4.553 | 7.019 / 6.275 | 0.462 / 0.490 (0.476, 0.028) | +0.076 |
| aln_cand | Celeris, from the tilt images | Celeris TomoAlign (re-tracking on) | 6.32 / 5.89 | 4.829 / 4.705 | 6.537 / 6.307 | 0.477 / 0.512 (0.495, 0.035) | +0.094 |

- CTF arms: compared at ~7 A (map-model FSC 0.5 7.06-7.15 A; job 6.65-7.20 A). RELION's CTF reads 0.021-0.035 higher at
  8-5 A than either Celeris CTF, beyond 2 x spread (0.031) for ctf_strip only (ctf_series: 0.021 against 0.028).
- Alignment arms: both Celeris alignments read higher than RELION's IMOD fiducial alignment of the same tilts (8-5 A
  +0.076 / +0.094, over 2 x spread 0.056 / 0.070; scorer 4.6-4.8 vs 5.6 A); job resolutions 5.63-6.32 A.
- Start (job.json of every arm at 44a067e5b, read 2026-12-29): TomoRefine3D `res_start_a` 8, `half_start` off, reference
  map = C-same s0's bin-2 map (all five series). Both half maps start from that one map low-passed to 8 A, 1.1-1.4 x the
  arms' own crossings (5.63-7.20 A), so those crossings can carry start content; the map-model scores are not affected.

### Case B (EMPIAR-10499, 65 tilt series; frame EMD-11650 mirrored, mask 2.96e6 A^3, 8P7X)

| Map | particles | job (A) | scorer FSC 0.143 interp / shell (A) | map-model FSC 0.5 (A) | map-model mean FSC 8-6 / 6-4.5 / 4.5-3.5 | pp (A) | pp local res. median (p10-p90) |
|---|---|---|---|---|---|---|---|
| EMD-11650 (M, deposited) | 17,890 | 3.5 (paper) | 3.501 / 3.512 | 3.674 | 0.789 / 0.746 / 0.583 | 3.512 | 4.03 (3.42-5.73) |
| C-def s0 | 18,255 of 22,834 (25,898 template picks) | 5.36 | 5.322 / 5.385 | 5.838 | 0.625 / 0.355 / 0.068 | 5.385 | 6.09 (5.03-7.79) |
| C-def s1 | 18,258 of 22,836 (25,895 template picks) | 5.36 | 5.348 / 5.385 | 5.882 | 0.614 / 0.346 / 0.062 | 5.385 | 6.03 (5.06-7.70) |
| Warp + RELION alone | - | 10 (paper; 10.8 in its Fig. 7, not rescored) | - | - | - | - | - |

Reading rule (primary map-model mean FSC 6-4.5 A; secondary scorer FSC 0.143 interpolated): C-def 0.350 (spread
0.009, threshold 0.017) vs EMD-11650 0.746 (gap -0.396): **behind**; secondary 5.335 A (spread 0.026, threshold
0.05 A) vs 3.501 A: **behind**. Verdict case B: Celeris is **behind** the deposited M map (3.5 A by both the scorer
and relion_postprocess against 5.3-5.4 A); it is ahead of the published "Warp and RELION alone" 10 A (10.8 A),
descriptively only (that map is not deposited).

Per step (both replicates nearly identical; template picks have no random input):
- TomoMotionCtf: CTF fit median 8.15 A (2,210 of 2,665 tilts used for the per-series fit); drift median 4.4 A.
- TomoAlign (no gold): mean residual 5.5 A, 8,097 landmarks, 42 tilts rejected, all 65 series aligned.
- TomoPick template (EMD-10683): 25,898 / 25,895 picks of 27,930 candidates (M: 24,202 picks, 17,890 in its map);
  TomoExtract drops 3,062 near the edges -> 22,836.
- Refinements (job, own masks): bin 6 20.41 A (its Nyquist), bin 2 10.6 / 10.4 A, bin 1 after the first CtfRefine +
  Polish 9.33 A, final after the second cycle 5.36 A (4,578 worst-fitting left out: 18,255 / 18,258 in the map).
- CtfRefine fits 574-652 of 2,665 tilts (the rest not confirmed or outside the fit); Polish shifts 1,040 tilts, of
  which 900-933 not confirmed by the half-set test. The large step is the second CtfRefine + Polish cycle (9.3 ->
  5.4 A); nothing in the chain reaches the 4.5-3.5 A band (model FSC 0.06-0.07 there).

### Noise control (C-def s0, phases past 8 A replaced in the motion-corrected tilts)

Final extraction + refinement on the substituted images: 24,325 particles, job 7.96 A; scorer 7.92 A (shell 8.10),
mean corrected FSC 8-6 / 6-4 / 4.5-3.5 A -0.108 / -0.009 / -0.024 (real C-def s0: 0.346 / 0.099 / 0.038); pp 7.20 A,
local res. median 7.41 A. **Pass** on both criteria (job not finer than 7.0 A; FSC 6-4 <= 0.02). Weak test: C-def s0
itself reaches only 5.6 A, so the control shows no leakage at 8 A but cannot test the 3.6 A arms.

### Times

Sum of job wall times (start to finish of each job's run, GPU-ledger waits excluded); every job but TomoImport held
the GPU, so the sum is the GPU time.

| Arm | machine | total | GPU-hours | largest steps |
|---|---|---|---|---|
| C-def s0 | RTX 5090 | 3,168 s | 0.88 | refine bin 6 798 s, bin 1 final 582 s |
| C-def s1 | RTX 5090 | 4,159 s | 1.16 | final refine 1,474 s, bin 6 741 s |
| C-same s0 | RTX 5090 | 2,548 s (after R's tilt series) | 0.71 | bin 6 549 s, final 667 s |
| C-same s1, D1b, D2 | cluster (RTX A5000 and others), not timing runs | C-same s1 7,310 s | - | - |
| C-def B s0 | RTX PRO 4000 Blackwell | 50,576 s | 14.0 | TomoAlign 10,788 s, final refine 7,523 s, TomoPick template 6,930 s |
| C-def B s1 | RTX PRO 4000 Blackwell, shared with other jobs | 67,530 s | 18.8 | TomoAlign 17,994 s, final refine 11,303 s, TomoPick 7,052 s (slower than s0 by the shared machine, not by the work) |
| R (to the record's close) | 5090, then the cluster (2 GPUs) | ~50,000 s from Import to Reconstruct job014 (bin-6 Refine3D 45,967 s of it) + bin-2 Refine3D job015 45,001 s (cluster, `--scratch_dir`) + Class3D job017 (19 of 25 iterations at the close) | - | - |

R's preprocessing on the 5090 (Import -> Tomograms, the first-pass MotionCorr bound to one core per rank): ~1,000 s of
job time; Extract job010 1,130 s (rerun with `--bind-to none`; the first, bound run took 4,350 s); Reconstruct job011
1,380 s; bin-6 Refine3D job012 2,693 + 29,044 s on the 5090 (3 MPI ranks, one GPU) and 14,230 s on the cluster (2 GPUs, no
`--scratch_dir`); bin-2 Refine3D job015 ~3.9 h per iteration without `--scratch_dir`, ~18 min with it (amendment 5).

### Deviations

- Data: PDBj (0.85 MB/s) and EMPIAR Aspera (0.4 MB/s) were too slow for TS_01 / TS_03; their movies were copied
  read-only from an earlier EMPIAR download of the same files on the same workstation (82 files, sizes = EMPIAR
  listing; headers and last frame read). TS_43 / 45 / 54 and EMPIAR-10499 from earlier downloads as planned.
- Frame A: mask_fsc.mrc used as given, not moved (its correlation with the 15 A-filtered lattice frame is flat, cc
  0.11, best shift one lattice step away; EMD-50672 reads 3.305 A scorer / 3.323 A pp in it, the paper's 3.3 A). 5L93 docked at 6 A with pixel
  scale, then refined locally (rigid + scale) in the model mask: mean FSC 8-3.5 A 0.585 -> 0.600.
- Frame B: 8P7X docks into EMD-11650 only as its mirror (0.690 at 8-3.5 A): EMD-11650's halves were mirrored (z)
  before resampling (`--flip-hand`); every case B arm is placed on that mirrored frame (this hand only).
- Scorer placement: amendments 1 and 3 (all case A maps scored again under amendment 3; earlier scores superseded).
- R environment: IMOD needed `python` and `java` on PATH (two alignment attempts failed before that; environment
  only). Tilt exclusion rule removed the -60 deg tilts of TS_01 and TS_03 (means 3e-7 / 6e-5 against series medians
  8.3 / 10.8), the paper's "dark images in the first two tilt series". Open MPI bound each rank to one core: Extract
  job010 rerun with `--bind-to none` (1,130 s reported; bound run 4,350 s); Import -> Tomograms ran bound (small).
  R's picks: 36,088, the tutorial's job009 count.
- R compute: stopped on the 5090 for the machine's daily window without GPU work (job012 iteration 2 kept); moved to the cluster
  at job012 iteration 19 (amendment 2); first cluster submission failed on files the copy had left out (MotionCorr frames),
  resubmitted; `--scratch_dir` from job015 on (amendment 5); load-suspended by LSF on one node for about 2.75 h
  (no iteration finished), resubmitted to two other nodes continuing from job015 iteration 1. Driver bug
  after job015: its continued run's final files were linked from iteration 22 instead of the final ones (Select
  job016 read them; Class3D job017 failed at start); links fixed, both jobs removed and rerun from Select job016.
- Celeris compute: other jobs held the 5090 through its GPU ledger at times (jobs waited; waits are outside the
  job times). C-same s1, D1b and D2 ran on the cluster (amendment 4, approved host change). The workstation's root disk
  filled during the runs (other jobs' data): D2's first run died on a catalogue write error and was rerun on
  the cluster from the start; finished arms lost only purgeable stacks (their maps, halves and records are kept).
- C-def s0's noise control reused that arm's final extraction settings on the substituted tilts (615 tilt images).
- Diagnostic D1 (amendment 4) as first run used RELION's picks in RELION's alignment frame and stopped at 17.28 A at
  bin 2; D1b (amendment 6) is the tilt-chain diagnostic.
- Annotation frame (found after the results, by separate sphere-picking work): the tutorial's annotation files were clicked in the
  tutorial's own IMOD alignment; the replay's alignment (R, the tilt series of C-same, D2 and R's picks) differs from it
  by a 3D move of +15 / +1 / +46 A on TS_01 and +42 / +16 / -47 A on TS_54 (the other three within 14 A). C-same,
  D1b and R's own picks therefore start off by that much on two series. Judged not material: in C-same s0 the
  fraction of each series' picks kept after the final refinement is 49 / 47 / 44 / 43 / 52 % (TS_01 / 03 / 43 / 45 /
  54), not lower on the two shifted series; refined positions moved a median 40-44 A on every series (lattice
  re-registration of the sphere samples). Reported as a possible small handicap of those arms; no rerun.
- Case B: TomoImport took the gain reference CountRef_TS_01_001_-0.0.dm4 and `dose_per_tilt` 3.25 as planned; no
  other setting had to be supplied.

## EMPIAR-10164 from the movies at 0.4.4: picks, de novo start choice and decoy picks (records/data/sta-tutorial-arms-044.json)

The values SN14 cites for case A. C-def = the shipped preset (`denovo_starts` 4 on 5,000 particles), two runs with
TomoPick seeds 0 / 1, ecf3711c9 (cluster job 96921 bin-2 scores, 96927 sphere scores). One start (`denovo_starts` 1) and decoy
picks (sphere picks with `radius_offset_a` 300, de novo with 4 and 1 starts): 1cfcef747 (cluster job 96922 - 96925). Each arm's
own job summaries; bin-2 map-model by the scorer of this record (score_steps, model docked per map).

- Picks (C-def, both runs): 44,122 on 68 spheres; against the 46 annotated lattice spheres (registration search 600 A)
  39 found, 29 further spheres, centre error median 47.3 A, radius error median -8.6 A. RELION 36,088.
- De novo (bin 6): C-def 16.54 / 16.54 A on 39,458 particles; one start 16.54 / 16.54 A on 39,458.
- Decoy picks: 116,420 picks -> 105,599 extracted -> 103,742 after duplicates (1,857); de novo 17.67 A (4 starts, both
  halves chose start 2; RELION interpolated 17.30) and 18.51 A (1 start). Both runs warn that 23 of 68 objects have
  particles in both half sets (FSC inflated): upper bounds. Not continued past the de novo step.
- Bin-2 refinement: C-def 5.57 / 5.57 A (29,868 / 29,850), map-model band 8 - 6 A 0.6055 / 0.6083, 6 - 4.5 A 0.1842 /
  0.1906, FSC 0.5 6.02 / 6.02 A; one start 5.86 / 5.86 A (29,646 / 29,588), 0.5720 / 0.5759, 0.1461 / 0.1363, FSC 0.5
  6.27 / 6.17 A. The one-start arms stop at the bin-2 refinement.
- C-def final (job 17): 3.73 / 3.83 A (interpolated 3.698 / 3.780), 28,808 / 28,777 particles.
- Removed from the text: the 41,973 vs 40,467 picks on two alignments (not rerun); 3.65 / 7.06 A one-start finals
  (the one-start arm now stops at bin 2).

## relion_postprocess of the case A finals (records/data/sta-relion-postprocess-044.json)

RELION 5.0.1 relion_postprocess with the tutorial's FSC mask (mask_fsc of PostProcess job079), --auto_bfac
--autob_lowres 10, on the final half maps of each arm (ecf3711c9): C-def 3.366 / 3.366 A by RELION's shell rule
(interpolated 3.327 / 3.338; 28,808 / 28,777 particles; B -84.7 / -81.0); C-same 3.651 / 3.651 A (3.613 / 3.641). The
RELION 5 tutorial's final half maps (Reconstruct job078, 9,038 particles) through the same command: 3.323 A (3.300
interpolated). The two values are adjacent Fourier shells (3.366, 3.323 A at 192 px, 1.35 A/px). These replace, in the
paper, the hand-run HIV-1 chain of record sta-hiv-gap (job 139, 8,997 particles), which has no rerun script.
Map-model (this record's scorer, 5L93 docked once into EMD-50672's half-map average; values copied into the data file
from sta_ecf score.json and case_A.arms.emd50672 above): C-def FSC 0.5 3.983 / 3.978 A, mean 4.5 - 3.5 A 0.4906 /
0.4946; EMD-50672 4.009 A, 0.4687. Interpolated crossings 3.327 / 3.338 vs 3.300 A: within 0.04 A, FSC noise.

## Case A tilt-series alignment at b3a7e33d5 (0.4.4; records/data/sta-ts01-align-044.json)

The per-step alignment line of "Case A diagnostics", rerun at the release code b3a7e33d5: C-def's tilt chain up to the
alignment on the five tutorial series (TomoImport of the movies and mdoc files, `dose_per_tilt` 3 -> TomoMotionCtf `bin` 2
-> TomoAlign at its defaults), each series compared with R's AlignTiltSeries (job005, IMOD fiducials) of the same movies:
tilts matched by nominal angle, per-tilt shift difference after the gauge (tomo_align.gauge_difference under RELION's
geometry), median tilt-axis angle z_rot of each alignment over the matched tilts. Bundle <development scripts>/tomo044/ts01.sh
+ ts01_align.py (job.sh part ts01); cluster job 97348, one RTX A5000, chain 978 s.

| Series | tilts | engine | shift difference after the gauge rms / p90 / max (A) | gauge move x / y / z (A) | z_rot Celeris / RELION (deg) | y_tilt difference rms (deg) | TomoAlign residual mean (A) |
|---|---|---|---|---|---|---|---|
| TS_01 | 40 | gold | 1.63 / 2.40 / 4.02 | -23.1 / -1.9 / -536.6 | 85.12 / 85.26 | 0.123 | 2.32 |
| TS_03 | 40 | sharpness@xcorr | 6.91 / 5.80 / 36.18 | 54.9 / -12.3 / 320.9 | 85.22 / 85.25 | 0.039 | - |
| TS_43 | 41 | gold | 2.28 / 2.73 / 7.91 | -2.9 / 1.2 / 75.5 | 85.23 / 85.18 | 0.090 | 1.62 |
| TS_45 | 41 | gold | 2.71 / 3.64 / 7.01 | -2.0 / 4.8 / -234.4 | 85.22 / 85.00 | 0.075 | 2.96 |
| TS_54 | 41 | gold | 3.22 / 3.69 / 13.90 | -77.7 / 1.4 / 119.5 | 85.35 / 85.14 | 0.227 | 2.34 |

- TS_01 (gold beads): 1.6 A rms from RELION's alignment after the gauge (2.4 A at the 90th percentile), tilt axes
  85.12 / 85.26 deg; tilt angles 0.12 deg rms apart. The same comparison on the alignment of the ecf3711c9 C-def run
  (STA run of 12-24, its job 003) gives the same values on every series to the digits above.
- TS_03 (the referee kept the sharpness@xcorr alignment, not a bead alignment): the largest difference (6.9 A rms, 36 A at the worst tilt); its gauge z move differs from
  the 82fc2697 run's (+321 against +70 A).

# Tilt-series alignment: progressive engine against IMOD on thick lamellae, and the default for bead-free series (2026-11)

Status: protocol fixed and committed before any run (33032a46); results and deviations below it. Artifact:
`records/data/tilt-alignment-progressive-vs-imod-2026-11.json` (scripts/tomo_progressive_record.py, arguments
through `scripts/public_record.public_arguments`).

Question 1: does TomoAlign `engine` progressive (projection matching against reprojections of nearby aligned tilts,
after Zheng et al. 2022) reach IMOD's alignment on the EMPIAR-10988 lamellae in the subtomogram chain that produced the
earlier comparison (TS_027: IMOD 22.4 Å / band-mean FSC 0.578; `auto` 43.6 Å / 0.139 at fixed picks, particle-driven
sharpness passes 25.6 -> 23.1 -> 23.3 Å / 0.375 -> 0.436 -> 0.457)?

Question 2: should progressive become the default for bead-free series - as `auto`'s choice when no gold beads are
found (A), or as one more candidate the hold-out referee compares (B)?

## Data

- EMPIAR-10988 TS_026 (44 tilts) and TS_027 (49 tilts): the deposited tilt stacks (.st, 3.3702 Å/px), .rawtlt and
  IMOD .xf; tilt axis 84.7° (mdoc), 2.35936 e/Å² per tilt. TS_027 is the thick (~160 nm) lamella of the earlier
  comparison; TS_026 the thinner one.
- EMPIAR-11983 (FIB-milled lamellae, no gold): the split held-out test's 47 scored series of
  tilt-alignment-progressive.md (bin-4 stacks, 5.47 Å/px), the neutral split (fold stripes by IMOD tiltxcorr only),
  mean fill.
- RELION 5 tutorial HIV series TS_01 and TS_03 (EMPIAR-10164 subset, gold beads): RELION's own tilt images and its
  aligned_tilt_series.star.

## Arms (TomoAlign jobs, every other setting at its default; `thickness_a` 3000 Å)

| arm | settings |
|---|---|
| imod | the deposited .xf, rigid (reference) |
| imod_mag | the deposited .xf with its per-view magnification as an image warp (reference; the picks are made in its frame) |
| auto | `engine` auto (today's default: gold check, then contours, grouped, features, sharpness, xcorr, bundle, input, refereed by the feature hold-out) |
| progressive | `engine` progressive, shipped defaults (`prog_control` settle, `prog_reslab` off) |
| progressive_at | `engine` progressive, `prog_control` aretomo + `prog_reslab` on: both opt-in switches, as in the EMPIAR-11983 subtomogram test (map-model FSC 8-6 Å 0.231 vs AreTomo2 0.223 / 0.224) |
| auto_prog | `engine` auto with `auto_engines` = today's set + progressive (both switches): option B |

The candidate for option A is progressive_at (fixed now: on EMPIAR-11983 it beat settle on 31 / 47 series and is what
the subtomogram test used); progressive (settle) is reported, not decided on.

## Subtomogram chain (Question 1; scripts/tomo_align_engines.py, one project per series)

As the earlier comparison: TomoImport (stacks) -> TomoMotionCtf (CTF) -> the arms above; picks made once in imod_mag's
10 Å tomogram (TomoReconstruct, 3000 Å) by template matching against EMD-3228 (TomoPick template, `pick_apix` 20,
`angle_step_deg` 20, diameter 300 Å, today's TomoPick defaults otherwise), placed in every arm's frame by triangulating
their image positions; TomoExtract bin 2, box 192, crop 96; TomoRefine3D C1 from EMD-3228, 8 iterations, start 40 Å,
`min_step_deg` 1, `sigma_tilt_deg` 0, duplicates 150 Å, unsharpened. Reported per arm: resolution (corrected masked
FSC 0.143) and the band-mean corrected FSC 60-20 Å in the refinement's mask, particles, the TomoAlign job's time.
IMOD is measured again in the same run (today's picking gives other picks than the 635 of the earlier run); the
earlier 22.4 Å / 0.578 is quoted beside it, not compared with.

Noise of this score (fixed now): a difference is within noise when the band-mean FSC differs by <= 0.03 and the
resolution by <= one Fourier shell of the refinement (0.75 Å near 22 Å at 6.74 Å / px, 96 px). imod vs imod_mag
(alignments that differ only by magnifications of <= 0.2 %) is reported as an empirical check of that scale.

Acceptance, Question 1: progressive_at "matches IMOD" on a series when its band-mean FSC >= imod_mag's - 0.03 and its
resolution <= imod_mag's + one shell; else the gap is reported. Judged per series (TS_026, TS_027), no average.

## Rule for the default (Question 2; fixed now, judged per series, no average)

Option A (progressive_at becomes `auto`'s choice when no gold beads are found) is adopted only if all hold:

- R1, not worse than today's auto on any tested series beyond noise:
  - EMPIAR-10988 TS_026, TS_027: progressive_at's band-mean FSC not below auto's by more than 0.03, and its
    resolution not worse by more than one shell.
  - EMPIAR-11983, each of the 47 series, split held-out test rerun with this branch's code for both arms: worse
    beyond noise = worse on both folds AND the two-fold mean difference larger than 2 standard errors of the
    difference (each fold score's `score_se` from the feature hold-out; SE of a series score = sqrt(se0^2 + se1^2) / 2;
    SE of a difference = sqrt(SE_a^2 + SE_b^2)). One such series fails R1.
- R2, better on the bead-free lamellae: TS_027 band-mean FSC above auto's by more than 0.03, and on EMPIAR-11983
  more series better than worse with a Wilcoxon signed-rank p < 0.05.
- R3, gold-bead series unchanged: on HIV TS_01 and TS_03 the alignment `auto` gives under the change is the one it
  gives today (same chosen engine, gold; shifts equal within 0.01 Å).

Option B (auto_prog) is adopted instead only if A fails and B passes R1-R3 with auto_prog in place of progressive_at.
If neither passes, nothing changes and the record says which rule failed on which series.

Also run: the tomo CPU tests in CI (tests/test_tomo_*.py listed in .github/workflows/tests.yml) and the tomo
alignment tests on a GPU machine (tests/test_tomo_align.py, test_tomo_align_nogold.py, test_tomo_engines.py,
test_tomo_prog_control.py, test_tomo_reject*.py, test_tomo_skip_series.py); time per series per arm (TomoAlign
job seconds; split test: per fold).

## Code

Branch tomo/progressive-vs-imod from main (1cbf2470; its changes since dc33d751 touch no tomography code); the runs use this branch's code at the commit of this protocol
(engines unchanged from main).

## Deviations

1. HIV (R3): the tutorial series imported from RELION's star carry RELION's own alignment, which auto's `input` engine
   chose on both series; a second run without that engine (`auto_engines` gold, contours, xcorr, grouped, features,
   sharpness, bundle) was added so that the gold engine competes as in a project from movies.
2. Option B as run (auto_prog: progressive in `auto_engines`) also runs progressive on gold series; there it changed HIV
   TS_03 with the input alignment present (input -> contours, 56 Å max). The implementation gates the candidate on "no
   gold beads found" by the bead check alone (`tomo_engines.beads_on_series`: decided once, whatever engines run,
   whether tracking the beads works, and also when progressive is listed or forced), so gold series never run it. The
   first implementation (gate "gold aligned", 434c12b7) was run on every tested series (arm auto_v4); because that gate let progressive run on gold series in three cases, the bead-check gate (83962023) was run again on
   10988 and HIV (arm auto_v4b) and on the whole EMPIAR-11983 split test (arm auto_v4 of the split table).
3. The settle variant (progressive with shipped defaults) was run on 10988 only; its EMPIAR-11983 split arm was dropped
   to free the GPUs (the 2026-11-14 record has it: records/benchmarks/tilt-alignment-progressive.md).
4. Rule R2's EMPIAR-11983 part for option A was not needed for the decision (A failed R1 on TS_026); its arm was still
   run and is reported.
5. Times: the EMPIAR-11983 split arms ran four at a time on one machine, so their per-fold times are not reported;
   the 10988 alignment times were measured again on one RTX PRO 6000 Blackwell under an idle gate before every run
   (1-min load < 8 for 5 min, no compute process on any GPU), runs interleaved, a run during which another GPU process
   appeared repeated (2 of 14), median of 3 clean runs per arm and series (arms t4_*: version-3 auto =
   auto_progressive off, version-4 auto, the code of 35ee7b0a).
6. The protocol named main's commit as dc33d751; the branch was cut from origin/main 1cbf2470 (later commits that touch
   no tomography code). Corrected in the Code section after the runs.

## Results

How it was run: 10988 per series `scripts/tomo_align_engines.py PROJECT OUT.json --stacks TS.st --apix 3.3702
--tilt-axis 84.7 --dose 2.35936 --xf-dir DIR --reference-map emd_3228.map --diameter 300 --sym C1 --engines
auto,progressive --variants "progressive_at=progressive;prog_control=aretomo;prog_reslab=true"`, then `--engines ""
--variants auto_prog=auto --auto-engines gold,contours,xcorr,grouped,features,sharpness,bundle,input,progressive
--align "prog_control=aretomo;prog_reslab=true"`, and `--variants auto_v4=auto` with the implementation; HIV the same
with `--relion-star` and `--skip-downstream`. EMPIAR-11983: the split harness of the 2026-11-14 record (not in the
repository: each fold's stripes aligned by `tomo_engines.run_engines` with that record's project settings, scored by
`tomo_quality.feature_holdout` on the other fold) run with this branch's code. The JSON is written by
`scripts/tomo_progressive_record.py`.

Hardware: TS_026 on an RTX PRO 4000 Blackwell, TS_027 on an RTX PRO 6000 Blackwell (auto_v4b of both on the RTX PRO
6000); EMPIAR-11983 arms on both kinds. Alignment times: below, median of 3 gated runs on one RTX PRO 6000.

### Question 1: EMPIAR-10988 subtomogram chain

Picks: 640 (TS_026) / 619 (TS_027) template-matching picks in imod_mag's tomogram; 631 / 617 particles after duplicates.
Resolution: corrected masked FSC 0.143 at bin 2 (6.74 Å / px, 96 px: one shell = 0.80 Å at 22.3 Å, 1.28 Å at 28.1 Å).

| series | arm | engine kept | resolution (Å) / shell | band FSC 60-20 Å | feature hold-out (auto features) |
|---|---|---|---|---|---|
| TS_027 | imod_mag | IMOD .xf + mag | 22.31 / 29 | 0.551 | 0.217 |
| TS_027 | imod | IMOD .xf | 23.11 / 28 | 0.539 | 0.214 |
| TS_027 | auto (today) | contours | 30.81 / 21 | 0.202 | 0.063 |
| TS_027 | progressive (settle) | progressive | 23.11 / 28 | 0.502 | 0.165 |
| TS_027 | progressive_at | progressive | 23.11 / 28 | 0.501 | 0.169 |
| TS_027 | auto_prog | progressive | 23.11 / 28 | 0.501 | 0.169 |
| TS_027 | auto_v4 (first gate) | progressive | 23.11 / 28 | 0.501 | - |
| TS_027 | auto_v4b (bead-check gate) | progressive | 23.11 / 28 | 0.501 | - |
| TS_026 | imod_mag | IMOD .xf + mag | 28.13 / 23 | 0.264 | 0.152 |
| TS_026 | imod | IMOD .xf | 26.96 / 24 | 0.261 | 0.153 |
| TS_026 | auto (today) | sharpness@xcorr | 21.57 / 30 | 0.388 | 0.202 |
| TS_026 | progressive (settle) | progressive | 80.88 / 8 | 0.003 | 0.130 |
| TS_026 | progressive_at | progressive | 28.13 / 23 | 0.276 | 0.145 |
| TS_026 | auto_prog | sharpness@xcorr | 21.57 / 30 | 0.388 | 0.202 |
| TS_026 | auto_v4 (first gate) | sharpness@xcorr | 21.57 / 30 | 0.388 | - |
| TS_026 | auto_v4b (bead-check gate) | sharpness@xcorr | 22.31 / 29 | 0.402 | - |

Shell = the Fourier shell index of the resolution (96 x 6.7404 Å / resolution); the one-shell rule compares indices.
auto_v4b on TS_026 ran on the other GPU model: the same engine was kept, its features / sharpness hold-out moved
(features 0.338 -> 0.344, sharpness@xcorr 0.362 -> 0.365), and the average moved by +0.014 band and one shell - the
run-to-run spread of the auto engines across GPU models, inside the protocol's noise. The referee tables of every
arm are in the artifact (`sta.<series>.arms.<arm>.referee`).

TomoAlign time, median of 3 gated runs on one RTX PRO 6000 Blackwell (version 3 auto -> version 4 auto): TS_026
58.3 -> 170.0 s (runs 58.4 / 57.5 / 58.3 -> 170.0 / 172.7 / 167.6; 2.9 x), TS_027 69.7 -> 242.5 s (70.4 / 64.1 / 69.7 ->
242.5 / 244.9 / 240.7; 3.5 x). The engines kept were the same in every run (TS_026 sharpness@xcorr, TS_027 contours ->
progressive).

- imod vs imod_mag: 0.012 / 0.003 band, one shell apart (shell 28 vs 29, 24 vs 23): inside the protocol's noise
  (0.03, one shell). An earlier version of the record script compared rounded resolutions with a computed shell width
  (0.797 Å vs a difference of 0.80 Å) and marked TS_027 imod as worse; it compares shell indices now, and the JSON
  was regenerated.
- Shifts against imod_mag after the gauge (rms / max): TS_027 auto 31.4 / 69.8 Å, progressive_at 4.6 / 9.0 Å; TS_026
  auto 6.9 / 17.3 Å, progressive_at 4.7 / 12.9 Å, settle 60.4 / 112.6 Å (a drifted solution: common line 0.568 vs 0.631).
- Acceptance (progressive_at vs imod_mag): TS_026 matches (+0.011 band, same resolution). TS_027 does not match: band
  0.050 lower (limit 0.03), resolution one shell coarser (23.11 vs 22.31 Å, within the limit). Against rigid IMOD
  (0.539, 23.11 Å) the gap is 0.038 band and no shell.
- The earlier TS_027 numbers (635 picks of the 2026-11-07 code: IMOD 22.4 Å / 0.578; auto's particle-driven passes 25.6
  -> 23.1 -> 23.3 Å / 0.375 -> 0.436 -> 0.457) used other picks; quoted, not compared.
- Referee scores inside auto_prog (feature hold-out on features no engine used): TS_027 progressive 0.203, best other
  0.064 (grouped); TS_026 progressive 0.274, sharpness@xcorr 0.362.

### Question 2: the default

Option A (progressive_at as auto's choice without gold): **fails R1 on TS_026** - band 0.276 vs auto's 0.388 (-0.112)
and 28.13 vs 21.57 Å (7 shells coarser). It passes R2 on TS_027 (+0.299 band).

Option B (progressive as a referee candidate on series without gold, both switches):

- R1, EMPIAR-10988: TS_026 the referee kept sharpness@xcorr (identical to auto, or one shell / +0.014 band on the
  other GPU model); TS_027 better. EMPIAR-11983 (47 series both arms aligned; TS_046 only the arms with progressive
  aligned): no series lower on both folds by more than 2 SE, as auto_prog and as the final implementation. **Pass.**
- R2: TS_027 +0.299 band (0.501 vs 0.202), 23.11 vs 30.81 Å. EMPIAR-11983, auto_prog: higher on 27, lower on 7, equal
  on 13 (median 0.0454 vs 0.0430, Wilcoxon signed-rank p 3.9e-5); the final implementation (bead-check gate): higher
  on 28, lower on 3 (TS_068, TS_086, TS_099), equal on 16 (median 0.0454, p 1.2e-5). Both: 6 series higher on both
  folds by more than 2 SE (TS_041 +0.0085, TS_050 +0.0060, TS_056 +0.0067, TS_060 +0.0047, TS_061 +0.0060, TS_083
  +0.0060). **Pass.**
- R3, HIV TS_01 / TS_03 with both implementations (auto_v4, auto_v4b): with RELION's alignment present auto keeps input
  on both series, without it gold (TS_01) and contours (TS_03), as today; every tilt's shift equal (max difference
  0.0000 Å); with the bead-check gate the log says "gold beads found: progressive is not a candidate". **Pass.**

Decision: option B, implemented as TomoAlignSettings version 4 - `auto_progressive` (on), `prog_control` aretomo and
`prog_reslab` on by default; jobs of versions 1-3 keep auto without progressive and settle / off by `migrate`.

Progressive was chosen on 42 of 96 EMPIAR-11983 folds (auto: contours 43, features 27, grouped 13, sharpness@xcorr 9,
bundle 2 of 94; auto_prog: progressive 42, contours 29, features 10, grouped 9, sharpness@xcorr 6 of 96; final
implementation: progressive 42, contours 29, features 9, grouped 9, sharpness@xcorr 6, bundle 1 of 96). Each fold's
engine and referee table are in the artifact (`split.series.<series>.<arm>.fold_engines`).

Time per series (median of 3 gated runs, one RTX PRO 6000): TomoAlign TS_026 58 -> 170 s, TS_027 70 -> 242 s, 2.9-3.5
times; HIV unchanged (progressive does not run).

Option A's EMPIAR-11983 split arm (progressive_at on every bead-free fold), for the record: higher than auto on 44 of
47 series, lower on 3 (TS_082 0.0557 vs 0.0573, TS_085 0.1122 vs 0.1207, TS_086 0.0938 vs 0.0993; none lower on both
folds beyond 2 SE), median 0.0490 vs 0.0430, Wilcoxon p 7.9e-8; 22 series higher beyond 2 SE. On this test it is
better than option B (median 0.0454): the referee keeps another engine on several series where progressive scores
higher on the held-out fold (B lower than auto on TS_063, TS_068, TS_082, TS_086, TS_095, TS_099, TS_100, none beyond
noise). The decision still follows the rule fixed beforehand: A fails R1 on TS_026, where the subtomogram average with
progressive (28.1 Å / 0.276) equals IMOD's (28.1 Å / 0.264) but is far below auto's sharpness alignment (21.6 Å /
0.388). Open: why the feature hold-out referee and the split held-out test disagree on lamellae (in-sample features
of the landmark engines, see docs/wiki/tomoalign.md "A limitation of the referee"), and whether a TS_026-like case
exists among the EMPIAR-11983 series (no subtomogram test per series there).

### Bead check (added 2026-11-25)

The gate is a settings field of version 4 (`bead_gate`), so a version-4 job never runs progressive on a gold series
whatever `auto_progressive` says (a forced progressive with `auto_progressive` off and `fiducial_nm` 0 used to skip the
check). The check looks at the three tilts nearest 0° and calls the series gold when two of them show beads
(`BEAD_CHECK_HITS`), so one blank or noisy image near 0° neither hides the beads nor makes them. Survey of every tested
series on full images (CPU; bead_evidence at 10 nm, 8 Å):

| rule | gold | not gold |
|---|---|---|
| tilt nearest 0° only (the first version-4 gate) | HIV TS_01, TS_03; EMPIAR-11983 TS_068 | the other 47 EMPIAR-11983 series, 10988 TS_026, TS_027 |
| any of the three nearest tilts | as above + EMPIAR-11983 TS_094 (-6° tilt alone: 11 strong blobs, shapes 0.84; 0 at 0° and +3°) | 46 + 2 |
| two of the three nearest tilts (kept) | HIV TS_01 (59 / 58 strong blobs, shapes 0.96), TS_03 (60 / 60, 0.96); TS_068 (8 / 7, 0.82 / 0.80) | the same as the first rule |

The kept rule gives the first gate's answer on all 52 series, so none of the runs above changes. A series found gold
stays gold for the rest of its job: the result is passed to the next tilt-rejection round (`run_engines(beads=...)`),
since leaving out a tilt that showed the beads could otherwise turn the next round's check negative. EMPIAR-11983 TS_068
counts as gold on its full images (it did so for every version, through align_tilt_series' own check): a version-4 job
does not run progressive there. The split test checks each fold's half-masked images instead, so its TS_068 rows are not
those of a job on the whole series.

### Memory (added 2026-11-25, after the runs above)

A run on an 11 GB RTX 2080 Ti found the progressive candidate out of GPU memory on every 4092 x
5760 series and dropped without a job warning. The engine now builds its slab volumes a few planes at a time when two
of them do not fit in 0.6 of the free memory (back-projection and reprojection are sums over planes, so the result is
the same), and a candidate that still runs out of memory is named in the job's warnings. Measured on one RTX PRO 6000
Blackwell, all planes at once against a process limit of 11 GB (CELERIS_VRAM_GB and the allocator's fraction):

| series | peak, all at once | peak, 11 GB limit | shifts |
|---|---|---|---|
| EMPIAR-10988 TS_027 (49 x 3838 x 3708, 3.37 Å, matched at 6.32 Å) | 22.8 GB (out of memory under 11 GB) | 4.6 GB (3.9 GB under 6 GB) | within 0.001 Å of the unlimited run |
| synthetic 41 x 4092 x 5760 at 2.7 Å (matched at 7.59 Å) | 15.5 GB (out of memory under 11 GB) | 4.9 GB | - (random images) |

These were single runs without the idle gate, so no times are quoted for them; the gated alignment times above (version
4 auto, TS_026 / TS_027) were measured with this code.

The measurements above ran before this change; it gives the same shifts within 0.001 Å (TS_027), so they stand.

### Tests

- CPU (laptop): tests/test_tomo_prog_control.py (3 new tests: candidate without gold, none with gold, version 3 jobs keep
  auto without it) and tests/test_tomo_engines.py, test_tomo_align_nogold.py, test_tomo_reject*.py,
  test_tomo_skip_series.py, test_tomo_axis.py, test_tomo_exclude.py pass; tests/test_tomo_multigpu.py::
  test_per_tilt_fits_shared_the_same_numbers fails on this laptop's CPU on main as well (TomoCtfRefine fits 0 tilts).
- GPU (RTX PRO 6000 Blackwell; with the bead-check gate also tests/test_tomo_multigpu.py: 72 passed, 5 skipped): tests/test_tomo_align.py (progressive with settle, aretomo, aretomo + reslab),
  test_tomo_align_nogold.py, test_tomo_engines.py, test_tomo_prog_control.py, test_tomo_reject.py,
  test_tomo_reject_rounds.py, test_tomo_skip_series.py, test_tomo_exclude.py, test_tomo_axis.py: 67 passed (70 with
  the memory tests of 2026-11-25).
- Doc / registry checks (test_guides, test_citations, test_job_inputs, test_wiki, test_jobguide): pass.

## Repeat at 1cfcef747: the values the manuscript cites (records/data/tilt-alignment-progressive-vs-imod-044.json)

`tomo_align_engines.py` on the deposited TS_026 / TS_027 stacks (3.3702 Å/px) with `--engines auto,progressive` at
1cfcef747 (0.4.4): cluster job 96956, one RTX A5000 on a node shared with other jobs (ungated); bundle
TBC-tomo3d/tomo (row103.sh). Resolution: corrected masked FSC 0.143 at bin 2
(Å / shell); band: mean corrected FSC 60-20 Å. Picks: template matching with TomoPick's null cut-off, 981 / 964 picks,
971 / 964 particles after duplicates (shared by every arm of a series).

| Arm | TS_026 | TS_027 |
|---|---|---|
| IMOD, with per-view magnification | 25.88 (25) / 0.298 | 23.11 (28) / 0.551 |
| IMOD, rigid | 25.88 (25) / 0.309 | 23.11 (28) / 0.529 |
| TomoAlign defaults | 21.57 (30) / 0.451 (sharpness@xcorr) | 23.11 (28) / 0.493 (progressive) |
| Progressive engine alone | 25.88 (25) / 0.328 | 23.11 (28) / 0.493 |
| TomoAlign time (one run, RTX A5000) | 166.5 s | 149.7 s |

Every resolution and band value equals the bd66951354 run. On TS_026 Celeris's alignment is ahead of IMOD's by five
shells and 0.142 in band; on TS_027 IMOD with magnification is ahead by 0.058 in band (beyond the 0.03 rule) at the same
shell, and IMOD rigid by 0.036. The shift comparison after the gauge (4.6 Å rms, 9.0 Å at most) was not repeated.

# Local regularisation and DensityModify on held-out data sets, with seeds (experiment C6)

Post-fix rerun (2026-11-27): the C6 protocol was run again at bf535b1b, after the 2026-11-25 refinement mask fix
(1767a42a); the Results tables below are the 2026-11-17 run (407d253e) as recorded, the current values are in "Post-fix
rerun (bf535b1b, 2026-11-27)" at the end (postfix-rerun-2026-11-27.md). The Celeris times are being re-measured on
current code.

Protocol fixed on 2026-11-17 before any run of this experiment. Nothing in it is changed after results are seen; a
set or run that cannot be done stays listed with its reason. Why: the development numbers of Refine3D's `local_reg`
(docs/local-regularisation.md) and of DensityModify (docs/wiki/densitymodify.md) come from the data sets that chose
their defaults, in single runs. Code: `scripts/localreg_heldout.py` (dock, runs, scoring, record) on top of
`scripts/soft_insert_eval.py` (`refine`, `score`: the scorer of `scripts/regression_guard.py`) and
`scripts/denmod_eval.py`; record `records/data/localreg-heldout-2026-11-17.json`.

## Frozen code

- The `celeris` package and the three scoring scripts at the commit that adds this file (its hash is in the run
  notes and in the record), cloned on the compute host before the first run and used unchanged for every run. No
  setting or default is changed after a result is seen; nothing is tuned.
- `scripts/localreg_heldout.py` is the harness (job submission and bookkeeping). A bug in it may be fixed during the
  experiment; the fix is recorded in the run notes with the file's SHA-256, and runs it affected are repeated. A
  problem in the package is a recorded failure, not a fix.

## Sets

Selection rule: every data set of docs/benchmark-cryosparc-tutorials.md that (a) is not one of the five development
sets (EMPIAR-10081, 10288, 10204, 10025, 10291), (b) has a deposited atomic model, (c) has a finished Celeris project
from that benchmark with a first Refine3D that gave a right map, (d) never took part in choosing a `local_reg`,
`membrane` or DensityModify setting (checked in docs/local-regularisation.md, docs/wiki/densitymodify.md, the development
notes, the code comments and `git log -S` of each name / accession over those files), and (e) can be refined and
scored on one 24 GB GPU.

Held-out (five):

| Case | Data set | Specimen | Type | Particles | Symmetry | Model | Box, Å/px | Reference d (Å) | Band (Å) |
|---|---|---|---|--:|---|---|---|--:|---|
| H1 | EMPIAR-10059, 1,200 micrographs | TRPV1 + DkTx in a nanodisc | membrane | 311,298 | C4 | 5IRX | 288, 1.2156 | 3.10 | 3.6 - 2.8 |
| H2 | EMPIAR-10673, first 300 movies | GLP-1R-Gs in a micelle | membrane | 29,619 | C1 | 6X18 | 320, 0.996 | 3.98 | 4.6 - 3.6 |
| H3 | EMPIAR-10073 | U4/U6.U5 tri-snRNP | flexible | 138,899 | C1 | 5GAN | 380, 1.40 | 3.97 | 4.6 - 3.6 |
| H4 | EMPIAR-10028 | Pf80S ribosome | soluble | 105,246 | C1 | 3J79 + 3J7A | 360, 1.34 | 3.17 | 3.6 - 2.9 |
| H5 | EMPIAR-10146, 20 movies | apoferritin | soluble | 2,384 | O | 7A4M (assembly) | 240, 1.50 | 3.19 | 3.7 - 3.2 |

The type column (membrane / flexible / soluble) is assigned here, before the runs, for the descriptive split below.

Not held-out, and why:

- EMPIAR-10330 (PfCRT + Fab in a nanodisc, 16,905 particles, C1, 6UKJ): fails (d). Its refinements with and without
  `local_reg` (Standard 7.96 Å, Standard + `local_reg` 4.2 Å, Membrane or flexible 3.74 Å) are the stated reason for
  a default (commit 726fe27d: a membrane sample's Refine3D starts from Membrane or flexible; `sample.membrane_defaults`).
  It is run with the same arms as case X1 and reported apart; it does not enter the held-out counts. Start: the
  inputs of the benchmark's Refine3D from the reconstruction at the deposited poses; d 3.93 Å, band 4.5 - 3.5 Å.
- EMPIAR-10202 (AAV2, box 800, I): fails (e). In the tutorial benchmark the docking of the 60-copy model ran out of
  GPU memory at this box and one refinement took 5,239 s. Not run.
- EMPIAR-10031 (MAVS filaments): helical refinement, where `membrane` is not used; not a Refine3D default case. Not run.

What the held-out sets were used for before, none of it a choice of these settings: all five were refined once in
the tutorial benchmark (Standard, then High resolution or Membrane or flexible) and passed through DensityModify at
the defaults of the time, with the results printed on that page; `soft_final` (an insertion option, off by default)
was measured on H1 - H4; the InitialModel preset "Small or membrane particle" was compared with the class start on
H5. No run with and without `local_reg` existed for any of them, and no DensityModify setting was compared on them.

Development sets, for the seed repeats (same arms and seeds; not part of the held-out verdict): the five Refine3D
cases of the regression guard as configured (projects, inputs, `pad` 2, docked models and first band of its
configuration): EMPIAR-10081 HCN1 (C4, 4.5 - 3.6 Å), EMPIAR-10288 CB1-Gi (C1, 4.5 - 3.6 Å), EMPIAR-10204
beta-galactosidase (D2, 3.5 - 2.8 Å), EMPIAR-10025 T20S (D7, 3.5 - 3.0 Å), EMPIAR-10291 INX-6 (C8, 4.0 - 3.3 Å). Run on
copies of the guard's projects.

## Start, arms, seeds

- Start (held-out): the inputs of the tutorial benchmark's first Refine3D of the set: `particles` = its full-size
  Extract job, `poses` and `reference` = its InitialModel job (ab initio map and poses; H5: the route with 10 classes,
  the de novo route the page reports with a right map). Symmetry as stated on that page. Every other setting is the
  job's default at the frozen commit. Development cases: the guard's inputs and settings (`pad` 2; four of the five
  start from a map without poses).
- Arms:
  - `off`: `local_reg` false, `membrane` off (Refine3D's defaults before 2026-11-12);
  - `on`: the defaults (`local_reg` true, `membrane` auto);
  - `lr` (secondary, descriptive): `local_reg` true, `membrane` off, to separate the regularisation from the
    membrane switch.
- Seeds: Refine3D has no random seed (the half split is a fixed permutation, the search is deterministic), so a seed
  is the start-pose jitter of `scripts/soft_insert_eval.py` (`abinitio.START_JITTER`, the hook the development
  comparisons used for paired seeds): every start pose turned by a random rotation with N(0, 1 deg^2) rotation-vector
  components and shifted by N(0, 0.5 Å^2) per axis, seeds 0, 1, 2. The same seed gives the same jitter in every arm,
  so runs are paired by seed. Where a case starts without poses (four development cases) the first iterations search
  all orientations and the jitter is expected to matter little; the spread there is run-to-run noise, and is reported
  as that.
- One process per set on one GPU runs its nine jobs one after another (labels `lrh_<arm>_s<seed>`); the order of the
  arms rotates with the seed (off on lr / on lr off / lr off on) so that no arm always pays the first read of the
  particle stacks. The effective settings of every job (from its job file) and the `membrane` record of its summary
  go into the record.

## Scoring

- Model: the deposited model (waters removed; H4 the two subunits' models merged, H5 the biological assembly), placed
  once per set as one rigid body by `modelfit.fit_model` (global search, both hands) in the half-map average of the
  reference refinement = the tutorial benchmark's first Refine3D of the set (same inputs, `local_reg` off, made
  before this experiment), and then fixed for every run of the set. A placement in the mirrored hand mirrors every
  map before scoring. Development cases: the guard's placed models.
- Primary score: mean map-model FSC of the half-map average in the model's mask (`modelval.validate`, 3 Å about
  the atoms) over the set's band, key `mm_<band>` of `soft_insert_eval.py score`.
- Band rule (held-out, from the reference refinement's resolution d, fixed above): from 1.15 d to
  max(0.9 d, 2.1 x pixel size), each rounded to 0.1 Å. Secondary band: 6 Å to 1.15 d.
- Also recorded per run: map-model FSC 0.5; half-map FSC 0.143 (corrected, `half_cm_143_a`) in one common mask per
  set (held-out: the reference refinement's mask; development: the mask of the `off` arm's seed 0); the job's own
  resolution; the job's seconds (median over the seeds per arm; the card is named; nodes shared with other users'
  jobs, so seconds are measured under possible CPU contention and labelled so).

## Analysis fixed in advance

- Per set: paired differences on - off per seed, their mean D and standard deviation s (n - 1); the set reads
  **improved** if D > T, **worse** if D < -T, **unchanged** otherwise, T = max(0.004, 2 s / sqrt(3)) (0.004: the
  guard's tolerance, above its repeat noise of 0.0006 - 0.002).
- `local_reg` (the defaults) **helps on held-out data** if at least half of the held-out sets read improved, none
  reads worse, and the median D over the sets is above 0.004. It **does no harm** if no held-out set reads worse.
  With five sets no significance test has power; counts and per-set numbers are the result.
- Descriptive only: the same for lr - off and on - lr; the split by type (the development sets gained 0.09 - 0.14 on
  two membrane proteins and 0.00 - 0.01 on soluble ones, so membrane / flexible sets are expected to gain more);
  half-map resolution and seconds per arm.
- A run that fails or ends in a wrong map (map-model FSC 0.5 coarser than 10 Å) is reported as such and stays in the
  differences if it has a score; a seed without a score in one arm drops out of the pairs and is counted.
- Development sets: the same table, to replace the single runs of docs/local-regularisation.md.

## Density modification

- Input: the unfiltered half maps and the mask of the `on` arm's seed 0 job of each held-out set (and X1, apart).
- Celeris: `denmod.density_modify` with `DensityModifySettings()` defaults at the frozen commit, as run by
  `scripts/denmod_eval.py` (mask = the refinement's), one GPU; time = the call's own seconds.
- Phenix 2.1-6048 `phenix.resolve_cryo_em`, defaults, with the half maps, a sequence file (the RCSB FASTA of the
  deposited entry, each entity written once per chain it lists, so all copies; H4: both entries) and
  `resolution` = the refinement job's reported resolution; `nproc=16`. Wall time by `/usr/bin/time`; CPU model, core
  count and the exact command line go into the record. A run Phenix refuses is a failure with the reason from its
  log; no setting is changed to make it pass.
- Score (`denmod_eval.py`, as the development comparison): the set's placed model docked into the input average
  (hand checked, scale refined); mean map-model FSC in the model mask over d_in to d_in - 0.6 Å (d_in = the input
  half maps' FSC 0.143; the band ends at Nyquist where d_in - 0.6 Å lies beyond it) for the input average, the
  Celeris map and the Phenix map (`--compare`). Also recorded: FSC_x (the cross-validated FSC 0.143 of the Celeris
  output), the same quantity for Phenix's half maps, map-model FSC 0.5, the band 6 Å to d_in.
- Reading, fixed in advance: DensityModify **improves the map on held-out data** if its score is above the input's on
  at least four of the five sets and on no set below it by more than 0.01. Against Phenix only counts are given:
  sets where Celeris is higher by more than 0.02, within 0.02, lower by more than 0.02. One map per set, no seeds.

## Commands

Paths are placeholders. `<cfg>` is the private configuration (projects, job numbers, model files).

```
python scripts/localreg_heldout.py dock <cfg> <case>
python scripts/localreg_heldout.py run <cfg> <case> --arms off on lr --seeds 0 1 2
python scripts/localreg_heldout.py score <cfg> <case>
python scripts/localreg_heldout.py collect <cfg> --out localreg-heldout-2026-11-17.json
```
`run` calls, per job, `soft_insert_eval.py refine <project> --label lrh_<arm>_s<seed> --particles P --poses Q
--reference R --sym S --common <case settings> --set <arm settings> --jitter 1.0,0.5,<seed>` with the arm settings
`local_reg=False,membrane=off` (off), none (on), `membrane=off` (lr); `score` calls `soft_insert_eval.py score
<project> --jobs <labels> --model <placed model> [--flip] --mask-job <common mask job> --bands <band> <secondary>`.

```
phenix.resolve_cryo_em half_map_file_name_1=<half1> half_map_file_name_2=<half2> seq_file=<seq.fa> resolution=<d> nproc=16
python scripts/denmod_eval.py --half1 <half1> --half2 <half2> --mask <mask> --model <placed model> --out <dir> \
    --compare phenix=denmod_map.ccp4,denmod_half_map_1.ccp4,denmod_half_map_2.ccp4
```

## Results

Record: `records/data/localreg-heldout-2026-11-17.json` (anonymous case IDs; per run: scores, half-map
resolution, seconds, effective settings, `membrane` record; per set: paired differences and readings; DensityModify
scores and Phenix command / timing). All 99 refinements finished (9 per case); none failed, none ended in a wrong map
(map-model FSC 0.5 at most 5.87 Å, H2 `off` seed 1). Every seed is in every pair.

### local_reg (the defaults, `on`) against `off`

Primary score: mean map-model FSC over the set's band, mean of 3 seeds (sd). D = mean paired difference on - off,
s = its sd, T = max(0.004, 2 s / sqrt(3)).

| Case | Type | Band (Å) | off | on | lr | D (on - off) | s | T | Reading |
|---|---|---|--:|--:|--:|--:|--:|--:|---|
| H1 | membrane | 3.6 - 2.8 | 0.4844 (0.0004) | 0.5219 (0.0005) | 0.5222 (0.0005) | +0.0375 | 0.0005 | 0.0040 | improved |
| H2 | membrane | 4.6 - 3.6 | 0.3584 (0.0061) | 0.4521 (0.0038) | 0.4312 (0.0018) | +0.0937 | 0.0028 | 0.0040 | improved |
| H3 | flexible | 4.6 - 3.6 | 0.2713 (0.0002) | 0.3078 (0.0003) | 0.3023 (0.0004) | +0.0365 | 0.0003 | 0.0040 | improved |
| H4 | soluble | 3.6 - 2.9 | 0.3791 (0.0007) | 0.3904 (0.0007) | 0.3904 (0.0007) | +0.0113 | 0.0002 | 0.0040 | improved |
| H5 | soluble | 3.7 - 3.2 | 0.4791 (0.0083) | 0.4902 (0.0072) | 0.4902 (0.0071) | +0.0111 | 0.0154 | 0.0178 | unchanged |

Per-seed differences on - off: H1 +0.0371 / +0.0374 / +0.0381; H2 +0.0910 / +0.0935 / +0.0965; H3 +0.0368 / +0.0365 /
+0.0363; H4 +0.0115 / +0.0112 / +0.0113; H5 -0.0037 / +0.0271 / +0.0099.

Reading, as fixed above: 4 of 5 held-out sets improved, 1 unchanged, 0 worse; median D 0.0365 (> 0.004). The
defaults **help on held-out data** (improved on at least half, none worse, median above 0.004) and **do no harm** (no
set worse). H5 reads unchanged because its seed spread is large (s 0.0154; seed 0 -0.0037, seed 1 +0.0271), not
because the mean is small: its mean D (+0.0111) is the same size as H4's.

Split by type (descriptive): membrane +0.0375, +0.0937; flexible +0.0365; soluble +0.0113, +0.0111. As expected from
the development sets, membrane / flexible sets gain more, but H1 (a membrane protein where `membrane` auto did not
switch on) and H3 gain about 0.037 from `local_reg` alone.

X1 (exposed, apart from the counts): off 0.6366, on 0.6880, lr 0.6879; D +0.0514, s 0.0039, T 0.0045, improved.

Descriptive, lr - off and on - lr (same rule):

| Case | lr - off | Reading | on - lr | Reading | `membrane` auto in `on` |
|---|--:|---|--:|---|---|
| H1 | +0.0379 | improved | -0.0003 | unchanged | not detected (3 / 3 seeds) |
| H2 | +0.0728 | improved | +0.0209 | improved | detected (3 / 3) |
| H3 | +0.0310 | improved | +0.0055 | improved | detected (3 / 3) |
| H4 | +0.0113 | improved | +0.0000 | unchanged | not detected |
| H5 | +0.0112 | unchanged | -0.0001 | unchanged | not detected |
| X1 | +0.0513 | improved | +0.0001 | unchanged | not detected |

Where `membrane` stays off, on and lr are the same jobs up to run-to-run noise (|on - lr| <= 0.0003). Where it
switches on (H2, H3), it adds 0.021 and 0.006 on top of `local_reg`.

Half-map FSC 0.143 in the set's common mask (Å, mean of 3 seeds) and median seconds per job (off / on / lr):

| Case | off | on | lr | Seconds off / on / lr |
|---|--:|--:|--:|---|
| H1 | 3.11 | 2.87 | 2.87 | 942 / 1112 / 984 |
| H2 | 4.04 | 3.42 | 3.50 | 127 / 276 / 163 |
| H3 | 3.95 | 3.74 | 3.79 | 1110 / 1502 / 1148 |
| H4 | 3.17 | 3.14 | 3.14 | 814 / 834 / 829 |
| H5 | 3.07 | 3.10 | 3.10 | 51 / 56 / 55 |
| X1 | 3.94 | 3.65 | 3.65 | 82 / 100 / 97 |

H5's half-map resolution is 0.03 Å coarser with `local_reg` (FSC noise; the set is at 1.03 x Nyquist, 3.00 Å) while
its band score is higher. Seconds: one RTX 4500 Ada per case, shared nodes (possible CPU contention). The `membrane`
mode costs time where it switches on (H2 x2.2, H3 x1.35 over off).

### Development sets (seed repeats; not part of the held-out verdict)

| Case | Type | Band (Å) | off | on | lr | D (on - off) | s | T | Reading | on - lr |
|---|---|---|--:|--:|--:|--:|--:|--:|---|--:|
| D1 | membrane | 4.5 - 3.6 | 0.5258 | 0.6667 | 0.6440 | +0.1409 | 0.0019 | 0.0040 | improved | +0.0227 |
| D2 | membrane | 4.5 - 3.6 | 0.4864 | 0.5869 | 0.5750 | +0.1005 | 0.0078 | 0.0090 | improved | +0.0119 |
| D3 | soluble | 3.5 - 2.8 | 0.5223 | 0.5270 | 0.5270 | +0.0047 | 0.0018 | 0.0040 | improved | 0.0000 |
| D4 | soluble | 3.5 - 3.0 | 0.6153 | 0.6267 | 0.6267 | +0.0114 | 0.0016 | 0.0040 | improved | 0.0000 |
| D5 | membrane | 4.0 - 3.3 | 0.4694 | 0.4847 | 0.4820 | +0.0153 | 0.0036 | 0.0042 | improved | +0.0027 |

5 of 5 improved, 0 worse, median D 0.0153. D3 reads improved by 0.0007 above T. The single-run gains of
docs/local-regularisation.md (0.09 - 0.14 on two membrane sets, 0.00 - 0.01 on soluble ones) hold with seeds. Held-out
gains on soluble sets (+0.011) are in the development range; on membrane / flexible sets (+0.037 - 0.094) they are
below D1 / D2 and above D5. `membrane` auto switched on in D1, D2, D5 (3 / 3 seeds each), not in D3, D4.

### DensityModify (held-out)

Input: `on` arm seed 0 half maps and mask. Score: mean map-model FSC over d_in to d_in - 0.6 Å, as recorded (4
decimals). FSC_x: Celeris output's cross-validated FSC 0.143.

| Case | d_in (Å) | Band (Å) | Input | Celeris | Phenix | Celeris - input | Celeris - Phenix | Celeris FSC_x (Å) | Celeris s | Phenix wall s |
|---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|
| H1 | 2.92 | 2.92 - 2.32 | 0.2040 | 0.2597 | 0.3095 | +0.0557 | -0.0498 | 2.71 | 9.1 | 188 |
| H2 | 3.43 | 3.43 - 2.83 | 0.1102 | 0.1472 | 0.1569 | +0.0370 | -0.0097 | 3.19 | 17.2 | 230 |
| H3 | 3.75 | 3.75 - 3.15 | 0.1078 | 0.1615 | 0.1068 | +0.0537 | +0.0547 | 3.48 | 21.3 | 1090 |
| H4 | 3.15 | 3.15 - 2.55 | 0.1734 | 0.2789 | 0.2990 | +0.1055 | -0.0201 | 2.96 | 20.2 | 1593 |
| H5 | 3.19 | 3.19 - 2.59 | 0.2831 | 0.3449 | 0.3238 | +0.0618 | +0.0211 | 3.03 | 9.6 | 189 |
| X1 (apart) | 3.65 | 3.65 - 3.05 | 0.3804 | 0.4582 | 0.4675 | +0.0778 | -0.0093 | 3.37 | 9.5 | 106 |

Reading, as fixed above: the Celeris score is above the input's on 5 of 5 held-out sets and below it on none, so
DensityModify **improves the map on held-out data**. Against Phenix (counts only, held-out): Celeris higher by more
than 0.02 on 2 (H3, H5), within 0.02 on 1 (H2), lower by more than 0.02 on 2 (H1, H4). H4 (-0.0201) and H5
(+0.0211) are within 0.0011 of the 0.02 line at the recorded 4-decimal precision. Phenix's map scores below the input
on H3 (-0.0010).

Also recorded, not part of the reading: Phenix's maps have a lower CC in the model mask than the input on every set
(e.g. H3 0.23 vs 0.61; H1 0.60 vs 0.70) while their band FSC is higher on 4 of 5, and on H1 Phenix's map-model FSC 0.5
and the cross-validated FSC of its half maps read 116.7 Å and 175 Å. Not
investigated; the band score is the protocol's measure. Phenix: version 2.1-6048, defaults, `nproc=16`, Xeon Silver
4114 (2 x 10 cores), exit 0 on every set. Celeris: one RTX 4500 Ada, no warnings.

## Run notes

- 2026-11-17, 18:49 - 22:40 (cluster). Frozen code: commit 407d253e (the commit that adds this file) on every run;
  `scripts/localreg_heldout.py` SHA-256 1b6a1418ec45...b5 at start and end, unchanged: no harness fix was needed.
- Hardware: held-out cases and X1 on one RTX 4500 Ada (24 GB) each, EPYC 9174F hosts; development cases on one RTX
  A5000 (24 GB) each, Xeon Gold 6226R hosts; torch 2.12.0+cu130. Nodes shared with other users' jobs.
- One process chain per case (dock, nine refinements in rotating arm order, scoring); then DensityModify on the
  `on` seed 0 maps (Phenix first, then Celeris and the scores, on one node).
- H5: the first DensityModify scoring job ran without the Phenix comparison; the scoring alone was re-run once on the same inputs with `--compare`. The Celeris result reads the same (FSC_x
  3.03 Å); the record holds the second run.
- Model placement in the mirrored hand (every map mirrored before scoring): H1 - H4; H5 and X1 in the deposited
  hand. Placement CC 0.68 - 0.82, other hand 0.15 - 0.48.

## Post-fix rerun (bf535b1b, 2026-11-27)

Why: 1767a42a (2026-11-25) gives each half reference the dynamic mask of its own map and adds a second leakage
correction to the corrected masked FSC; every refinement above predates it. The C6 protocol ran again at bf535b1b:
same harness (`scripts/localreg_heldout.py`, unchanged since 407d253e except a docstring path), cfg, bands, arms, seeds
and rotating order, one LSF job per case. Deviations: job labels `lrr_<arm>_s<seed>` through a 6-line wrapper that
patches `label()` (the harness reuses a finished job of the same label); held-out placements copied from the 11-17
run (fixed once per set); fresh copies of the development (guard) projects, whose 11-17 copies are gone, with the
new `lrr_off_s0` as D common mask; the first D1-D5 submissions failed on the missing projects and were resubmitted
once. GPU: H1, H3, H4, X1 RTX 4500 Ada (as on 11-17), H2, H5 RTX PRO 4500 Blackwell, D1-D5 RTX A5000 (as on 11-17).
Effective settings identical to 11-17; `membrane` auto in the same cases (H2, H3, D1, D2, D5; 3 / 3 seeds). All 99
refinements + 9 of X1 finished, none failed; largest map-model FSC 0.5 5.89 A (H2): no wrong map. The tables above
stay as the historical run; the values here are the current ones. Details: postfix-rerun-2026-11-27.md (section H).

| Case | off / on / lr, 11-17 | off / on / lr, bf535b1b | D (on - off) | s / T | Reading |
|---|---|---|---|---|---|
| H1 | 0.4844 / 0.5219 / 0.5222 | 0.4857 / 0.5218 / 0.5217 | +0.0375 -> +0.0361 | 0.0021 / 0.0040 | improved |
| H2 | 0.3584 / 0.4521 / 0.4312 | 0.3514 / 0.4518 / 0.4323 | +0.0937 -> +0.1004 | 0.0043 / 0.0050 | improved |
| H3 | 0.2713 / 0.3078 / 0.3023 | 0.2717 / 0.3084 / 0.3024 | +0.0365 -> +0.0367 | 0.0003 / 0.0040 | improved |
| H4 | 0.3791 / 0.3904 / 0.3904 | 0.3872 / 0.3979 / 0.3979 | +0.0113 -> +0.0108 | 0.0008 / 0.0040 | improved |
| H5 | 0.4791 / 0.4902 / 0.4902 | 0.4780 / 0.4916 / 0.4905 | +0.0111 -> +0.0136 | 0.0058 / 0.0066 (was 0.0154 / 0.0178) | unchanged -> improved |
| X1 (apart) | 0.6366 / 0.6880 / 0.6879 | 0.6373 / 0.6881 / 0.6881 | +0.0514 -> +0.0507 | 0.0003 / 0.0040 | improved |
| D1 | 0.5258 / 0.6667 / 0.6440 | 0.5259 / 0.6680 / 0.6497 | +0.1409 -> +0.1421 | 0.0056 / 0.0065 | improved |
| D2 | 0.4864 / 0.5869 / 0.5750 | 0.4892 / 0.5943 / 0.5803 | +0.1005 -> +0.1050 | 0.0094 / 0.0108 | improved |
| D3 | 0.5223 / 0.5270 / 0.5270 | 0.5223 / 0.5271 / 0.5271 | +0.0047 -> +0.0048 | 0.0003 / 0.0040 | improved |
| D4 | 0.6153 / 0.6267 / 0.6267 | 0.6148 / 0.6267 / 0.6267 | +0.0114 -> +0.0120 | 0.0008 / 0.0040 | improved |
| D5 | 0.4694 / 0.4847 / 0.4820 | 0.4756 / 0.4910 / 0.4878 | +0.0153 -> +0.0153 | 0.0008 / 0.0040 | improved |

Per-seed on - off: H1 +0.0339 / +0.0380 / +0.0365; H2 +0.1035 / +0.0955 / +0.1022; H3 +0.0371 / +0.0365 / +0.0366;
H4 +0.0116 / +0.0106 / +0.0101; H5 +0.0132 / +0.0195 / +0.0080 (was -0.0037 / +0.0271 / +0.0099).

Reading, by the rule fixed above: 5 of 5 held-out sets improved (was 4 improved, 1 unchanged), 0 worse; median D
0.0361 (was 0.0365): the defaults help on held-out data and do no harm, as before. Development: 5 of 5 improved,
median 0.0153; D3 again just above T (0.0048 vs 0.004). X1 improved (+0.0507).

lr - off / on - lr, bf535b1b: H1 +0.0360 improved / +0.0001 unchanged; H2 +0.0809 / +0.0195 improved; H3 +0.0307 /
+0.0060 improved; H4 +0.0107 improved / 0.0000 unchanged; H5 +0.0125 improved (was unchanged) / +0.0011 unchanged; X1
+0.0508 improved / 0.0000 unchanged; D1 +0.1238 / +0.0183, D2 +0.0911 / +0.0140 (both improved), D5 +0.0121 improved /
+0.0032 unchanged.

Half-map FSC 0.143 in the set's common mask (A, mean of 3 seeds, off / on / lr), 11-17 -> bf535b1b: H1 3.113 / 2.867 /
2.868 -> 3.126 / 2.880 / 2.877; H2 4.037 / 3.422 / 3.500 -> 4.044 / 3.421 / 3.517; H3 3.951 / 3.740 / 3.794 -> 3.946 /
3.745 / 3.815; H4 3.166 / 3.138 / 3.139 -> 3.149 / 3.129 / 3.129; H5 3.066 / 3.103 / 3.102 -> 3.095 / 3.076 / 3.070; X1
3.937 / 3.654 / 3.654 -> 3.941 / 3.645 / 3.644: within 0.05 A of 11-17 everywhere except D4 on / lr 3.079 -> 3.006 A
(the corrected masked FSC got the second leakage correction).

Not rerun: DensityModify (held-out) and the Phenix comparison (their inputs are the 11-17 `on` seed 0 maps; the new
`lrr_on_s0` maps exist); the placement CCs (placements copied). The seconds per job (shared nodes) are not from this
rerun; the Celeris times are being re-measured on current code.

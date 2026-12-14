# Template route vs classical route, movies to map on one GPU (2026-12)

Status: protocol committed 2026-12-02 (f4cd161b) before any timed run; K1 run 2026-12-02 22:31-23:01 at 2263bda3,
results below. Verdict: the template route gave an equal-or-better map with no sign of template bias, but it was
not faster on this set (total time ratio C / T 0.855). The protocol section is unchanged; deviations are listed at the
end.

Question: for a sample whose structure is known, does 2D template matching (TemplateMatch) in place of picking, 2D
classification and ab initio reach the same final map faster, on the same movies, the same GPU and the same Celeris
version? This is evidence for the manuscript's 2DTM section; no new job type and no new setting is made for it (existing
jobs and settings only).

Earlier work this does not reuse as a result: a pilot ran the template route on two public
beta-galactosidase sets (records/benchmarks/tm2d-spa-showcase.md, "Part 1 / 2: beta-gal pair"), on a loaded machine
and without a classical arm. Its job times guided the planning only; every number reported here comes from the runs
below.

## Protocol (fixed before running)

### Data

- Case K1 (primary): a public beta-galactosidase single-particle set (E. coli LacZ, D2, a ligand bound in each active
  site; Falcon III TIFF movies, 0.68 A/px, 75 frames, 65.53 e/A2, 300 kV). Subset rule: the movie paths sorted by
  name, every second one starting with the first (281 of 562). The rule halves the disk and I/O; it uses no result.
- Case K2 (optional, only if the GPU slot allows after K1): a second public beta-galactosidase set from the same
  deposition series with another ligand, the same rule, models swapped (K1's evaluation model is K2's template model
  and the reverse).
- Case IDs are anonymous; the mapping to entries and model codes is kept in
  a private file outside the repository.

### Models (deposited, both from the same protein, never built into our maps)

- Model T (template): the deposited model of the OTHER set of the pair (K1: K2's model), protein only (ligand, Mg2+,
  Na+ and waters removed), with the omit residues (below) deleted from all four chains. Template map: ModelMap at
  3.0 A, 1.0 A/px, D2 (as the pilot), made once before the timed runs (its time, ~5 s, is added to arm T).
- Model E (evaluation): the deposited model of the set itself, with its ligand. It is used only for scoring; it is not
  the template. Model T and model E are near-identical in coordinates (same protein, same group), so map-model FSC
  alone cannot show template bias; the omit test and the ligand (absent from the template) carry that question.
- Omit region, chosen by a rule on model T alone (scripts/tm2d_vs_classical.py omit-select): of the windows of 12
  contiguous residues of chain A whose mean C-alpha neighbour count (10 A, all chains) is in the chain's lowest
  quarter, with no atom within 8 A of another chain and every C-alpha at least 12 A from the ligand site, the one with
  the lowest mean B-factor: residues 705-716 (mean B 21.3 A2 against the model's 25.7; an ordered surface segment).
  These 12 residues are deleted from every chain of model T, and TemplateMatch also sets the template to zero inside a
  12 A sphere around them (`omit_sphere` (-31.52, 16.32, -32.26, 12) A from the map centre, every D2 copy; z mirrored
  with the template's hand, below). The sphere's other residues are left out of the template too; the score below
  uses the 48 deleted residues.

### Hardware

One RTX 5090 (32 GB) in a workstation (AMD Threadripper PRO, 16 cores / 32 threads, 122 GB RAM), movies and project on
its local NVMe disk. Both arms run one after the other on that GPU, held through the machine's GPU ledger; jobs go
through the project queue in their own processes (scripts/e2e_bench.py run, queued, not inline). Host memory capped at
40 GB (a systemd scope, MemoryMax). PyTorch and CUDA as installed on the workstation, recorded with the result.
Celeris: this branch's commit (the protocol commit plus nothing else; recorded).

Clean-host rule: the run starts only when, for a minute, the processes that are not ours use at most 2 CPU cores in
total and no other process holds the GPU (scripts/tm2d_vs_classical.py timed). During the run a sampler records every
10 s the other processes' CPU use, any other GPU process, GPU utilisation and memory, host memory and disk
utilisation. A stage is clean if the other processes stayed at or below 2 cores on average and no other process used
the GPU while it ran. An arm with a stage that is not clean is run again (from its first stage, in a new project
sharing nothing but the movies, same order) when the host is clean; if that is not possible, the arm's time is not
reported (no loaded rows).

### The arms (same movies, same micrographs, same Celeris version, same GPU)

Shared stage (run once, its time counted in both totals): Import -> MotionCtf (apix 0.68, dose 65.53, defaults
otherwise) -> Curate (preset **CTF better than 6 Å**).

Arm C (classical; the route of docs/agent-guide.md, steps 3-10, without polishing):
1. Pick (blob, `diameter_a` 150 A: the beta-gal value of the shipped tutorials), on the curated micrographs.
2. Extract preset **64 px for 2D cleanup**.
3. Class2D preset **Fast cleanup (64 px)** (K 50, one run), one round.
4. Select `mode` auto (autoselect.py at its defaults). People's time cannot be measured, so the class choice is a fixed
   automatic rule written here in advance and applied without edits. The job guide says mode auto only proposes;
   that is the price of an unattended comparison and is stated with the result.
5. InitialModel preset **With symmetry**, `sym` D2.
6. Extract of the selected particles re-centred on the ab initio poses (`select`, `recenter`), `particle_a` 204 A,
   `box_px` 448 (the automatic raw box, then Fourier-cropped to 448 px).
7. Refine3D (Standard, D2) from the ab initio poses -> CtfRefine (defaults) -> Refine3D (Standard, D2): the final map.

Arm T (template route):
1. TemplateMatch at defaults (mode fast: the cascade; 3.5 A, 2.5 / 1.5 deg, 13 defocus planes, threshold for one
   expected false positive per micrograph), `sym` D2, `template_file` model T's map, `omit_sphere` as above,
   `diameter_a` 0 (from the template), on the curated micrographs. The template's hand is mirrored because TIFF
   movies are read in file row order (e2e_bench.py `flip_hand` auto; docs/benchmark-bgal-movies.md describes the y-mirror).
2. Extract of every TemplateMatch pick with the same settings as arm C's step 6 (`particle_a` 204 A, `box_px` 448).
3. Refine3D (Standard, D2) from the TemplateMatch poses -> CtfRefine -> Refine3D: the final map. The same post steps
   as arm C.

Control (run in the same session, not counted in arm T): Reconstruct at the TemplateMatch poses (no refinement) and
e2e_bench.py's omit check of it against arm C's final map (the template-bias check at the matching poses).

Order: shared stage, arm C, control, arm T (e2e_bench.py runs the default arm first because the omit check needs
arm C's map). One run per arm.

Driver: `scripts/e2e_bench.py run CONFIG --arms default,tm --select auto --gpus GPU-<uuid>` under
`scripts/tm2d_vs_classical.py timed`; the config's `curate`, `extract_2d`, `class2d`, `extract_full` and template
`diameter_a` keys (added to e2e_bench.py for this record, opt-in) fix the route above instead of the Next button's.

### Measures

- Wall time per job (the job's own `seconds`), per arm and in total from movies to the final map (shared stage +
  arm), queue waits apart; GPU-hours (seconds x GPUs). Also the part after the shared stage, since MotionCtf is the
  same job for both.
- Particles in the final refinement (after its duplicate removal).
- FSC 0.143 resolution of the final map by the repository rule (corrected masked FSC, maputil.resolution_from_fsc),
  and the B-factor of the refinement's own sharpening.
- Map-model FSC 0.5 against model E (e2e_bench.py score: model E docked into the half maps' average, both hands,
  FSC in the model mask), and the band means 8-5, 5-4, 4-3.5, 3.5-3, 3-2.5 A.
- Template bias, required:
  - Omit score: per-residue Q-score (Pintilie et al. 2020) of model E docked into each final map
    (scripts/tm2d_vs_classical.py omit-score); omit ratio = mean Q of the 48 omitted residues / mean Q of all protein
    residues, in arm T's and arm C's final maps (and in the control reconstruction at the matching poses).
  - The ligand (absent from the template): the same ratio for the ligand residues of model E (4 copies).
  - e2e_bench.py's omit check at the matching poses (density inside the sphere relative to the rest, against arm C's
    map; the template's own value as the zero control).
  - Picks on noise: TemplateMatch (an audit run outside the release, the arm-T job's template and settings) on
    phase-randomised copies (seed 0) of 30 of the curated micrographs (every k-th in movie order), and on the same 30
    as they are; picks per micrograph at each micrograph's own threshold.
- Host load per stage (the sampler) and the hardware (GPU, CPU, disk) with the result.

### Reading rule (written in advance)

"The template route reaches an equal map faster" is written only if all of these hold for K1:
1. Total time ratio (arm C / arm T, movies to final map) > 1, both arms clean; the ratio after the shared stage is
   reported beside it.
2. Map-model FSC 0.5 against model E: arm T within 0.1 A of arm C or better.
3. The omitted region is present in arm T's final map: its omit ratio at least 0.9 x arm C's.
4. The ligand is present in arm T's map: its ratio at least 0.9 x arm C's.
5. Picks on phase-randomised micrographs average at most 2 per micrograph (the threshold's nominal rate is 1), against
   the real micrographs' count beside it.
If 1 holds and any of 2-5 fails, the record says which and does not claim equal quality. If arm C fails (no class
kept, ab initio wrong), that is reported as the classical route's result at this fixed rule, with no rescue by hand.
Resolution differences below 0.05 A are FSC noise (one phase-randomisation draw of the corrected FSC moved the 0.143
crossing by 0.05-0.09 A).

References for template bias: Henderson 2013 (Einstein from noise; doi 10.1073/pnas.1314449110); Rickgauer, Grigorieff
& Denk 2017 (2DTM; doi 10.7554/eLife.25648); Lucas, Himes & Grigorieff 2023 (baited reconstruction, the omit test;
doi 10.7554/eLife.90486); Zhang, Grant & Grigorieff 2026 (reconstruction at 2DTM poses, bias judged by omitted
regions; doi 10.7554/eLife.109790); Q-score: Pintilie et al. 2020 (doi 10.1038/s41592-020-0731-1). DOIs checked
against Crossref on 2026-12-02.

Out of scope here: a cryoSPARC arm (no instance is available on the timing GPU under the compute limits), polishing
(the same job for both arms; left out of both), people's time.

Result files: records/data/tm2d-vs-classical.json (scripts/tm2d_vs_classical.py record; paths removed).

## Results

Case K1, one RTX 5090 (32 GB, driver 615.71), Threadripper PRO 9955WX (32 threads), project and movies on the
workstation's NVMe disk, host memory capped at 40 GB; Celeris 2263bda3, PyTorch 2.14.1+cu130. The host was clean by the
protocol's rule for every job (other processes 0.14-0.24 cores on average, at most 1.15; no other process with >= 1 GB
on the GPU); Import (0.4 s) ran before the first sample, inside the clean minute the gate measured. Data file:
records/data/tm2d-vs-classical.json.

Movies to micrographs (shared): 281 movies, 7 unreadable (skipped by MotionCtf), 274 micrographs, Curate kept 261.

| Stage | Arm C (classical) | s | Arm T (template) | s |
|---|---|---|---|---|
| shared | Import, MotionCtf, Curate | 564.2 | the same jobs | 564.2 |
| particles | Pick (39,339 picks) | 28.1 | TemplateMatch (33,289 picks, 127.5 per micrograph, z >= 7.384) | 126.7 |
| | Extract 64 px | 12.3 | | |
| | Class2D K 50 | 36.7 | | |
| | Select auto (25,742 kept) | 1.3 | | |
| | InitialModel D2 | 29.8 | template map (ModelMap, made before the run) | 5.2 |
| full-size cut | Extract re-centred, 450 px at 0.870 A | 27.1 | Extract, 450 px at 0.870 A | 46.8 |
| refinement | Refine3D (2.56 A) | 112.5 | Refine3D from the TemplateMatch poses (2.53 A) | 141.0 |
| | CtfRefine | 68.5 | CtfRefine | 92.5 |
| | Refine3D (final) | 143.1 | Refine3D (final) | 221.2 |
| **after the shared stage** | | **459.4** | | **633.4** |
| **movies to final map** | | **1,023.6** | | **1,197.6** |
| GPU-hours | | 0.284 | | 0.331 |

Queue waits between jobs: 0.1-2.3 s each. Control, not counted: Reconstruct at the TemplateMatch poses, 36.9 s.

| Final map | Arm C (job 13) | Arm T (job 19) |
|---|---|---|
| particles in the final refinement | 22,821 | 33,069 |
| FSC 0.143 (corrected, masked) | 2.30 A | 2.25 A |
| B-factor (the refinement's sharpening) | -70.6 A2 | -71.7 A2 |
| map-model FSC 0.5 vs model E (docked, model mask) | 2.308 A | 2.225 A |
| map-model band means 3.5-3 / 3-2.5 A | 0.930 / 0.803 | 0.939 / 0.837 |
| Q-score, all protein residues | 0.664 | 0.668 |
| omit ratio (48 omitted residues / all protein) | 0.997 | 0.999 |
| ligand ratio (4 copies / all protein) | 1.018 | 1.013 |
| hand against model E | as the model | mirrored (Deviation 4) |

Template-bias controls:
- Omit region: the 12 residues left out of the template (and the 12 A sphere around them) are as well resolved in
  arm T's map as the rest of the protein (Q ratio 0.999, every chain 0.666-0.668) and as in arm C's map, made without
  any template (0.997). At the matching poses before any refinement (control, job 16: 2.51 A, map-model 2.48 A) the
  ratio was 0.998, and e2e_bench.py's omit check gave a recovery of 0.98 of the rest's density inside the sphere
  (correlation with arm C's map inside 0.999), against -0.006 for the template itself.
- The ligand, absent from the template: Q ratio 1.013 in arm T, 1.018 in arm C, all four copies 0.674-0.678 in both.
- Picks on noise: 0 picks on 30 phase-randomised copies of curated micrographs at their own thresholds (median 7.384;
  highest null z 7.36), against 2,929 on the same 30 micrographs as they are (97.6 per micrograph).

Reading rule (as written in advance):
1. Time ratio C / T, movies to final map: 1,023.6 / 1,197.6 s = 0.855 (arm T's 628.2 s of jobs plus the template
   map's 5.2 s; after the shared stage 459.4 / 633.4 = 0.725). Not > 1: **not met**.
2. Map-model FSC 0.5: arm T 2.225 A against arm C 2.308 A (0.08 A better): met.
3. Omit ratio: arm T 0.999 >= 0.9 x 0.997: met.
4. Ligand ratio: arm T 1.013 >= 0.9 x 1.018: met.
5. Picks on noise: 0 per micrograph (<= 2): met.

So the statement "the template route reaches an equal map faster" is not made. The template route reached an equal or
slightly better map (2.23 vs 2.31 A map-model FSC 0.5) with no measurable template bias, in 1.17x the classical
route's time. Where the time went: TemplateMatch took 127 s against 108 s for Pick, Extract, Class2D, Select and
InitialModel together, and arm T refined 33,069 particles against 22,821 (Select auto kept 65 % of the blob picks), so
its full-size extraction and three refinement jobs took 502 s against 351 s. At this set's size (261 micrographs) the
2D route is short; the comparison says nothing about people's time (Select auto stands in for a person) or about
larger sets. One run per arm.

## Deviations

1. Disk (before any timed job, 2026-12-02): the project shares the workstation's system disk. The copied movies are
   deleted once MotionCtf has finished (config `delete_movies_after_motion`; both arms read only the micrographs, and
   neither arm polishes), between jobs, so no job's time includes it; every job stops before it starts if the disk has
   less than 150 GB free (config `min_free_gb`, recorded as a failure). The route and its settings are unchanged.
   Since 2026-12-03 the deletion runs only on a marked scratch copy (`.celeris_scratch_copy` in each movies folder,
   no symlinks; scripts/e2e_bench.py `deletable_movies`): a rerun copies the movies and writes the marker first.
2. Clean-host rule, GPU part (before any timed job, 2026-12-02): the workstation's desktop keeps two small clients on
   the GPU at all times (remote desktop ~0.8 GB, settings 0.06 GB), so "no other process holds the GPU" could never
   hold. Another process counts as other work on the GPU when it holds at least 1 GB (the GPU ledger's own limit for
   foreign processes); the small ones are recorded apart in the samples. The CPU part of the rule is unchanged.
3. Post steps (before any timed job, 2026-12-02): e2e_bench.py ran a post step only when the job page's Next button
   offered it; in the 8-movie dry run arm C's refinement was not offered CtfRefine (its suggestions led with
   RebalanceViews), so arm C stopped one refinement early while arm T did not. The config's `post_fixed` makes both
   arms run CtfRefine -> Refine3D as the protocol states; whether the Next button offered them is recorded.
4. Hand of the template (found after the run): the protocol, through e2e_bench.py's `flip_hand` auto, mirrored the
   template for TIFF movies. A map reconstructed at TemplateMatch poses takes the template's hand whatever the
   micrographs' orientation, so arm T's maps (jobs 16, 17, 19) are mirrored against model E, while the 2026-11-18
   pilot on the same movies with the template as made docked in the model's hand (FitModel hand_flipped False, two
   sets). Docking the two template files to model T: as made, not mirrored; flipped, mirrored. Picks and poses are
   hand-blind (a mirrored template matches the same particles), and every score here docks model E in both hands
   (e2e_bench.py score, tm2d_vs_classical.py omit-score: the model mirrored into a mirrored map), so the numbers are
   those of the hand-corrected map; a user would flip arm T's map before building. The harness default is fixed on
   a later change (auto no longer flips; 6dc3862d, with scripts/panel_run.py's template arm
   following the same rule in 5dfe3c10).
5. Box: `box_px` 448 was rounded by Extract to 450 px (0.870 A/px) in both arms.
6. Arm T's ratio counts the template map's 5.2 s (made on the CPU before the run) as the protocol says; the arm C
   column has no counterpart.
7. Code version: the protocol named its own commit (f4cd161b) as the version to run; the run was at 2263bda3. The
   commits between change only the harness (scripts/e2e_bench.py, scripts/tm2d_vs_classical.py, the config):
   items 1 and 3, the GPU part of item 2, the omit check of the control in a child process, the parent's GPU cache
   released before the scoring child, a time limit on scoring, `--no-gate` for untimed dry runs and a non-zero exit
   for an incomplete result. The celeris package is the same at both commits, so every job ran the same code.

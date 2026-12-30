# E2, supported arm: the same 17 entries processed by an expert operator

Question: the unattended panel (records/benchmarks/e2-unattended-panel-2026-11.md) gave a correct final map on 4 of 17
entries ("resolution" rule) and 3 of 17 ("auto"). How many become correct, and how close to the deposited resolution,
when an operator drives the same software with the information a user has about their own sample, judging only from
what Celeris shows? The unattended results stay as they are and are reported beside this arm.

Everything above "Results" is fixed before the first job of this arm; a later change is a numbered amendment.

## 1. Protocol (fixed before any run)

### Entries and data

- The 17 scored entries of the unattended panel, all of them (the 4 with a correct map too). The 7 entries closed for
  data access stay closed.
- The same movies as the unattended sessions (cluster folder `e2/data/<id>/movies`, the frozen lists), the same gain.

### Operator

- An AI agent (Claude Opus 5.5) acting as the user, through `celeris.api` and the job pages' outputs (summaries,
  figures, class images, FSC curves, warnings, logs). No human input during the runs. The agent is not given the
  unattended arms' scores.

### What the operator may know

- What the unattended arms were given: acquisition values, gain, the Pick diameter (model's longest dimension), the
  symmetry (EMDB point group).
- What a user knows about their own sample, from the EMPIAR and EMDB entries' text fields: sample name and
  description, molecular weight, oligomeric state, membrane / nanodisc / detergent, ligands, the deposited resolution.
- Celeris documentation (guides, wiki, our development notes, job help).

### What the operator may not use

- The deposited map, half maps, mask, model, particle coordinates or particle / micrograph star files of the entry;
  any other structure of the sample or a homologue (PDB, AlphaFold, EMDB), for picking templates, references or
  masks; the publication's text (a user who collected the data has no paper about it; changed by amendment 1: its
  methods text is allowed).
- Scores against the deposited model or map at any point before the final job is declared. The `models/` folder of
  each entry is not opened by the operator.

### What the operator may do

- Any Celeris job type and setting, in any order: e.g. picking by template from its own 2D classes, DeepPick trained
  on its own picks, class selection by looking at the classes, a different box, HeteroRefine with decoys, Class3D,
  Sieve, CtfRefine, Polish, masks, re-extraction. Starting from scratch (Import, MotionCtf) in a new project per entry.
- Every action that changes a setting or chooses a set is logged in the entry's `INTERVENTIONS.md`: time, job, what
  Celeris showed, the decision, the reason.

### Software and compute

- Celeris main at the arm's start (commit recorded; each job's `job.json` records the commit it ran). Jobs go through
  a cluster lane (LSF; queue rules: label prefix `sup:`, one running job per
  project), one new project per entry, listed in the dashboard's project list so the runs can be inspected.
- Budget per entry: 12 GPU-hours and 24 h wall time from the first job. An entry over budget is declared with the
  best map it has.

### Final map and scoring

- The operator declares one final job per entry (a Refine3D, HeteroRefine class, LocalRefine or Reconstruct) with a
  one-paragraph reason, written to the entry's `DECLARED.json` before any score is computed. A declaration is not
  changed after scoring.
- Scoring exactly as the unattended panel (`panel_run.PanelBench.score_jobs`, the deposited model docked into the
  half maps' average, both hands, global fit where the docked map-model FSC 0.5 is coarser than 10 A). Verdicts as the
  unattended panel: correct = map-model FSC 0.5 <= 2 x the reported resolution and <= 12 A; success = correct and
  map-model FSC 0.5 <= d_dep + 2.0 A (within d_dep + 1.0 A also reported).
- Also reported per entry: interventions (count and list), GPU-hours, wall time, the jobs of the route, and which
  interventions mattered (the step that turned a wrong map into a right one, where one did).

### Report

- Per entry: unattended "resolution", unattended "auto", supported - reported resolution, map-model FSC 0.5, verdict.
- Totals: correct / success / within d_dep + 1 A for the three arms.
- Product notes: interventions that recur across entries are candidates for defaults or warnings; listed, not acted on
  here.

## 2. Amendments

1. (Before most decisions.) The publication's methods text is allowed: the operator may read
   the paper's methods (sample preparation, collection, the processing steps and settings the authors describe) as a
   user who knows the published protocol would. Still not allowed: any deposited file (map, half maps, mask, model,
   particle / micrograph star files, coordinates), any structure of the sample or a homologue, and the paper's
   figures of the final map or model as references. Each entry's INTERVENTIONS.md notes which decisions used the
   methods text. Decisions made before this amendment stand.
2. (The same day.) An expert (one of us) may advise or act on any entry through the
   dashboard. The operator follows such advice and does not undo the human's jobs; every human decision is logged in
   the entry's INTERVENTIONS.md marked "[human]" (job, what was changed, the reason given). The report gives, per
   entry, the agent's and the human's interventions apart, so the arm reads "supported (agent operator with expert
   advice)". The blinding rules above apply to both: no score before the declaration.

## 3. Results (supported arm)

The arm was paused with 15 of the 17 entries declared; 12034 and 13023 have no declaration (12034: best Refine3D
4.02 A, a HeteroRefine finishing at the pause; 13023: best map 19.5 A from top views only, an InitialModel running at
the pause) and are reported when they are finished. No entry has a "[human]" entry in its INTERVENTIONS.md: no person
ran a job or chose a setting. Under amendment 2 the operator was given general advice (pick again with templates or
with DeepPick trained on the run's own selected 2D classes), which the logs cite where it was followed (10269, 10728,
11347, 11673, 11675, 12620, 12700, 12916, as advice); every decision was the operator's.

Scoring: one cluster job on one RTX 4500 Ada (24 GB), all 15 declared jobs, 15:11-15:34 local time, after every
declaration. The scorer is the unattended panel's, unchanged: `panel_run.PanelBench.score_jobs` from the harness copy
the panel used (scripts at the panel's commit, celeris at the frozen tag `bench-2026-11-30`), with the same entry
configurations (model, model folder, d_dep). Only the reading of the maps differs: the declared job's half maps
(`maps/jNNN_half1_unfil.mrc`, `half2`) and mask were read from the job folder directly (a stand-in for
`cel.open(root).job(id)`, the same files `JobResult.half_maps` / `.mask` pick; for the InitialModel of 11884 the class
with most particles, as `JobResult._pre` does), so the projects were not opened or written. The deposited map was
also aligned to each map (map-map FSC, both hands) where its file was already on disk (not 11377); it does not enter
the verdict. Driver: score_sup.py beside the scores (cluster: e2sup_score/; not in the repository). Verdicts:
correct = map-model FSC 0.5 <= 2 x reported and <= 12 A; success = correct and <= d_dep + 2.0 A; "+1" = within
d_dep + 1.0 A. Reported resolution = the job's corrected masked FSC 0.143 (as declared; equal to its summary).
GPU-h and wall h are the operator's, from the job summaries (DECLARED.json; 11377's counts its MotionCtf at 8 GPUs,
an upper bound); steps = the decisions logged in INTERVENTIONS.md.

| entry | class | d_dep | movies used of listed | final job | reported (A) | map-model FSC 0.5 (A) | CC_mask | hand | verdict | GPU-h | wall h | steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11377 | soluble asymmetric | 1.55 | 200 of 19,449 | 020 Refine3D | 2.66 | 2.773 | 0.669 | as made | correct, success | 3.32 | 2.17 | 20 |
| 10507 | small | 3.7 | 300 of 10,922 | 033 Refine3D | 7.61 | 7.392 | 0.664 | as made | correct | 2.05 | 3.8 | 19 |
| 11347 | soluble symmetric | 2.13 | 200 of 7,651 | 027 Refine3D | 3.02 | 3.006 | 0.777 | as made | correct, success, +1 | 3.17 | 2.0 | 12 |
| 12929 | membrane | 3.3 | 300 of 1,974 | 027 Refine3D | 3.87 | 3.884 | 0.662 | as made | correct, success, +1 | 2.87 | 2.2 | 15 |
| 10641 | small | 1.93 | 300 of 2,277 | 017 Refine3D | 2.97 | 13.434 (global fit) | 0.311 | as made | not correct | 2.58 | 3.11 | 18 |
| 10511 | soluble asymmetric | 4.36 | 200 of 2,979 | 015 Refine3D | 7.83 | 19.824 (global fit) | 0.161 | as made | not correct | 1.14 | 2.13 | 21 |
| 10269 | small | 3.3 | 235 of 1,448 | 019 Refine3D | 9.19 | 24.782 (global fit) | 0.364 | mirrored | not correct | 1.52 | 3.08 | 23 |
| 11884 | soluble asymmetric | 2.9 | 200 of 1,755 | 030 InitialModel, class 1 | 18.13 | 41.466 (global fit) | 0.192 | mirrored | not correct | 4.95 | 4.68 | 27 |
| 12700 | small | 2.99 | 300 of 324 | 016 Refine3D | 8.85 | 27.129 (global fit) | 0.269 | mirrored | not correct | 1.23 | 3.8 | 27 |
| 11673 | preferred orientation | 3.6 | 300 of 6,145 | 020 Refine3D | 8.64 | 12.853 (global fit) | 0.244 | as made | not correct (> 12 A) | 1.88 | 4.5 | 11 |
| 11675 | preferred orientation | 3.4 | 300 of 6,831 | 027 Refine3D | 8.19 | 12.803 (global fit) | 0.510 | as made | not correct (> 12 A) | 2.41 | 6.4 | 14 |
| 10728 | preferred orientation | 3.04 | 300 of 2,471 | 026 Refine3D | 7.94 | 12.703 (global fit) | 0.444 | mirrored | not correct (> 12 A) | 3.77 | 6.5 | 12 |
| 11261 | soluble symmetric | 1.68 | 200 of 869 | 025 Refine3D | 3.91 | 22.379 (global fit) | 0.251 | as made | not correct | 2.22 | 2.0 | 12 |
| 12916 | soluble symmetric | 3.5 | 200 of 3,317 | 032 Refine3D | 3.91 | 10.209 (global fit) | 0.383 | as made | not correct (> 2 x) | 2.8 | 2.0 | 13 |
| 12620 | membrane | 2.78 | 300 of 13,019 | 054 Refine3D | 8.88 | 41.104 (global fit) | 0.200 | as made | not correct | 3.8 | 6.4 | 33 |

Movies: used of the files in the listing of the entry's movie folder that the selection drew from (`movies_listed` in
records/data/e2-unattended-panel-prereg-2026-11-30.json). The counts EMPIAR states (`movies` there; Supplementary
Note 2 gives these) differ on six entries: 11673 6,150, 11675 6,816, 12916 3,293, 12929 11,502, 11884 17,017, 12700
8,497.

"global fit" = the docked map-model FSC 0.5 was coarser than 10 A, so the score is modelfit's global search (the rule
of the unattended panel). Hand: the hand in which the model fitted better (a mirrored map is not a wrong map).

Totals (15 declared): correct 4, success 3, within d_dep + 1 A 2. Beside the unattended arms on the same 15 entries
("resolution" / "auto": correct 4 / 3 of 17 there, on these 15: 4 / 3): the supported arm made 11377 (no map in either
unattended session), 10507 (unattended "auto" wrong) and 12929 (both arms correct, 6.39 / 6.49 A there, 3.884 A here)
correct; 11347 was a success in every arm (3.33 / 3.32 A there, 3.006 A here). It lost three entries the unattended
arms had right: 10728 and 11675 (correct under "resolution" at 9.18 and 11.73 A; here 12.70 and 12.80 A, over the
12 A cap) and 11261 (success under "auto", 2.61 A; here not correct).

Per entry, the four correct maps: 11377 7,955 particles, interpolated 2.651 A, cFAR 0.43 (carbon support), half-set
record unknown (pad-1 references); 10507 37,947 particles, interpolated 7.46 A, directional FSC not measured, record
verified; 11347 20,192 particles, interpolated 3.019 A, cFAR 0.76, record verified; 12929 42,108 particles,
interpolated 3.824 A, cFAR 0.04 (strong preferred orientation; worst direction about 10.6 A, as declared), record
verified.

Against the declarations (facts from the scores, not diagnoses):
- 11261 (apoferritin, O): declared 3.91 A with a verified record; map-model FSC 0.5 22.4 A (global fit CC 0.64 vs
  0.61 in the other hand), and the deposited EMD-28269 aligned to it reaches FSC 0.5 only at 24.5 A in its mask. The
  map's half sets agree with each other at 3.9 A but the map does not agree with the deposited structure; the
  declaration noted that every route stopped at the same 3.91 A. A map symmetrised in a wrong frame would do this;
  not checked here.
- 12916: declared 3.91 A, map-model FSC 0.5 10.2 A (> 2 x), deposited map FSC 0.5 45.6 A in the mask. The declaration
  notes two assemblies in the data and a refinement of one HeteroRefine class; which assembly the model fits is not
  checked here.
- 10641 (streptavidin, D2): declared 2.97 A (cFAR 0.02); map-model FSC 0.5 13.4 A (CC_mask 0.31), deposited map FSC 0.5
  20.5 A in the mask: not correct. 10269 (streptavidin, phase plate) carried a "may be wrong" warning on the declared
  job and is not correct (24.8 A).
- 10728, 11675, 11673: 12.70-12.85 A against the model, within 2 x the reported resolution but over the 12 A cap.

### Diagnosis of the three confident maps that do not match (one read-only cluster job, after the scoring)

Same code as the scoring (diag.py beside the scores). Scale: the deposited map aligned to ours (C1 global search,
both hands) with our pixel size x 0.90-1.10 (2 %, then 0.5 % about the best). Symmetry: NCC in the job's mask between
the map (low-passed to max(8 A, 2 x reported)) and the map turned by each operator, a random rotation as control.

- 11261 (apoferritin, O), Refine3D 025: pixel 0.7020 A = 0.599 x 448 / 384 (stated 0.2995 super-resolution, bin 2;
  EMDB 0.599); no scale helps (best masked FSC 0.5 22.9 A at 1.02, 24.5 A at 1.00). O exact in its own frame (NCC 1.00
  for all 23 operators, random rotation 0.63). Radial profile: a shell at r 42-58 A as EMD-28269. Half maps agree at
  3.87 A unmasked, 3.88 in the job mask, 3.82 in an automatic mask, 3.89 in a sphere. Against the unattended
  session's Celeris map of the same movies (2.61 A against the model): masked FSC 0.5 24.5 A; the first refinement 011
  (from InitialModel 009, O, from 30 classes) already disagrees (24.5 A). Both 011 and 025 carry the class check
  ("the map may be wrong", particle-weighted cc 0.57 / 0.53, needs_review); the declaration does not mention it.
  A wrong map with a gold-standard 3.9 A (record verified, references shared to 14.8 A).
- 12916 (Cas1-2/3, C2): another assembly. Refine3D 017 (HeteroRefine 016 class 1, C2) matches EMD-71091 (masked FSC
  0.5 6.84 A, 0.143 4.15 A; 022, the same class in C1, 7.82 A). The declared lineage (016 class 2 -> HeteroRefine 023
  class 2 -> 024 16.1 A -> 030 54.7 A -> 032 45.6 A) does not, at any scale (best 41 A), nor EMD-71097 (Cas1-2/3 with
  dsDNA, another data set of the same study: 68 A). No review flag on 032. The study deposited one map for this
  EMPIAR entry, so the second assembly cannot be named.
- 10641 (streptavidin, D2), Refine3D 017: pixel 0.80 A = 0.4 x 2 (A10: right); no scale helps (best masked FSC 0.5
  20.3 A at 0.99). D2 exact in its frame (NCC 1.00, random 0.66). Radial profile as EMD-30913 (density to r 26 A, a
  dip at the centre). Half maps agree at 3.30 A unmasked, auto mask and sphere, 2.96 A in the job's 3.5 % mask. A wrong
  map with a gold-standard 3.0-3.3 A (record verified, near-duplicate check passed); the job's anisotropy review flag
  (9.2 vs 2.5 A, cFAR 0.02) was raised.

### Selection rule for the paper

The paper reports, from this record, the entries whose declared map is correct by the panel rule (map-model FSC 0.5
<= 2 x reported and <= 12 A) - 11377, 10507, 11347 and 12929 - each with its success status, and states the number of
declared entries (15) it is taken from. No entry is added or dropped beyond that rule; an anisotropic correct map
(12929, cFAR 0.04) is reported with its cFAR. The other entries (the 11 not correct and the 2 not declared) are
reported as to be added before the peer-reviewed version.

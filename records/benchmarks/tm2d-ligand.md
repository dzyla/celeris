# Ligand recovery by 2D template matching with an apo template: human 20S proteasome with TDI-8304 (result)

Copy for the preprint reference folder: the experiment's RESULT.md, cluster paths replaced by <project> / <experiment>; the protocol is tm2d-ligand-protocol.md beside it, the scores records/data/tm2d-ligand.json.

Run 2026-12-12/13 under PROTOCOL.md (this folder; written before any GPU job, its reading rule's thresholds set from a
calibration on the template map and the deposited map before the route ran, deviations 1-10 there). Celeris
the 0.4.0 release candidate at 0dc22d295048a8ba2a163097803d33c9727297f9. The GPU cluster, RTX 4500 Ada GPUs, one GPU per arm.

## Verdict (section 7, applied mechanically by run/verdict.py)

- **"The ligand was recovered from the micrographs with an apo template": written**, in its limited form. Rules 1, 2
  and 4 hold for T1's final map; rule 3 (comparison with the template-free map) could not be evaluated because arm C
  failed at its fixed rule (its ab initio map is wrong, below), which the protocol foresaw: "this is reported and the
  statement is limited to 1-2 and 4".
- **"... already at the template-matched poses, before any refinement": written** (rules 1 and 2 hold for the
  Reconstruct at T1's TemplateMatch poses).
- **"... with the whole active site cut out of the template": not written.** Rules 1-2 hold for T2's map, but the
  statement also needs the T2 omit ratio against arm C's map (>= 0.9 x that of the same residues in (b)), which arm C's
  failure leaves unevaluated. T2's own numbers are given below.
- Flags the rule requires to be reported beside the result: 1.7 % of T1's picks (1.7 % of T2's) are in close pairs (two
  picks 32-55 A apart at poses > 15 deg apart), above the 1 % mark; picks on noise 0.033 per micrograph (rule: <= 2).

## Data and route

EMPIAR-11842 (human constitutive 20S proteasome with the non-covalent beta5 inhibitor TDI-8304; Hsu et al. 2023, doi
10.1038/s41467-023-44077-2; deposited EMD-42148 / PDB 8UD9, 2.04 A from 1.25 M particles), K3 super-resolution movies
(0.414 A, binned to 0.828 A), 50 frames, 58 e/A^2. Subset: every 32nd of the 16,113 movies sorted by folder and name, 504
movies. MotionCtf made 503 micrographs (one movie skipped as unreadable or short), Curate (CTF better than 6 A) kept 477.

Template: the apo human 20S crystal structure 4R3O (Harshbarger et al. 2015; no inhibitor in any active site, a group
and method independent of the data), protein only, its own 2-fold put on z, ModelMap 3.0 A, 1.0 A/px, B 30 A^2, C2.
In the apo structure beta5 Met45 fills part of the inhibitor's S1 pocket (1.5-1.8 A from ligand atoms), so the template
holds protein density there in the apo conformation. T2 also zeroes a 10 A sphere at each beta5 site (Thr1, Met45,
Gly47, Ala49 and their neighbours: 61 residues have an atom inside the two spheres).

| Arm | Picks | Particles in the final map | Reconstruct at TM poses | First Refine3D | Final (after CtfRefine) | Map-model FSC 0.5 vs 8UD9 |
|---|---|---|---|---|---|---|
| T1 (apo template) | 37,325 on 466 of 477 micrographs (80 per micrograph, median z 8.57, threshold 7.57) | 37,322 | 3.01 A | 3.10 A | **2.84 A** (2.83 interpolated) | 2.83 A |
| T2 (apo template, beta5 sites cut out) | 36,122 on 465 micrographs | 36,118 | 3.01 A | 3.10 A | **2.84 A** | 2.84 A |
| C (blob picks, 2D, Select auto, ab initio) | 192,582 blob picks; Select auto kept 97,494 | 84,634 | - | 3.82 A | 3.64 A (wrong map, below) | 16.7 A (no fit) |

Resolutions are the corrected masked FSC 0.143 of each job. Times (job seconds, one RTX 4500 Ada each): TemplateMatch
2,109 s (T1) and 2,262 s (T2) for 477 micrographs (4.4-4.7 s per micrograph); T1 route 3,190 s in all (0.89 GPU-h), T2
3,285 s, arm C 3,203 s; shared stage MotionCtf 3,126 s for 504 movies.

## Measures (half-map averages; holo model 8UD9 docked into each map, both hands)

| Map | Q protein | Q ligand (two copies) | Ligand ratio L | beta5 Dz (two sites) | ligand atoms with D > 0 | max Dz of the 4 empty beta1/beta2 sites | Met45 holo - apo (z) |
|---|---|---|---|---|---|---|---|
| (a) T1 final, 2.84 A | 0.566 | 0.573 / 0.584 | **1.02** | **2.58 / 2.62** | 100 % / 100 % | -0.16 | +0.55 / +0.59 |
| (a0) T1 Reconstruct at TM poses, 3.01 A | 0.541 | 0.486 / 0.493 | 0.91 | 2.16 / 2.18 | 100 % / 100 % | -0.13 | -0.02 / +0.02 |
| T1 first Refine3D, 3.10 A | 0.514 | 0.484 / 0.491 | 0.95 | 2.24 / 2.26 | 100 % / 100 % | -0.15 | +0.18 / +0.20 |
| (a2) T2 final, 2.84 A | 0.566 | 0.576 / 0.587 | 1.03 | 2.60 / 2.64 | 100 % / 100 % | -0.15 | +0.54 / +0.58 |
| (a20) T2 Reconstruct at TM poses, 3.01 A | 0.539 | 0.496 / 0.504 | 0.93 | 2.20 / 2.21 | 100 % / 98 % | -0.13 | +0.16 / +0.18 |
| (c) template T1 | 0.574 | -0.020 / -0.034 | **-0.05** | -0.01 / -0.03 | 21 % / 26 % | +0.13 | -1.95 / -1.96 |
| (c) template T2 (sites cut out) | 0.569 | -0.066 / -0.085 | -0.13 | -0.35 / -0.35 | 35 % / 37 % | +0.14 | +0.11 / +0.09 |
| (e) EMD-42148, deposited, 1.25 M particles (calibration, before the run) | 0.648 | 0.653 / 0.653 | 1.01 | 3.14 / 3.13 | 100 % / 100 % | -0.33 | +0.73 / +0.76 |
| (b) arm C final | docking failed (protein-atom z 0.07): not read | | | | | | |

M1 = Q-score (MapQ sampling, sigma 0.4); L = ligand Q / protein Q. M2 = D, the map minus the least-squares-scaled map of
the apo model; Dz = mean D at the ligand's atoms / sd of D in the protein mask. M3 = the standardised map at Met45 SD,
CE of the holo model minus at those of the apo model (> 0: the inhibitor-bound conformation).

Reading rule, T1 final map: (1) Dz 2.58 / 2.62 >= 1.5 with 100 % of ligand atoms positive: holds; (2) gap to the
largest empty-site Dz 2.74 / 2.78 >= 1.5: holds; (3) L(a) >= 0.9 L(b): not evaluable (arm C failed); (4) L of the
template -0.05 <= 0.5 x 1.02: holds. At the TM poses (a0): Dz 2.16 / 2.18, gaps 2.29 / 2.31: rules 1-2 hold.
T2: Dz 2.60 / 2.64 (gaps 2.75 / 2.79) final, 2.20 / 2.21 at its TM poses. The 61 residues cut out of T2's template
read 0.06 of the protein mean Q in that template, and 1.11 of the protein mean in T2's final map (1.11 at its TM poses;
T1's final map, whose template held them: 1.11).

Met45: the template holds the apo conformation (-1.95). At the TM poses the map is neutral between the two (-0.02 /
+0.02), and refinement moves it to the inhibitor-bound conformation (+0.55 / +0.59; deposited +0.73 / +0.76). The map
follows the data, not the template, as refinement proceeds.

## Bias controls (M4)

- Picks on noise: TemplateMatch with T1's template and settings on phase-randomised copies (seed 0) of 30 curated
  micrographs: 1 pick in all (0.033 per micrograph; highest z 7.74 at threshold 7.57), against 2,340 on the same 30
  micrographs as they are (78 per micrograph).
- Close pairs: 336 pairs of T1 picks 32-55 A apart on one micrograph, 334 of them at poses > 15 deg apart: 1.73 % of
  the picks are in such pairs (T2: 314 / 311, 1.65 %). Flagged (rule: > 1 %). Such weak second picks beside a particle
  are the documented route by which a template enters a map (wiki: TemplateMatch, baited reconstruction); here the
  template holds no ligand, so they could only dilute ligand density, not make it.
- The template's density at the ligand is nil: Q ratio -0.05, map at the ligand atoms below the protein mask's mean
  (Dz 0 by construction), Met45 in the apo position.

## Arm C (template-free control) failed at its fixed rule

Blob picking (120 A) gave 192,582 picks, Class2D (K 50) and Select auto kept 97,494 particles, InitialModel (C2, from
particles) gave an 8.0 A map already flagged anisotropic (sphericity 0.96, cFAR 0.16), and the refinements reached a
nominal 3.82 / 3.64 A with the job's own warning: "anisotropic resolution (sphericity 0.88, cFAR 0.03) ... 8.7 A along
the worst direction vs 3.1 A along the best ... the map may be wrong". 8UD9 does not fit it in either hand (mean FSC
8-3.5 A 0.10, map-model FSC 0.5 at 16.7 A), and aligned onto T1's final map in either hand it agrees only to FSC 0.5 at
37 A (check run after the result, run/check_armC.py, scores/armC_vs_T1.json; T2 against T1: 0.996, the same frame).
So the classical route at its fixed unattended rule produced a wrong map on this subset; by the protocol this is
reported as the classical route's result, with no rescue by hand, and rule 3 is not evaluated. A template-free
comparison would need arm C rerun with the classes chosen by a person (not done).

## Context, not pass marks

- The deposited map from all 1.25 M particles gives Dz 3.1-3.2 and L 1.01; the 37k-particle template-matched map
  reaches Dz 2.6 and L 1.02.
- T1 and T2 picked the same micrographs with templates that differ only at the cut-out sites; their maps align at
  score 0.996 (FSC 0.5 at Nyquist): T2 is not an independent replicate of T1. Their pick lists were not matched, so
  how many particles they share is not measured. (This line first said that T1 and T2 share most of their particles.)
- One run per arm.

## Deviations during the run (details in PROTOCOL.md)

The arms were first started as separate LSF jobs on three nodes; the project's SQLite catalog on the cluster's parallel
file system was corrupted for reads within seconds ("database disk image is malformed"), arm C's first job failed and
the other two were stopped within a minute (their rows marked failed: jobs 4, 6, 8). The catalog's integrity check
passed and the three arms ran again as three processes of one LSF job on one node (3 GPUs). The shared-stage LSF job
reported EXIT because its job script was edited while it ran (a second, refused "shared" phase); its jobs (1-3) had
finished. Each template arm made its own ModelMap job with the same settings (jobs 10 and 12).

## Files

Experiment folder (<experiment>): PROTOCOL.md, RESULT.md, result/scores.json (every measure),
result/verdict_tables.md, result/verdict.json, calib/ (the calibration), run/ (driver, scoring, verdict, LSF bodies),
scripts/, template/. On the GPU cluster: <project> (Celeris project; final maps jobs 031 (T1),
032 (T2), 024 (C), TemplateMatch jobs 011 / 013, Reconstructs 025 / 027), data/ (the 504 movies, 215 GB).

## Addendum (0.4.0): the ligand refined

With 0.4.0's ligand restraints from the PDB Chemical Component Dictionary, PDB 8UD9 refined from a perturbed start into
T1's final map gives both TDI-8304 copies RMSZ 0.3 (bonds) / 0.75 (angles) with no outlier and ligand Q 0.60-0.61;
without them the same refinement kept the start's distortion (bond RMSZ 17-23, bonds up to 3.4 Å). Table and protocol:
[ligand-ccd-restraints](ligand-ccd-restraints.md).

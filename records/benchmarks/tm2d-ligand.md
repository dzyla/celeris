# Ligand recovery by 2D template matching with an apo template: human 20S proteasome with TDI-8304 (result)

Copy for the preprint reference folder: the experiment's RESULT.md, cluster paths replaced by <project> / <experiment>; the protocol is tm2d-ligand-protocol.md beside it, the scores records/data/tm2d-ligand.json.

Run 2026-12-12/13 under PROTOCOL.md (this folder; written before any GPU job, its reading rule's thresholds set from a
calibration on the template map and the deposited map before the route ran, deviations 1-10 there). Celeris
commit 0dc22d295048a8ba2a163097803d33c9727297f9. The GPU cluster, RTX 4500 Ada GPUs, one GPU per arm.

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

## Addendum: the ligand refined

With the ligand restraints (of the code named above) from the PDB Chemical Component Dictionary, PDB 8UD9 refined from a perturbed start into
T1's final map gives both TDI-8304 copies RMSZ 0.3 (bonds) / 0.75 (angles) with no outlier and ligand Q 0.60-0.61;
without them the same refinement kept the start's distortion (bond RMSZ 17-23, bonds up to 3.4 Å). Table and protocol:
[ligand-ccd-restraints](ligand-ccd-restraints.md).

## Repeat at 1cfcef747 (superseded by the repeat at b3a7e33d5 below; its data file was replaced)

The protocol above, unchanged, at 1cfcef747 (0.4.4) in one new project on the same 504 movies, on the GPU cluster:
cluster job 96751 ran the shared steps, arm T1, the noise control, T1's scores and the ligand refinement on one RTX 4500
Ada; cluster job 96944 ran arms T2 and C, the scores of every map and the verdict on one RTX A5000 (bundle
LIG; scoring and verdict scripts in its run/ folder). The calibration on the
deposited map (EMD-42148) was not repeated; the data file carries it from the first run. The route is that of
section "Data and route": arm T1 used the apo template, and arm T2 used the same template with a 10 A sphere set to zero at each beta5 site.

| Statement | Value |
|---|---|
| Shared steps | MotionCtf 503 micrographs of 504 movies (one unreadable) in 2,582 s; Curate (CTF better than 6 Å) kept 477 |
| T1 picks | 36,545 on 465 of 477 micrographs (threshold z 7.57, median z 8.51); TemplateMatch 12,735 s (26.7 s per micrograph), route 13,505 s (3.75 GPU-h) |
| T1 maps | Reconstruct at the TM poses 3.07 Å (map-model FSC 0.5 3.03 Å); first Refine3D 3.10 Å; final Refine3D 2.84 Å from 36,541 particles (map-model 2.82 Å) |
| T1 final, rules 1, 2, 4 | Dz 2.61 / 2.65, D > 0 at every ligand atom, empty sites at most -0.19 (gaps 2.80 / 2.84); L 1.00, template -0.05 |
| T1 at the TM poses, rules 1, 2 | Dz 2.22 / 2.22, empty sites at most -0.13 (gaps 2.35 / 2.35); L 0.97 |
| Rule 3 | evaluated: L(T1) 1.00 >= 0.9 x L(C) 0.50 (arm C's map is poor, below) |
| Statements | "recovered with an apo template": written in full (rules 1-4); "already at the template-matched poses": written; "with the whole active site cut out": not written - T2's cut-out residues at 1.12 of the protein's mean Q-score against 1.41 in arm C's map (rule: >= 0.9 x) |
| T2 | 35,342 picks on 465 micrographs; TemplateMatch 15,933 s (33.4 s per micrograph), route 16,767 s (4.65 GPU-h); Reconstruct 3.07 Å, first Refine3D 3.14 Å, final 2.81 Å from 35,337 particles (map-model 2.83 Å); Dz 2.63 / 2.67 final, 2.16 / 2.19 at the TM poses; L 1.02 / 0.94 |
| Arm C | 188,504 blob picks, Select auto kept all; InitialModel 8.01 Å (79,832 particles, 71,848 used; C2 frame check below the required score); 71,767 re-extracted; Refine3D 3.77 Å, final 3.59 Å from 71,369 particles with the warnings: anisotropic (sphericity 0.83, cFAR 0.01; 14.3 Å worst against 3.0 Å best direction) and 13 % of the particles in classes that no projection matches; 8UD9 docks in the mirrored hand, map-model FSC 0.5 7.8 Å, protein Q 0.21 (T1 final 0.57); L 0.50, Dz 0.02 / 0.06; route 3,067 s (0.85 GPU-h) |
| Met45 (holo minus apo) | template -1.95 / -1.96; T1 TM poses +0.31 / +0.33, first Refine3D +0.23 / +0.25, final +0.66 / +0.68; T2 final +0.63 / +0.66 |
| Cut-out residues (61) | 0.06 of the protein's mean Q in T2's template; 1.12 in T2's final map, 1.12 at its TM poses, 1.11 in T1's final map |
| Noise control | 30 phase-randomised micrographs: 1 pick (0.033 per micrograph; z max 7.70, threshold 7.57) against 2,161 on the same micrographs; 806 s |
| Close pairs | 2.0 % of T1's picks (392 pairs at 32-55 Å, 388 at poses > 15 deg apart) and 2.0 % of T2's (376 / 370): above the 1 % mark, reported |
| Ligand refined (refine_eval) | RefineModel of 8UD9 from a perturbed start into T1's final map: the two TDI-8304 copies bond RMSZ 0.33 / 0.32 and angle RMSZ 0.78 / 0.70, no outlier, ligand Q 0.60 / 0.61; model CC_mask 0.906, clashscore 1.51 |

Against the first run: TemplateMatch took about six times longer per micrograph (26.7 and 33.4 s against 4.4 - 4.7 s);
the two runs used other nodes of the shared cluster, and the cause was not measured. Arm C's map now admits 8UD9 (in
the mirrored hand) where the first run's did not, so rule 3 was evaluated; its map remains anisotropic and its jobs flag
it, so the rule compares with a poor map. The T1 - T2 map agreement (FSC 0.5 at Nyquist in the first run) was not
measured again.

## Repeat at b3a7e33d5: the values the manuscript cites (records/data/tm2d-ligand-044.json)

The template arms again at b3a7e33d5 (0.4.4 release head; TemplateMatch defaults near_misses off, expect share 0.75),
because the 1cfcef747 TemplateMatch jobs ran the near-miss step on 161 and 145 of the 477 micrographs. One GPU job on the
cluster (cluster job 97336, one RTX 4500 Ada for both arms), bundle LIG through bundle TM58 (lig58.sh): a copy of the
1cfcef747 project keeps its shared steps (Import, MotionCtf, Curate) and arm C (no TemplateMatch job); arm T1, the noise
control, arm T2, every score, the verdict and the ligand refinement were made again with the bundle's own scripts. The
refinement was given the new T1 final map's resolution (2.87 Å; the harness default 2.84 Å was the earlier map's).
Neither TemplateMatch job ran the near-miss step (no 'near' stage on any micrograph).

| Statement | Value |
|---|---|
| Shared steps (reused) | MotionCtf 503 micrographs of 504 movies in 2,582 s; Curate kept 477 |
| T1 picks | 34,090 on 465 of 477 micrographs (threshold z 7.57, median z 8.52); TemplateMatch 2,076 s (4.35 s per micrograph), route 2,808 s (0.78 GPU-h) |
| T1 maps | Reconstruct at the TM poses 3.01 Å (map-model FSC 0.5 3.01 Å); first Refine3D 3.14 Å; final Refine3D 2.87 Å from 34,087 particles (map-model 2.84 Å) |
| T1 final, rules 1, 2, 4 | Dz 2.60 / 2.64, D > 0 at every ligand atom, empty sites at most -0.16 (gaps 2.76 / 2.80); L 1.01, template -0.05 |
| T1 at the TM poses, rules 1, 2 | Dz 2.15 / 2.15, empty sites at most -0.12 (gaps 2.27 / 2.28); L 0.94 |
| Rule 3 | evaluated: L(T1) 1.01 >= 0.9 x L(C) 0.50 |
| Statements | "recovered with an apo template": written in full (rules 1-4); "already at the template-matched poses": written; "with the whole active site cut out": not written - T2's cut-out residues at 1.12 of the protein's mean Q-score against 1.41 in arm C's map (rule: >= 0.9 x) |
| T2 | 33,031 picks on 465 micrographs (median z 8.51); TemplateMatch 1,805 s (3.78 s per micrograph), route 2,538 s (0.70 GPU-h); Reconstruct 3.04 Å, first Refine3D 3.14 Å, final 2.84 Å from 33,028 particles (map-model 2.84 Å); Dz 2.62 / 2.65 final (empty at most -0.16), 2.12 / 2.12 at the TM poses (empty at most -0.08); L 1.02 / 0.91 |
| Arm C (reused, rescored) | final 3.59 Å from 71,369 particles, the same warnings; 8UD9 in the mirrored hand, map-model FSC 0.5 7.8 Å, protein Q 0.21 (T1 final 0.57); L 0.50, Dz 0.02 / 0.06 |
| Met45 (holo minus apo) | template -1.95 / -1.96; T1 TM poses -0.01 / +0.04, first Refine3D +0.19 / +0.22, final +0.60 / +0.63; T2 TM poses +0.10 / +0.12, final +0.59 / +0.63 |
| Cut-out residues (61) | 0.06 of the protein's mean Q in T2's template; 1.12 in T2's final map, 1.12 at its TM poses, 1.11 in T1's final map |
| Noise control | 30 phase-randomised micrographs: 1 pick (0.033 per micrograph; z max 7.70, threshold 7.57) against 2,085 on the same micrographs; 247 s |
| Close pairs | 1.6 % of T1's picks (283 pairs at 32-55 Å, 281 at poses > 15 deg apart) and 1.5 % of T2's (262 / 261): above the 1 % mark, reported |
| Ligand refined (refine_eval) | RefineModel of 8UD9 from a perturbed start into T1's final map: the two TDI-8304 copies bond RMSZ 0.33 / 0.33 and angle RMSZ 0.78 / 0.69, no outlier, ligand Q 0.60 / 0.61; model CC_mask 0.906, clashscore 1.61 |

Against the 1cfcef747 run: TemplateMatch 6.1 and 8.8 times faster (2,076 / 1,805 s against 12,735 / 15,933 s; arm T2 then
on an RTX A5000) and 2,455 / 2,311 fewer picks (34,090 / 33,031 against 36,545 / 35,342); final maps 2.87 / 2.84 Å against
2.84 / 2.81 Å (map-model 2.84 / 2.84 against 2.82 / 2.83 Å); every rule and statement reads the same. At the TemplateMatch
poses Met45 is now neutral (-0.01 / +0.04 in T1, +0.10 / +0.12 in T2, against +0.31 / +0.33 and +0.38 / +0.40); after
refinement it is on the inhibitor-bound side as before (+0.60 / +0.63). Fig. 5a's renders and contour levels are of the
1cfcef747 maps.

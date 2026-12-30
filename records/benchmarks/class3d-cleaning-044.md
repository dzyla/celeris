# 3D classification for cleaning on INX-6 at 0.4.4 (campaign row 94)

Question: does removing the classes that Class3D finds worse than the best class, by a rule fixed before the runs,
give a better map than all particles and than a random subset of the same size?

Data: INX-6 (EMPIAR-10291), the 100,631 CTF-refined particles of the consensus refinement (C8). Model for scoring:
PDB 6KFH. Code: ecf3711c9 (gate50; the row runs neither RefineModel nor Class2D, so its code is that of 0.4.4 by the
campaign's rule); campaign bundle TBC-tomo3d/het (row94.sh, inx6_clean.py). cluster job 96607, one RTX 4500 Ada of a cluster
node, one run; 9,307 s for the row. Data file: records/data/class3d-cleaning-044.json (Class3D tables with the
half-set check, every refinement's and density modification's scores, job times).

## Protocol (fixed before the first seed's result; seeds 1 and 2 and density modification added after it)

1. Consensus refinement R0 from the earlier poses and half maps (Refine3D, C8): 3.48 Å, map-model FSC 0.5 3.602 Å.
2. Class3D at R0's poses, K 4, E-step 6 Å, C8, defaults otherwise; seeds 0, 1, 2.
3. Rule: keep every class whose resolution in the class table is within 0.10 Å of the best class's.
4. For each seed: the kept particles, a random subset of the same size and all particles, each refined from R0's poses
   and half maps, CTF-refined, refined again, then DensityModify.
5. Scores: map-model FSC against 6KFH in the model mask: FSC 0.5 and mean FSC over 4.5-3.5 and 4.0-3.3 Å.

## Results

| Seed | Kept classes (particles, share) | Refined: kept / all / random (FSC 0.5 Å; 4.5-3.5; 4.0-3.3) | Density-modified: kept / all / random |
|---|---|---|---|
| 0 | class 2 (62,814; 62.4 %) | 3.596 / 3.595 / 3.633; 0.657 / 0.645 / 0.626; 0.491 / 0.493 / 0.465 | 3.465 / 3.493 / 3.574; 0.689 / 0.671 / 0.647; 0.577 / 0.561 / 0.521 |
| 1 | class 3 (73,951; 73.5 %) | 3.582 / 3.594 / 3.613; 0.666 / 0.645 / 0.633; 0.507 / 0.493 / 0.474 | 3.457 / 3.492 / 3.531; 0.693 / 0.670 / 0.662; 0.581 / 0.561 / 0.549 |
| 2 | classes 1, 3 (86,937; 86.4 %) | 3.588 / 3.594 / 3.605; 0.656 / 0.645 / 0.637; 0.497 / 0.494 / 0.480 | 3.467 / 3.492 / 3.513; 0.684 / 0.671 / 0.665; 0.572 / 0.561 / 0.550 |

- After density modification the kept particles scored above all particles in every run and score: FSC 0.5 3.46-3.47
  against 3.49 Å, mean FSC higher by 0.011 to 0.023 (4.5-3.5: +0.0187 / +0.0225 / +0.0136; 4.0-3.3: +0.0166 /
  +0.0200 / +0.0107; scores to four digits).
- Before it, only the mean over 4.5-3.5 Å was higher in every run (+0.0124 / +0.0210 / +0.0108); in seed 0 the FSC 0.5
  (3.596 against 3.595 Å) and the mean over 4.0-3.3 Å (0.491 against 0.493) were not.
- The kept particles scored above the random subset of the same size in every run and score, before and after density
  modification (density-modified random subsets 3.51-3.57 Å).
- The run that kept the most (seed 2, 86 %) gave the smallest gain after density modification (FSC 0.5 by 0.025 Å, mean
  FSCs by 0.014 / 0.011).
- Class3D's half-set check reproduced 4 / 3 / 2 class differences (r 0.67-0.84). Each Class3D run took 605-613 s.

Earlier runs (campaign notes): at bd66951354 the rule kept 87 / 74 / 70 %, and before density modification the kept
particles were above all particles in every score (FSC 0.5 3.591-3.596 against 3.603-3.604 Å); 0.4.1 kept 63-92 %. The
particles kept depend on the seed; the class tables at 6 Å differ between these runs.

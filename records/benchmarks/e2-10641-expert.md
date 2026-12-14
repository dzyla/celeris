# EMPIAR-10641 (streptavidin, 52 kDa): processed by hand in Celeris from the panel's 300 movies

Question: do the panel's 300 movies of EMPIAR-10641, on which the unattended Live sessions and the supported route
reported confident maps that were not streptavidin, give a correct map when processed by hand in Celeris?

Processing: by us, in Celeris, continuing the supported route's project of this entry (same movies,
motion correction and CTF fit). 2D classes selected by hand (19 of 50 classes, 78,022 particles); the 3D refinements
started from the deposited streptavidin map EMD-0690 (about 3 A resolution); D2; then CtfRefine, Refine3D, Polish
(75,219 particles), Refine3D, CtfRefine, Refine3D and DensityModify.

Scoring: the unattended panel's scorer (deposited model PDB 7DY0 docked into the average of the job's half maps, both
hands, global fit below 10 A; map-model FSC 0.5 in the model's mask), as for the panel's maps.

| Job | Reported resolution (corrected masked FSC 0.143) | Map-model FSC 0.5 vs 7DY0 | CC_mask | Hand |
|---|---|---|---|---|
| Refine3D after Polish | 2.60 A | 2.87 A | 0.734 | as the model |
| Refine3D after the second CtfRefine | 2.56 A | 2.83 A | 0.737 | as the model |
| DensityModify of it | 2.52 A | 2.74 A | 0.739 | as the model |

Structor (no sequence) built 469 residues in 9 chains (78 % of the sequence) into the density-modified map, CC_mask
0.78. The deposited map EMD-30913, from the complete data set, is at 1.93 A. Celeris version: the 0.4.0 release
candidate's code line (the project's job records name the version of each job).

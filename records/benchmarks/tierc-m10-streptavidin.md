# Streptavidin (EMPIAR-10641) processed by hand, replayed at the release commit

What: the Discussion's example of a data set processed job by job (record e2-10641-expert: 300 movies, Refine3D
2.56 Å, map-model FSC 0.5 2.83 Å against PDB 7DY0) measured again with the release code. The earlier run had no
rerunnable record of its downstream jobs; this one does.

Code: 44a067e5b (release). Scripts: `<development scripts>/tierc/m10.sh` (driver), `slim_project.py` (a copy
of the project that links the original's files and adds new jobs only), `scripts/helical_rerun_chain.py` (each old job
made again with its stored settings and its inputs remapped to the new jobs), `score_panel.py` (`e2e_bench.score`).
One RTX A5000 of a cluster node. Data file: `records/data/tierc-m10-streptavidin.json`.

## What is replayed and what is new

The class choice is the user's and is replayed, not chosen again: the chain starts from the stored Select job
(classes 4, 5, 7, 9, 10, 12, 14, 15, 20, 24, 26, 27, 31, 34, 35, 37, 38, 42 and 49 of a 50-class Class2D, 78,022
particles) and the start map (EMD-0690 imported). These upstream jobs (Extract 192 -> 128 px at 1.2 Å/px, Class2D,
Select) were made by commits 04868e86a and db41099a4, both ancestors of the release commit. Every job after them was
made again at 44a067e5b with the old job's stored settings, in the old order:

Refine3D (D2, from EMD-0690, start 6 Å, 15 iterations) -> CtfRefine -> Refine3D -> CtfRefine -> Refine3D (tightened
mask edges, noise groups per micrograph) -> MaskCreate (the old custom threshold) -> Refine3D in that mask -> Polish ->
Refine3D -> CtfRefine -> Refine3D -> DensityModify.

## Results

Scoring: PDB 7DY0 docked into each map (both hands; none mirrored), map-model FSC 0.5 and CC in the model mask; the
deposited map EMD-30913 aligned onto each map, FSC 0.5 in our mask. Resolution = corrected masked FSC 0.143 (RELION's
shell rule; interpolated in brackets).

| Job (new) | particles | resolution (Å) | map-model FSC 0.5 (Å) | CC_mask | FSC 0.5 vs EMD-30913 (Å) |
| :-- | --: | :-- | --: | --: | --: |
| Refine3D (083) | 78,022 | 2.90 (2.876) | 3.245 | 0.716 | 3.13 |
| Refine3D after CtfRefine (085) | 75,566 | 2.90 (2.851) | 3.182 | 0.714 | 3.07 |
| Refine3D after CtfRefine 2 (087) | 75,319 | 2.79 (2.748) | 3.127 | 0.730 | 2.95 |
| Refine3D in the custom mask (089) | 75,219 | 2.79 (2.772) | 3.140 | 0.727 | 2.95 |
| Refine3D after Polish (091) | 75,155 | 2.56 (2.553) | 2.871 | 0.733 | 2.79 |
| Refine3D after CtfRefine 3 (093), final | 74,957 | 2.56 (2.528) | 2.849 | 0.735 | 2.74 |
| DensityModify of 093 (094) | - | 2.48 | 2.756 | 0.738 | 2.65 |

Against the quoted values of the earlier run: final Refine3D 2.56 -> 2.56 Å; map-model FSC 0.5 2.83 -> 2.85 Å; CC_mask
0.737 -> 0.735; after DensityModify 2.52 -> 2.48 Å, map-model 2.74 -> 2.76 Å; Refine3D after Polish 2.60 -> 2.56 Å,
map-model 2.87 -> 2.87 Å. Particles refined after Polish: 75,155 (the earlier record quoted 75,219 for its Polish; in this
run 75,219 entered Polish). The counts after each CtfRefine / Polish step are the new jobs' own.

Times are not reported (a shared cluster node).

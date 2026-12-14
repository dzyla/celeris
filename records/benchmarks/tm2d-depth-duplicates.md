# TemplateMatch picks at other depths: the picker's 3D rule and the downstream duplicate rule

Measured for the depth-aware duplicate removal. Case tmdup-01: five in-situ lamella images of a public data
set (ribosomes), searched with a 60S template at the TemplateMatch defaults of settings version 5 (diameter 341.7 Å,
min_dist_frac 0.4 = 136.7 Å, depth_sep_frac 0.6 = 205.0 Å, defocus planes 200 Å apart, fast mode), particles
extracted at box 384 (1.4133 Å/px), Reconstruct at the TemplateMatch poses with its defaults (duplicate distance =
half the spacing, 68.3 Å), and VolumeTools align of an independent deposited 80S map onto each reconstruction (FSC of
the aligned maps). All jobs on one RTX PRO 6000 Blackwell; old = main at f63683c, new = this branch.

## Two defects

1. **Picker.** `tm2d_search.final_picks` applied its 3D rule (two picks both stay only when their centres, image
   position plus depth, are more than `depth_sep_frac` x diameter apart) only to pairs closer than min_dist / 2 in
   the image. Pairs between min_dist / 2 and min_dist with orientations more than 15° apart were kept whatever their
   depths. The 48 kept pairs that break the 3D rule (2,462 picks) lie 68.7-135.3 Å apart in the image, 0-183 Å apart
   in depth (72-204 Å in 3D), with poses 71-180° apart; none is closer than min_dist / 2 (68.35 Å). The depths
   compared are the refined ones (parabolic fit through the planes), so the coarse 200 Å planes are not the cause. On one image (249 picks)
   9 such pairs, 3 of them closer than 80 Å in the image (69.3 / 79.2 / 68.7 Å, 147 / 135 / 182 Å in depth).
   Change: the 3D rule reaches min_dist.
2. **Downstream.** `jobs.remove_duplicates` (every 3D job, Class2D, ParticleSets) judged TemplateMatch particles by
   their image positions: it removed 234 of 2,462 particles (9.5 %), every one of them a particle stacked over
   another (253 pairs closer than 68.3 Å in the image; depth difference 199-1341 Å, median 534 Å; poses 22-180° apart,
   median 132°). Change: for particles whose picks job is a TemplateMatch, a pair closer than the duplicate distance
   in the image is two particles only when their centres with their depths (`jobs.pick_depths`: the kept picks'
   defocus offsets) are at least `depth_sep_frac` x diameter (205 Å) apart in 3D - the picker's own criterion - in
   `remove_duplicates`, in the half-set record's cross-half check (`near_duplicates`), in the ParticleSets join
   warning and in a re-centring Extract. One rule (`unique_points`, a `depth` argument); particles of other pickers
   and rows without a depth are judged in the image as before.

The downstream rule never keeps a pair the image rule drops unless the picker's rule would keep it too, whichever
version of TemplateMatch made the picks: a pair from an older job 72 Å apart in the image and 150 Å in depth (161 Å
in 3D) that alignment brings to 60 Å apart is dropped, as by the image rule. Older TemplateMatch jobs keep their
pairs between half and the whole minimum distance (48 here) until TemplateMatch is rerun; the downstream rule does
not reach them (its distance is half the minimum distance).

## Picks and duplicates per image

Pairs breaking the picker's rule: closer than min_dist in the image and closer than 205 Å in 3D. 2D / 3D removed:
what the duplicate rule at 68.3 Å takes out in the image (old) and in 3D (new).

| Image | 006 picks | pairs breaking the rule | 2D removed | 3D removed | fresh old run picks / pairs | fresh new run picks / pairs | 3D removed (new run) |
|---|---|---|---|---|---|---|---|
| 1 | 198 | 6 | 7 | 0 | 198 / 6 | 192 / 0 | 0 |
| 2 | 585 | 16 | 58 | 0 | 585 / 16 | 569 / 0 | 0 |
| 3 | 249 | 9 | 18 | 0 | 249 / 9 | 240 / 0 | 0 |
| 4 | 728 | 7 | 75 | 0 | 727 / 7 | 722 / 0 | 0 |
| 5 | 702 | 10 | 76 | 0 | 701 / 10 | 692 / 0 | 0 |
| all | 2,462 | 48 | 234 | 0 | 2,460 / 48 | 2,415 / 0 | 0 |

"006" is the project's existing TemplateMatch job (old code); "fresh" runs repeat that search on the same images (the
cascade is not exactly repeatable: 2,460 vs 2,462 picks with the old code). The new picker removes 45 picks (1.8 %),
the weaker of each pair that broke the rule.

## Reconstructions

| Picks | Code | Particles | Duplicates removed | Resolution (Å, FSC 0.143) | Unmasked (Å) | vs 80S map: FSC 0.5 / 0.143 (Å) | Correlation |
|---|---|---|---|---|---|---|---|
| 006 | old | 2,228 | 234 | 5.43 (FSC rises after the crossing) | 11.55 | 11.08 / 4.45 | 0.572 |
| 006 | new | 2,462 | 0 | 4.98 | 11.08 | 10.85 / 4.38 | 0.587 |
| fresh run | old | 2,227 | 233 | 5.03 | 11.31 | 11.08 / 4.49 | 0.572 |
| fresh run | new | 2,415 | 0 | 4.98 | 11.08 | 10.85 / 4.41 | 0.585 |

All reconstructions are at the template's poses: the half maps share the template's bias inside the 3.5 Å search band,
so the half-map FSC crossings are no measure of the particles (Reconstruct's template-bias note); the comparison with
the independent 80S map is the one to read. It does not get worse with either change: FSC 0.5 11.08 -> 10.85 Å and
correlation 0.572 -> 0.585-0.587 with both sets of picks. The half-set record finds no near duplicate across the half
sets in the new runs (the cross-half check uses the same rule, so the stacked particles kept are not counted).

## Corrections (second commit)

The second commit corrects:

- Depths came from the first input's picker for every particle of a ParticleSets join, and from every candidate of
  that picker's picks table, rejected ones included (a second picker's kept pick at the position of the first
  picker's rejected candidate took that candidate's depth). Now the depths come from the kept picks only, looked up
  by uid in every TemplateMatch in the particles' history; a uid that two TemplateMatch jobs hold with different
  depths, or that none holds, is judged in the image.
- The downstream criterion was 3D distance below the image distance (68.3 Å). It is now the picker's criterion: two
  particles when they are at least `depth_sep_frac` x diameter apart in 3D. On the three TemplateMatch jobs above
  (006, fresh old, fresh new) every kept pair closer than 68.3 Å in the image is at least 206.7 Å apart in 3D (the
  closest 206.7 / 208.2 / 208.2 Å), so the rule removes 0 particles, as in the tables, and the reconstructions are
  unchanged (the TemplateMatch poses carry no shifts: aligned and picked centres are the same).
- The cutoff is inclusive with and without depths (a pair exactly at the distance with equal depths was kept as two,
  with a NaN depth called one).
- A re-centring Extract read both TemplateMatch tables for every micrograph. The depths are now read once per job and
  kept while the job's tables are unchanged, with no catalog look on the per-micrograph path.
- The posed-particles path of the 3D jobs assigned filament half sets before removing duplicates; a duplicate
  trace touching two filaments joined them into one half-set group. Duplicates now go first.

Open: the half-set record's near-duplicate check compares box centres only; with `keep_duplicates` on, a cross-half
pair that alignment brings closer than the distance is counted by the duplicate rule's log but not by the record.
This predates the depth change; the record holds no aligned centres to check.

## Tests

tests/test_tm2d.py `test_final_picks_depth_rule_reaches_the_minimum_distance`; tests/test_duplicates.py
`test_template_matching_depths_measure_in_3d`, `test_record_says_the_check_was_in_3d`,
`test_pick_depths_from_a_template_match`, `test_depth_rule_never_keeps_what_the_image_rule_and_the_picker_drop`;
tests/test_validation.py `test_filament_halves_after_the_duplicates` (synthetic picks with depths, imported filament
segments; CPU).

## Picker change withdrawn (recall of the deposited peaks)

The picker change (defect 1: the 3D rule reaching min_dist) was measured afterwards against the deposited peaks, on
the 30 lamella images of the TemplateMatch record (EMPIAR-11544, cisTEM MIP peaks, idle RTX 5090, release code at
defaults): recall 0.898 (27 images not used for tuning: 0.896) against 0.923 / 0.921 before, picks 10,447 against
10,751. The same code with the picker's earlier rule (min_dist / 2) gave 10,752 picks, the earlier result to the pick:
the change alone moved recall. The deposited peaks are maxima in squares of 137 A and hold pairs 69-137 A apart in the
image; the refined depths do not separate them reliably enough to drop one. The picker's 3D rule is back within
min_dist / 2. False picks on 30 phase-randomised images varied between null seeds (0.77 and 0.23 per image against
0.33 recorded) with and without the change: realisation variance, not the change. Defect 2 (the downstream duplicate
rule in 3D) stays: it removes no pick and keeps particles stacked at other depths.


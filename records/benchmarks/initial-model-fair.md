# A fair initial-model comparison: cryoSPARC's and Celeris's initial models through the same refinement (E3, 2026-11)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Question: we compare the two programs' initial models by refining both with the SAME downstream refinement on the
same particles, and report which start leads to the right structure (map-model FSC, hand), the final quality, and whether
each initial model is usable on its own. Celeris at the frozen tag `bench-2026-11-27` (348ada74). Driver:
scripts/im_fair.py (Celeris side), cryoSPARC side by cryosparc-tools (recorded in the results). Results:
records/data/initial-model-fair.json.

## Protocol (written before the runs of this study)

Sets: every set where both programs' initial models exist in our records.
- csbench (docs/benchmark-vs-cryosparc.md; program-compare.md): β-gal EMPIAR-10204 4,452 (D2, model 6CVM),
  T20S EMPIAR-10025 10,113 (D7, 3J9I), HCN1 EMPIAR-10081 39,352 (C4, 5U6O). Particles: the sets' .star imports
  (Celeris Extract of the imported particles, the same images cryoSPARC imported).
- panel (panel-rerun.md, the 2026-11-27 rerun projects): EMPIAR-10025, 10028, 10097, 10216, 10345, 10444, 10671,
  the deposited models of the panel (panel.json scoring_model). Particles: the Celeris default arm's selection (the
  Select job its InitialModel and Refine3D read).

Starts:
- cryoSPARC: csbench - the window-1 ab initio runs of program-compare.md (AB-1..3, the published symmetry,
  random_seed 1-3); panel - the panel cryoSPARC arm's ab initio map (1 class, from cryoSPARC's own picks and
  selection of the same 100 movies; one run per entry, the maps of 2026-11-14).
- Celeris: InitialModel at the tag with the source project's InitialModel settings and inputs (csbench: from its
  Class2D; panel: from the Select), seeds 0, 1, 2.

Downstream refinements (identical for every start of a set):
- Celeris Refine3D at the tag, defaults with the set's symmetry, particles as above, reference = the start (each
  program's map as it is; Refine3D low-passes a start without poses by its own rule).
- cryoSPARC homogeneous refinement (v5.0.6, defaults with the symmetry) of the same particles (the Celeris particle
  set exported once to a .star with its stacks) from each start (Import Volume). Run on the workstation's GPU 3 by
  day (15:00-19:30 on 2026-11-28; later days if needed), one job at a time.

Scores (scripts/e2e_bench.score, the panel's scorer): the deposited model docked into each map, both hands (global
search where docking fails); map-model FSC 0.5 in the model mask, mean map-model FSC over 12-8, 8-5, 5-4, 4-3.5 A;
CC_mask; which hand fits. Applied to every initial map on its own (usability) and to every refined map.
"Right" (panel rule, abinitio_panel.RIGHT_A): refined map-model FSC 0.5 finer than 12 A and within 2 x the refined
map's reported resolution; an initial map is "usable" when its refinement by BOTH downstream programs is right.
Reading: per set, the fraction of starts that end right under each refinement, the refined map-model FSC 0.5 / band
means (median over seeds where there are seeds), and the initial maps' own map-model FSC 0.5. No set or start is
dropped after a result is seen. Times are not reported as evidence (not idle-protocol).

Deviations (recorded as they happened):
1. csbench: the source projects' Class2D particle tables are purged (index only), so the source InitialModel's input
   cannot be read. Celeris's route there = a new Class2D at the tag with the source Class2D's settings, then
   InitialModel (the source's settings, seeds 0-2) from it.
2. The first submission of every case asked for "GPU 0" where the cluster gives the job another index; those jobs
   failed at once (no result) and were run again with the GPU the cluster gave.
3. The panel's cryoSPARC ab initio maps were made in C1 (cryoSPARC's default; the symmetry went into its NU
   refinement). The first Celeris arm imported them declaring the set's symmetry (a frame the maps are not in) - an
   error of this study, kept in the results as invalid (`ref_cs_panel`); the arm counted is `ref_cs_c1`: the map
   imported as C1, which Refine3D puts into the symmetry frame (symalign.sym_frame) as for any C1 start.

4. (2026-11-28) The Celeris InitialModel of the protocol ("the source project's InitialModel settings") carries,
   for the csbench sets, the settings stored in their source projects' older InitialModel jobs: start = classes,
   sgd_rounds = 40, sgd_starts = 1 (the tag's defaults: start auto, 80 rounds, 3 starts). The panel cases' source
   settings equal the defaults. The pre-registered arm stays, labelled "non-default (40 rounds, 1 start, from
   classes)" for bgal / t20s / hcn1; a defaults arm is added for those three sets (InitialModel at the tag with only
   the symmetry, the input and the seed set; seeds 0-2; refined by both downstream programs like every start).
   This arm was added after the pre-registered arm had failed on t20s (its three seeds wrong); it is not
   pre-registered, and the pre-registered arm is the primary result.
5. (2026-11-30, at scoring) The "right" rule compares the refined map-model FSC 0.5 with "the refined map's reported
   resolution". The two downstream programs report resolution by different masks and rules, so the rule was applied
   with one half-map resolution for every refined map (Celeris Sharpen's automatic mask of the half maps, corrected
   masked FSC 0.143; scripts/im_fair_table.py). A change to the protocol's rule, made with the maps in hand; the
   calls under the programs' own reported resolutions were not computed.
6. The protocol ran cryoSPARC "on the workstation's GPU 3 by day, one job at a time". The 55 refinements ran on all
   four workstation cards (three RTX PRO 4000 Blackwell: 18 / 16 / 14 jobs; one RTX PRO 6000 Blackwell Max-Q: 7
   jobs), up to three at a time, at any hour (the time windows were dropped). Times are not reported
   as evidence (protocol), so the cards change no reported number.

## Results

Scored 2026-11-30 (scripts/im_fair.py score per case, then scripts/im_fair_table.py; data:
records/data/initial-model-fair.json). All 55 cryoSPARC homogeneous refinements and all Celeris Refine3D runs
of the protocol finished; nothing was dropped. Half-map resolution in the tables is one rule for both programs' maps
(Celeris Sharpen's automatic mask of the half maps, corrected masked FSC 0.143), so the "right" rule reads both alike.
"(mirror)" = the deposited model fits the other hand (initial-model hand is arbitrary in both programs).

Primary result (the pre-registered arms): usable starts, i.e. refined right under BOTH downstream refinements -
Celeris InitialModel 18 / 30, cryoSPARC ab initio 10 / 15 (+ 10216 listed apart: right under cryoSPARC
homogeneous, not refinable by Celeris Refine3D from a C1 map in O). The Celeris defaults arm (added after the
pre-registered arm failed on t20s, deviation 4) gives 21 / 30.

Usable starts per arm:

| Set | cryoSPARC ab initio | Celeris InitialModel, pre-registered arm | Celeris InitialModel, defaults |
|---|---|---|---|
| bgal (10204, D2) | 3 / 3 | 3 / 3 (non-default settings) | 3 / 3 |
| t20s (10025, D7) | 1 / 3 | 0 / 3 (non-default settings) | 3 / 3 |
| hcn1 (10081, C4) | 3 / 3 | 3 / 3 (non-default settings) | 3 / 3 |
| 10025 T20S (D7) | 1 / 1 | 3 / 3 (= defaults) | (same arm) |
| 10028 80S ribosome (C1) | 1 / 1 | 3 / 3 | (same arm) |
| 10097 HA trimer, tilted (C3) | 1 / 1 | 3 / 3 | (same arm) |
| 10216 apoferritin (O) | listed apart: right in cryoSPARC homogeneous (2.17 A); Celeris Refine3D cannot frame O from a C1 map (not counted) | 3 / 3 | (same arm) |
| 10345 integrin + 2 Fabs (C1) | 0 / 1 | 0 / 3 | (same arm) |
| 10444 CALHM1 (C8) | 0 / 1 | 0 / 3 | (same arm) |
| 10671 CGRP receptor (C1) | 0 / 1 | 0 / 3 | (same arm) |
| total | 10 / 15 (+ 10216 apart) | 18 / 30 | 21 / 30 (not pre-registered) |

Reading:
- Right structure (pre-registered arms). Where any start refines right (7 of 10 sets), the pre-registered Celeris
  starts are right in 18 of 21 (t20s: all three wrong; the csbench sets' stored settings of 40 SGD rounds and 1 start
  from the classes, deviation 4); cryoSPARC's ab initio starts in 10 of 12 (t20s AB-1 ends at map-model FSC 0.5 7.1 A
  in both refinements, t20s AB-3 is wrong in both; 10216 apart). With the tag's default InitialModel settings
  (defaults arm, not pre-registered) every Celeris start on those sets is right (21 of 21). 10345, 10444, 10671: no start from either program is
  right under either refinement; these sets are open for both programs; the deposited maps themselves read
  map-model FSC 0.5 77.5 A (10345), 39.8 A (10444) and 17.6 A (10671) against the scoring models (panel-rerun.md),
  so the scoring models are a weak test there.
- Hand: both programs' initial maps come in either hand (mirror in 10 of 16 cryoSPARC and 23 of 39 Celeris initial
  maps, by the scorer's two-hand docking); every right refined map keeps its start's hand. Neither program
  decides the hand; it is not counted against either.
- Initial maps on their own: Celeris InitialModel maps read map-model FSC 0.5 5.7-6.0 A on the right sets (7.4-7.6 A on
  10097); cryoSPARC's ab initio maps 10.4-12.9 A where they refine right
  (22.6 A on 10216; t20s AB-3 115.9 A). The programs stop their initial models at
  different resolutions by their defaults, so this column describes the starts and is not a quality ranking.
- Final quality depends on the start in two cases. bgal: cryoSPARC AB-2 / AB-3 refine to 3.73-3.97 A (band 12-8 A
  0.63-0.64) under both refinements, against 3.02 A (0.90) from AB-1 and from every Celeris start. 10097 under
  cryoSPARC homogeneous: the cryoSPARC start 3.71 A, the Celeris starts 5.79-7.01 A (right by the rule, at its
  limit for seed 0: 7.01 A against 2 x 3.57 A); under Celeris Refine3D the cryoSPARC start 3.42 A, the Celeris starts
  3.53-3.70 A. Elsewhere the final map-model FSC 0.5 is the same within 0.03 A for every right start of a set within
  each downstream refinement.
- Downstream refinement (same start, same particles): Celeris Refine3D gives the lower map-model FSC 0.5 on hcn1
  (3.64-3.67 A against 3.96-3.99 A), 10028 (4.43-4.44 against 4.62-4.63), 10097 (above) and is level on bgal,
  t20s, 10025 (within 0.02 A) and 10216 (2.15-2.16 against 2.17). Band 12-8 A means are equal within 0.01 on these
  sets except 10097 (0.78-0.81 against 0.70-0.78).
- 10444: no map meets the rule, but the scores disagree: Celeris starts refined by Celeris Refine3D have band 12-8 A
  0.55-0.69 with half-map 3.4-3.5 A and map-model FSC 0.5 at 7.8, 7.8 and 81.8 A (the last crosses 0.5 at low
  resolution while its 12-8 A band reads 0.69); the cryoSPARC start refines to 12.2 A (Celeris) / 20.3 A (cryoSPARC homogeneous). Recorded as not
  right under the frozen rule.

Full table (map-model FSC 0.5 in A / mean map-model FSC 12-8 A; half-map resolution by the one rule; the rule's call):

### bgal (csbench, EMPIAR-10204, D2)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_ab1 | 10.38 / 0.40 (mirror) | 3.02 / 0.90; half-map 3.15 A; right (mirror) | 3.02 / 0.90; half-map 3.06 A; right (mirror) |
| cs_ab2 | 11.61 / 0.14 (mirror) | 3.75 / 0.64; half-map 3.32 A; right (mirror) | 3.95 / 0.63; half-map 3.32 A; right (mirror) |
| cs_ab3 | 11.59 / 0.14 | 3.73 / 0.64; half-map 3.32 A; right | 3.97 / 0.63; half-map 3.35 A; right |
| im_s0 | 5.69 / 0.89 (mirror) | 3.02 / 0.90; half-map 3.09 A; right (mirror) | 3.02 / 0.90; half-map 3.03 A; right (mirror) |
| im_s1 | 5.69 / 0.89 (mirror) | 3.02 / 0.90; half-map 3.12 A; right (mirror) | 3.02 / 0.90; half-map 3.03 A; right (mirror) |
| im_s2 | 5.69 / 0.89 (mirror) | 3.02 / 0.90; half-map 3.06 A; right (mirror) | 3.02 / 0.90; half-map 3.06 A; right (mirror) |
| imd_s0 | 5.69 / 0.89 | 3.02 / 0.90; half-map 3.15 A; right | 3.03 / 0.90; half-map 3.03 A; right |
| imd_s1 | 5.69 / 0.89 (mirror) | 3.02 / 0.90; half-map 3.15 A; right (mirror) | 3.02 / 0.90; half-map 3.12 A; right (mirror) |
| imd_s2 | 5.69 / 0.89 (mirror) | 3.02 / 0.90; half-map 3.15 A; right (mirror) | 3.02 / 0.90; half-map 3.03 A; right (mirror) |

### t20s (csbench, EMPIAR-10025, D7)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_ab1 | 12.52 / 0.15 (mirror) | 7.13 / 0.60; half-map 3.44 A; not right (mirror) | 7.09 / 0.60; half-map 3.51 A; not right (mirror) |
| cs_ab2 | 11.52 / 0.27 (mirror) | 3.35 / 0.85; half-map 3.13 A; right (mirror) | 3.35 / 0.86; half-map 3.18 A; right (mirror) |
| cs_ab3 | 115.85 / -0.00 (mirror) | 126.97 / 0.02; half-map 7.15 A; not right (mirror) | 126.76 / 0.10; half-map 6.64 A; not right (mirror) |
| im_s0 | 51.40 / 0.04 | 45.25 / 0.03; half-map 6.64 A; not right | 96.15 / 0.02; half-map 7.15 A; not right |
| im_s1 | 96.08 / 0.03 | 44.54 / 0.09; half-map 4.35 A; not right | 51.43 / 0.04; half-map 21.04 A; not right (mirror) |
| im_s2 | 97.69 / 0.05 (mirror) | 112.31 / 0.04; half-map 7.15 A; not right (mirror) | 106.06 / 0.02; half-map 7.01 A; not right (mirror) |
| imd_s0 | 5.98 / 0.80 (mirror) | 3.37 / 0.85; half-map 3.13 A; right (mirror) | 3.35 / 0.86; half-map 3.18 A; right (mirror) |
| imd_s1 | 5.98 / 0.80 | 3.35 / 0.85; half-map 3.13 A; right | 3.35 / 0.86; half-map 3.18 A; right |
| imd_s2 | 5.98 / 0.80 (mirror) | 3.35 / 0.85; half-map 3.13 A; right (mirror) | 3.35 / 0.86; half-map 3.18 A; right (mirror) |

### hcn1 (csbench, EMPIAR-10081, C4)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_ab1 | 11.28 / 0.25 (mirror) | 3.65 / 0.88; half-map 3.78 A; right (mirror) | 3.98 / 0.88; half-map 4.27 A; right (mirror) |
| cs_ab2 | 10.98 / 0.26 (mirror) | 3.64 / 0.88; half-map 3.70 A; right (mirror) | 3.96 / 0.88; half-map 4.27 A; right (mirror) |
| cs_ab3 | 11.00 / 0.28 | 3.65 / 0.88; half-map 3.78 A; right | 3.99 / 0.88; half-map 4.32 A; right |
| im_s0 | 5.92 / 0.86 | 3.65 / 0.88; half-map 3.83 A; right | 3.98 / 0.88; half-map 4.32 A; right |
| im_s1 | 5.92 / 0.86 | 3.67 / 0.88; half-map 3.78 A; right | 3.96 / 0.88; half-map 4.27 A; right |
| im_s2 | 5.96 / 0.86 | 3.67 / 0.88; half-map 3.78 A; right | 3.99 / 0.87; half-map 4.32 A; right |
| imd_s0 | 5.94 / 0.86 | 3.64 / 0.88; half-map 3.74 A; right | 3.97 / 0.88; half-map 4.21 A; right |
| imd_s1 | 5.99 / 0.86 (mirror) | 3.66 / 0.88; half-map 3.78 A; right (mirror) | 3.98 / 0.88; half-map 4.32 A; right (mirror) |
| imd_s2 | 6.01 / 0.86 | 3.67 / 0.88; half-map 3.74 A; right | 3.98 / 0.88; half-map 4.32 A; right |

### EMPIAR-10025 (panel, T20S, D7)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 12.88 / 0.10 (mirror) | 2.80 / 0.89; half-map 2.69 A; right (mirror) | 2.82 / 0.89; half-map 2.76 A; right (mirror) |
| cs_panel (invalid: imported in the wrong frame) | 12.88 / 0.10 (mirror) | 2.81 / 0.89; half-map 2.69 A; right (mirror) | - |
| im_s0 | 5.74 / 0.86 (mirror) | 2.79 / 0.89; half-map 2.69 A; right (mirror) | 2.81 / 0.89; half-map 2.69 A; right (mirror) |
| im_s1 | 5.74 / 0.86 (mirror) | 2.79 / 0.89; half-map 2.69 A; right (mirror) | 2.81 / 0.89; half-map 2.71 A; right (mirror) |
| im_s2 | 5.74 / 0.85 (mirror) | 2.81 / 0.89; half-map 2.69 A; right (mirror) | 2.82 / 0.89; half-map 2.76 A; right (mirror) |

### EMPIAR-10028 (panel, 80S ribosome, C1)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 12.23 / 0.13 (mirror) | 4.44 / 0.83; half-map 4.28 A; right (mirror) | 4.62 / 0.83; half-map 4.43 A; right (mirror) |
| cs_panel (invalid: imported in the wrong frame) | 12.23 / 0.13 (mirror) | 4.44 / 0.83; half-map 4.28 A; right (mirror) | - |
| im_s0 | 5.96 / 0.82 (mirror) | 4.43 / 0.83; half-map 4.19 A; right (mirror) | 4.62 / 0.83; half-map 4.43 A; right (mirror) |
| im_s1 | 5.97 / 0.82 | 4.43 / 0.83; half-map 4.22 A; right | 4.63 / 0.83; half-map 4.43 A; right |
| im_s2 | 5.97 / 0.82 | 4.43 / 0.83; half-map 4.19 A; right | 4.63 / 0.83; half-map 4.43 A; right |

### EMPIAR-10097 (panel, HA trimer tilted, C3)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 11.08 / 0.15 | 3.42 / 0.81; half-map 3.29 A; right | 3.71 / 0.78; half-map 3.49 A; right |
| cs_panel (invalid: imported in the wrong frame) | 11.08 / 0.15 | 3.43 / 0.81; half-map 3.29 A; right | - |
| im_s0 | 7.55 / 0.63 | 3.70 / 0.78; half-map 3.42 A; right | 7.01 / 0.70; half-map 3.57 A; right |
| im_s1 | 7.42 / 0.63 (mirror) | 3.67 / 0.78; half-map 3.29 A; right (mirror) | 5.79 / 0.72; half-map 3.53 A; right (mirror) |
| im_s2 | 7.42 / 0.63 | 3.53 / 0.78; half-map 3.32 A; right | 5.83 / 0.72; half-map 3.53 A; right |

### EMPIAR-10216 (panel, apoferritin, O)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 22.58 / 0.14 | - | 2.17 / 0.82; half-map 2.22 A; right |
| cs_panel (invalid: imported in the wrong frame) | 22.58 / 0.14 | 25.77 / 0.09; half-map 12.26 A; not right | - |
| im_s0 | 5.73 / 0.81 (mirror) | 2.16 / 0.82; half-map 2.21 A; right (mirror) | 2.17 / 0.82; half-map 2.22 A; right (mirror) |
| im_s1 | 5.73 / 0.81 (mirror) | 2.15 / 0.82; half-map 2.22 A; right (mirror) | 2.17 / 0.82; half-map 2.22 A; right (mirror) |
| im_s2 | 5.71 / 0.81 (mirror) | 2.16 / 0.82; half-map 2.22 A; right (mirror) | 2.17 / 0.82; half-map 2.16 A; right (mirror) |

### EMPIAR-10345 (panel, integrin + 2 Fabs, C1)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 31.22 / 0.01 | 35.26 / 0.01; half-map 22.79 A; not right | 36.42 / 0.03; half-map 21.52 A; not right |
| cs_panel (invalid: imported in the wrong frame) | 31.22 / 0.01 | 35.24 / 0.01; half-map 22.79 A; not right | - |
| im_s0 | 19.96 / -0.03 (mirror) | 19.04 / -0.01; half-map 22.79 A; not right (mirror) | 20.05 / 0.02; half-map 16.14 A; not right (mirror) |
| im_s1 | 20.79 / -0.04 | 22.99 / 0.01; half-map 19.37 A; not right | 22.55 / 0.00; half-map 19.37 A; not right |
| im_s2 | 20.66 / 0.04 | 19.68 / 0.05; half-map 20.39 A; not right | 14.74 / 0.05; half-map 20.39 A; not right |

### EMPIAR-10444 (panel, CALHM1, C8)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 20.13 / 0.04 (mirror) | 12.17 / 0.35; half-map 19.92 A; not right (mirror) | 20.26 / 0.48; half-map 5.22 A; not right (mirror) |
| cs_panel (invalid: imported in the wrong frame) | 20.13 / 0.04 (mirror) | 41.68 / -0.05; half-map 9.96 A; not right | - |
| im_s0 | 81.73 / 0.60 (mirror) | 81.76 / 0.69; half-map 3.39 A; not right (mirror) | 81.98 / 0.54; half-map 3.89 A; not right (mirror) |
| im_s1 | 20.48 / 0.44 (mirror) | 7.85 / 0.55; half-map 3.50 A; not right (mirror) | 22.80 / 0.31; half-map 4.43 A; not right (mirror) |
| im_s2 | 12.09 / 0.42 (mirror) | 7.84 / 0.57; half-map 3.43 A; not right (mirror) | 20.37 / 0.38; half-map 4.14 A; not right (mirror) |

### EMPIAR-10671 (panel, CGRP receptor, C1)

| Start | Initial map: map-model FSC 0.5 (A) / 12-8 A mean | Celeris Refine3D | cryoSPARC homogeneous |
|---|---|---|---|
| cs_c1 | 18.50 / -0.07 | 23.32 / 0.12; half-map 6.36 A; not right (mirror) | 23.19 / 0.04; half-map 7.86 A; not right (mirror) |
| cs_panel (invalid: imported in the wrong frame) | 18.50 / -0.07 | 23.54 / 0.12; half-map 6.22 A; not right (mirror) | - |
| im_s0 | 24.22 / 0.00 (mirror) | 25.05 / 0.02; half-map 9.64 A; not right | 33.77 / 0.11; half-map 16.60 A; not right |
| im_s1 | 22.73 / 0.03 (mirror) | 18.15 / 0.25; half-map 11.95 A; not right | 34.22 / 0.05; half-map 9.64 A; not right (mirror) |
| im_s2 | 33.27 / 0.08 | 31.22 / 0.09; half-map 12.45 A; not right | 35.21 / 0.09; half-map 9.64 A; not right |


Found during the runs:
- Settings guidance: on T20S (csbench, 9,837 particles from a K50 Class2D at the tag, D7) InitialModel with 40 SGD
  rounds and 1 start from the classes (the non-default arm) gave a wrong map in all three seeds (map-model FSC 0.5
  51-98 A against 3J9I; Refine3D from them stayed wrong, 45-112 A), while the tag's defaults (80 rounds, 3 starts)
  give correct maps on the 2026-11-19 protocol in seeds 0-3 (an independent rerun at the tag) and in this study's
  defaults arm on the same Class2D: map-model FSC 0.5 5.98 A in all three seeds, refined to 3.35-3.37 A (band
  12-8 A 0.85). The shortened SGD is not a safe setting on this set.
- Limitation (Celeris): Refine3D does not start an O (likewise T / I) refinement from a C1 map; its automatic
  symmetry framing (symalign.sym_frame) handles Cn and Dn only ("symmetry frame: 'O' not found automatically").
  On 10216 (apoferritin, O) cryoSPARC's C1 ab initio map therefore cannot be refined by Celeris; that cell is
  reported as refused.

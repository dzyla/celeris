# RefineModel against Phenix on a random EMDB / PDB draw

## RefineModel at its defaults: the comparisons of the Celeris 0.4.4 manuscript

The comparisons of RefineModel ([refinemodel](wiki/refinemodel.md)) at its defaults with other programs are those of
the Celeris 0.4.4 manuscript (Supplementary Note 5; the model benchmark in Supplementary Note 20). Every model was
scored by the same external validators (Phenix 2.1-6048 and the Q-score of cctbx); the free FSC is the masked
model-map FSC against the half map not used in refinement, averaged from 1/(2d) to 1/d.

- **At both programs' defaults, 16 EMDB entries** (the 19 entries of the model benchmark,
  [model-benchmark](../records/benchmarks/model-benchmark.md), less two whose half maps have the other hand than the full
  map, excluded in advance, and one that Phenix did not run), refined against half map 1 and scored against half map 2:
  RefineModel's models had the higher free FSC on all 16 entries (median paired difference +0.066, 95 % bootstrap
  interval +0.049 to +0.114) against `phenix.real_space_refine` 2.1, at a median r.m.s. angle deviation of 0.78°
  against 0.83°, bonds of 0.0039 Å against 0.0037 Å and a clashscore of 1.9 against 9.9. The difference between the
  work and the free FSC was larger for RefineModel on all 16 entries (median paired difference +0.022, +0.015 to
  +0.042). With the geometry matched to Phenix's under a protocol committed before the runs, 15 of the 16 entries
  matched, and RefineModel's free FSC was higher on all 15 (median difference +0.052, +0.033 to +0.099; work minus free
  FSC again larger, +0.018, +0.011 to +0.039). One RefineModel run at its defaults took a median of 100 s on one RTX
  A5000 GPU with 4 CPU cores of an otherwise idle node, and one Phenix run 248 s with 8 CPU cores of a workstation
  shared with other jobs (different machines, not a controlled comparison). The protocol and the Phenix runs are in
  the [matched-geometry record](../records/benchmarks/e4-matched-geometry-2026-11.md).
- **Held-out test, 36 EMDB / PDB pairs** drawn by a rule fixed before any entry was refined
  ([model-refine-heldout](../records/benchmarks/model-refine-heldout.md); 35 entries with paired runs, 162 runs
  compared): from AlphaFold DB starts refined against half map 1, the free FSC was 0.587 for RefineModel and 0.491 for
  Phenix 2.1 (median paired difference +0.094, +0.057 to +0.126, 32 runs on 32 entries); on the 24 starts within 3 Å of
  the deposited model (a subset chosen after the results) the median difference was +0.059. RefineModel's bond and angle
  deviations were 1.0 - 1.2 and 1.0 - 1.1 times Phenix's, and its work minus free FSC was larger by 0.030 (0.015 to
  0.052), on 31 of 32 runs.
- **Servalcat 0.4.142 on the same 16 entries** (a comparison made after the protocol's results; the Servalcat runs as in
  [e4-servalcat-matched-geometry](../records/benchmarks/e4-servalcat-matched-geometry.md)): no difference in the free
  FSC was detected (median paired difference -0.0034, -0.0112 to +0.0073); the difference between work and free FSC was
  smaller for RefineModel (-0.0138, -0.0153 to -0.0090; larger on 1 of 16 entries), with a median Rama-Z of 0.31
  against -5.99.
- **Two sets of 40 EMDB entries drawn by hash** under protocols written before each draw
  ([first set](../records/benchmarks/blind-refinemodel-2026-12.md),
  [second set](../records/benchmarks/blind-refinemodel-2.md); the runs of Celeris were made after the
  registered scoring, so neither result is blind). From the perturbed, noisy and AlphaFold DB starts, the free FSC was
  higher than Phenix's by +0.071, +0.068 and +0.150 (higher on 35 of 35, 33 of 34 and 33 of 33 entries) on the first
  set and by +0.058, +0.047 and +0.073 on the second; against Servalcat the differences were -0.013 (-0.026 to -0.004),
  -0.024 (-0.040 to -0.015) and -0.003 (-0.008 to +0.016) on the first set and -0.010, -0.014 and +0.004 on the second.
- **Model benchmark, 19 EMDB entries** ([model-benchmark](../records/benchmarks/model-benchmark.md)): RefineModel met
  the pass rule fixed before the runs on 16 of 18 entries.

## A development study: 36 random pairs against phenix.real_space_refine 1.21.2

The rest of this page records a development study of RefineModel against `phenix.real_space_refine` 1.21.2 on 36
single-particle EMDB / PDB pairs at 1.8 - 4.5 Å, drawn at random by a rule that, like the list and the analysis, was
fixed before any of these entries was refined. It ran with the RefineModel settings of that study (among them geostd's
restraint targets and standard deviations and a weight-trial angle limit of 1.0°), not with the job's defaults, so its
numbers describe those settings and are not comparable with the values above. Its record is this page, the script
`scripts/modelrefine_benchmark.py` and the draw in `tests/data/modelrefine_benchmark.json`. RefineModel's settings were
frozen for the draw, so its first run (the **test run**) is a test. Four defaults of RefineModel jobs were set
afterwards, partly from what this set showed; the **rerun** with them on the same 36 pairs is a development result,
not a test.

### Summary of the development study

- **Test run, frozen settings.** RefineModel finished 100 of 100 runs and Phenix 84 of 100. On the 58 full-map runs
  both finished, RefineModel had the higher CC_mask (median 0.802 against 0.790; better in 34, worse in 22), a lower
  MolProbity score (1.29 against 2.02), clash score (3.8 against 9.0) and rotamer-outlier share (0.26 against 1.80 %),
  in a median 37 s on one GPU against 403 s on 8 CPU cores. Phenix had the higher Q-score in 43 of 58 runs (RefineModel
  98.2 % of it), stayed closer to the deposited Cα atoms (0.28 against 0.36 Å), had fewer Ramachandran outliers (0.00
  against 0.21 %) and tighter bonds and angles, and at 1.8 - 2.5 Å fitted the map better (CC_mask 0.874 against 0.848,
  Q 0.696 against 0.654). Against the half map neither program saw, RefineModel was higher in 20 of 26 runs (FSC 0.664
  against 0.644); all six exceptions are at 1.8 - 2.5 Å.
- **Rerun with the four later defaults (development result).** CC_mask 0.837 against Phenix's 0.790 (better in 46 of 58),
  Q 0.449 against 0.437, MolProbity score 1.42 against 2.02; at 1.8 - 2.5 Å CC_mask 99.5 % and Q 99.1 % of Phenix's.
  The geometry as MolProbity reads it is looser than Phenix's (bonds 0.0083 Å and angles 1.25° against 0.0040 Å and
  0.80°), and rotamer outliers rose to 1.29 % (Phenix 1.80 %).
- **What the four later defaults gain on unseen data is small.** Refined against one half map and scored against the other,
  the conformation-dependent library (CDL) raised the FSC to the unused half by 0.005 - 0.008; peptide flips, the B
  bound and the last-level blur each moved it by 0.001 or less. Part of the in-sample gain is fitted noise. With the
  weight held to Phenix's bond rmsd, RefineModel still reads a higher free FSC and CC_mask than Phenix and a far lower
  MolProbity score, while Phenix's Q is higher in most runs.
- **Where Phenix stays ahead.** Cα closer to the deposited models from deposited starts, fewer Ramachandran outliers,
  tighter bonds and angles, and restoring rotamers turned on purpose (about 30 % of them in RefineModel against 65 % in
  Phenix on low-passed maps).
- **The deposited models are not an independent truth**: many were refined with Phenix. Cα distances to them compare
  the programs, not accuracy.

## The draw and how it was run

### Selection rule

- RCSB Search API, queried once before the draw: `exptl.method` = ELECTRON MICROSCOPY, `em_experiment.reconstruction_method` = SINGLE PARTICLE, deposited atoms 2000 - 30000.
- Four bins of `resolution_combined` (lower bound included): 1.8-2.5, 2.5-3.2, 3.2-4.0, 4.0-4.5 Å (4.5 included). Pool sizes: 1.8-2.5: 1579, 2.5-3.2: 10074, 3.2-4.0: 10481, 4.0-4.5: 1911.
- Each bin's ids sorted, permuted by `numpy.random.default_rng(20261102 + bin index)`, then taken in that order until the bin has 9.
- An entry is passed over when it: was used before (tuning or held-out: 6CVM 6KFH 8S4U 5VY5 5U6O 3J5P 5K12 6VXX 7EZ0, or their maps); links other than exactly one EMDB map; has several models; has under 5 atoms per residue (traces); has a map box over 400 px.
- Half maps preferred: at most 2 of a bin's 9 may lack them (an entry without them is passed over once those places are taken).
- Everything the draw gave is kept: proteins, nucleic acids, glycans, ligands, homologues. 37 entries were passed over; the saved draw lists each with its reason.

### How it is run

- Starts: `<id>_dep` (the deposited model: first conformer, no hydrogens, every other atom kept) and `<id>_p1.0` (the same generator and seed as the earlier comparison, [model-refine-vs-phenix.md](model-refine-vs-phenix.md): about 1 Å smooth + 0.15 Å per atom). With half maps also `<id>_half1_dep`: the deposited start against half map 1, half map 2 not used.
- Celeris: `refine_model` defaults, one GPU per run (each result records its card). Phenix 1.21.2-5419 `phenix.real_space_refine` defaults, `nproc=8` on 8 CPU cores, no hand-made ligand restraints: a program that refuses an entry is a failure with its reason.
- Scored the same way for both: `phenix.molprobity`, `phenix.map_model_cc` (CC_mask), Celeris's Q-score, Cα (P) RMSD to deposited, FSC to each half.

### The list

| Bin (Å) | PDB | Map | Res (Å) | Atoms | Box | Half maps | Also | Title |
|---|---|---|---|---|---|---|---|---|
| 1.8-2.5 | 8A2Z | EMD-15109 | 2.15 | 15060 | 384x384x384 | yes | ligands | Cryo-EM structure of F-actin in the Ca2+-ADP nucleotide state. |
| 1.8-2.5 | 7UZE | EMD-26886 | 2.4 | 7577 | 238x238x238 | yes | ligands | Erythrocyte ankyrin-1 complex class 2 local refinement of AQP1 (C4 sym |
| 1.8-2.5 | 6WTI | EMD-21897 | 2.38 | 9980 | 97x85x106 | no | ligands | The Cryo-EM structure of the ubiquinol oxidase from Escherichia coli |
| 1.8-2.5 | 9CBW | EMD-42498 | 2.3 | 8446 | 256x256x256 | yes | nucleic acid, ligands | Tetrahymena ribozyme with consensus water and magnesium ions |
| 1.8-2.5 | 7OZK | EMD-13127 | 2.31 | 6652 | 320x320x320 | yes | ligands | CryoEM structure of human enterovirus 70 in complex with Pleconaril |
| 1.8-2.5 | 9EBT | EMD-47890 | 2.36 | 9542 | 320x320x320 | no | nucleic acid, ligands | CRISPR-associated deaminase Cad1 in cA4 bound form, symmetry expanded  |
| 1.8-2.5 | 9I92 | EMD-52749 | 2.41 | 5975 | 352x352x352 | yes | ligands | Cryo-EM structure of Shigella flexneri LptDE bound by a Bicyclic pepti |
| 1.8-2.5 | 26CW | EMD-66424 | 2.46 | 3548 | 256x256x256 | yes | - | Cryo-EM structure of streptavidin within graphene reservoir sandwich |
| 1.8-2.5 | 9FML | EMD-50562 | 2.2 | 23261 | 240x240x240 | yes | - | Aerolysin heptamer in membrane inserted form reconstituted in amphipol |
| 2.5-3.2 | 7TD0 | EMD-25819 | 2.83 | 6837 | 256x256x256 | no | ligands | Lysophosphatidic acid receptor 1-Gi complex bound to LPA |
| 2.5-3.2 | 7X22 | EMD-32955 | 3.0 | 10257 | 256x256x256 | yes | ligands | Cryo-EM structure of non gastric H,K-ATPase alpha2 K794S in (2K+)E2-Al |
| 2.5-3.2 | 9N1Q | EMD-48821 | 3.0 | 9339 | 288x288x288 | yes | - | cryo-EM structure of GCGR-Gs complex with SRB103H |
| 2.5-3.2 | 9W23 | EMD-65564 | 3.12 | 11118 | 400x400x400 | yes | glycans | DENV2 non-structural protein 1 (NS1) Stable Tetramer complexed with He |
| 2.5-3.2 | 8XVM | EMD-38690 | 2.77 | 13284 | 384x384x384 | yes | glycans, ligands | Structure of SARS-CoV-2 BA.2.86 spike glycoprotein in complex with ACE |
| 2.5-3.2 | 6NSK | EMD-499 | 2.7 | 9096 | 160x160x160 | yes | ligands | CryoEM structure of Helicobacter pylori urea channel in open state. |
| 2.5-3.2 | 9OGL | EMD-70469 | 3.1 | 27177 | 400x400x400 | yes | glycans, ligands | BG505 MD39.3 SOSIP.664 in complex with 3BC315, BG18 and VRC01 Fabs |
| 2.5-3.2 | 9NB5 | EMD-49213 | 3.0 | 19608 | 400x400x400 | no | ligands | Cryo-EM structure of the autoinhibitory CD163 trimer |
| 2.5-3.2 | 7XFI | EMD-33173 | 2.9 | 11524 | 200x200x200 | yes | nucleic acid | Structure of nucleosome-DI complex (-50I, Apo state) |
| 3.2-4.0 | 9MYS | EMD-48749 | 3.93 | 19120 | 256x256x256 | no | nucleic acid, ligands | The cryo-EM structure of the mutant MHKKKQ DNMT1-umNCP complex |
| 3.2-4.0 | 7O43 | EMD-12717 | 3.4 | 12095 | 163x90x134 | yes | - | TrwK/VirB4unbound dimer complex from R388 type IV secretion system det |
| 3.2-4.0 | 5LK7 | EMD-4063 | 3.42 | 5866 | 380x380x380 | no | - | Single particle reconstruction of slow bee paralysis virus virion at p |
| 3.2-4.0 | 9UUQ | EMD-64515 | 3.41 | 20529 | 256x256x256 | yes | ligands | Cryo-EM structure of thalidomide-organized CRL4-DDB1-CRBN-IKZF3(ZF2-ZF |
| 3.2-4.0 | 9RIR | EMD-54005 | 3.3 | 8204 | 400x400x400 | yes | ligands | EV-A71 (genotype C4) in complex with 16-3-10B Fab |
| 3.2-4.0 | 8TPQ | EMD-41481 | 3.35 | 9052 | 130x173x107 | yes | ligands | nhTMEM16 A444P mutant in lipid nanodiscs with MSP1E3 scaffold protein  |
| 3.2-4.0 | 6LPB | EMD-940 | 3.9 | 8817 | 192x192x192 | yes | - | Cryo-EM structure of the human PAC1 receptor coupled to an engineered  |
| 3.2-4.0 | 9N65 | EMD-49049 | 3.7 | 8776 | 400x400x400 | yes | ligands | Transporter associated with antigen processing (TAP) bound to ATP and  |
| 3.2-4.0 | 9OE8 | EMD-70390 | 3.7 | 9034 | 360x360x360 | yes | ligands | Zebrafish Abcb4 in IF-medium conformation in the presence of Vincristi |
| 4.0-4.5 | 7PF4 | EMD-13367 | 4.0 | 12935 | 300x300x300 | no | nucleic acid | Nucleosome 3 of the 4x187 nucleosome array containing H1 |
| 4.0-4.5 | 9BVO | EMD-44939 | 4.4 | 5469 | 320x320x320 | yes | glycans, ligands | Vitamin K-dependent gamma-carboxylase in apo state |
| 4.0-4.5 | 6NR4 | EMD-489 | 4.3 | 23264 | 256x256x256 | yes | - | Cryo-EM structure of the TRPM8 ion channel with low occupancy icilin,  |
| 4.0-4.5 | 7WVQ | EMD-32857 | 4.04 | 29527 | 360x360x360 | no | - | Cryo-EM structure of SARS-CoV-2 Omicron Spike protein with human ACE2  |
| 4.0-4.5 | 9GV5 | EMD-51624 | 4.0 | 2699 | 312x312x312 | yes | - | Human monocarboxylate transporter 8 D424N mutant |
| 4.0-4.5 | 6PW6 | EMD-20500 | 4.5 | 15942 | 280x280x280 | yes | glycans, ligands | The HIV-1 Envelope Glycoprotein Clone BG505 SOSIP.664 in Complex with  |
| 4.0-4.5 | 9BZM | EMD-45071 | 4.19 | 16038 | 256x256x256 | yes | ligands | Class 45 model for combined refinement of Bacillus subtilis ribonucleo |
| 4.0-4.5 | 8RD9 | EMD-19069 | 4.3 | 19952 | 200x200x200 | yes | ligands | human TRPM4 in SMA NBA |
| 4.0-4.5 | 8YBY | EMD-34563 | 4.4 | 28024 | 360x360x360 | yes | - | State - I: Spike 2-up RBD with THSC20.HVTR26 (Fab26) - single Fab mask |

## Results of the test run

Nothing was tuned on this set. RefineModel finished 100 of 100 runs and Phenix 84 of 100. On the 58 full-map runs both finished, Celeris has the higher CC_mask (0.802 vs 0.790, 34 better / 22 worse), a lower MolProbity score (1.29 vs 2.02, 57 / 1), clash score (3.8 vs 9.0, 57 / 1) and rotamer outliers (0.26 vs 1.80 %, 44 / 12), and is about 11 times faster on these machines. Phenix has the higher Q in 43 of 58 runs (Celeris 98.2 % of it), stays closer to the deposited Cα atoms (0.28 vs 0.36 Å, Celeris worse in 45), has fewer Ramachandran outliers (0.00 vs 0.21 %, Celeris worse in 43) and tighter bonds and angles (0.0040 Å / 0.80° vs 0.0066 Å / 1.12°). At 1.8-2.5 Å Phenix fits the map better (CC_mask 0.874 vs 0.848, Q 0.696 vs 0.654, 13 of 14 runs each). Against the half map neither program saw, Celeris is higher in 20 of 26 (FSC 0.664 vs 0.644); all six exceptions are in the 1.8-2.5 Å bin.

### Run notes

- **Run and scoring.** RefineModel at the frozen defaults on one GPU per run, Phenix 1.21.2-5419 `real_space_refine` with nproc 8, same scoring for both (`phenix.molprobity`, `map_model_cc`, Q).
- **Repeated runs.** 5 RefineModel runs and 6 of the scan's stopped because their GPU was held by another process; they were run again, unchanged. These are not program failures.
- **Map axis order.** Nine entries (6WTI, 7OZK, 7TD0, 9MYS, 7O43, 5LK7, 8TPQ, 8YBY, 7KQ5) have maps not stored in x, y, z order. RefineModel's map reader honours MAPC / MAPR / MAPS; a reader that ignores them reads Q ~ 0 on these entries.
- **Start file for 8XVM.** 8XVM has B factors over 999.99, which overflow the PDB columns of a start file, and Phenix refused such a file ("Unknown charge"). The three Phenix runs were repeated with B capped at 999.99; Celeris read the same coordinates.
- **Residues with 5-letter CCD ids** do not fit PDB columns and were left out for both programs (8RD9 100 atoms, 9I92 18 atoms).

### Per-case table

Each cell is Celeris / Phenix. Bold: Celeris worse at the printed precision.

| Case | Bin | Wall s Celeris / Phenix | CC_mask | Q | Cα (Å) | Rama fav | Rama out | Rot out | Clash | Bonds | Angles | MolProbity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8a2z_dep | 1.8-2.5 | 64.4 / 785.3 | **0.871 / 0.893** | **0.714 / 0.724** | **0.14 / 0.13** | 98.6 / 98.3 | **0.28 / 0.00** | 0.19 / 0.84 | 0.8 / 2.9 | 0.0057 / 0.0029 | 1.06 / 0.61 | 0.74 / 1.08 |
| 8a2z_p1.0 | 1.8-2.5 | 62.2 / 828.6 | **0.855 / 0.891** | **0.689 / 0.721** | **0.30 / 0.17** | 98.7 / 97.4 | **0.33 / 0.17** | 0.19 / 1.03 | 1.1 / 4.5 | 0.0044 / 0.0042 | 1.02 / 0.83 | 0.82 / 1.35 |
| 7uze_dep | 1.8-2.5 | 59.0 / 600.7 | **0.886 / 0.888** | **0.704 / 0.708** | **0.15 / 0.06** | **96.7 / 97.4** | **0.83 / 0.41** | 0.00 / 2.04 | 0.0 / 3.5 | 0.0070 / 0.0038 | 1.01 / 0.59 | 0.71 / 1.49 |
| 7uze_p1.0 | 1.8-2.5 | 59.6 / 601.0 | **0.875 / 0.887** | **0.685 / 0.706** | **0.32 / 0.16** | **96.6 / 97.1** | **0.52 / 0.41** | 0.00 / 1.90 | 3.9 / 5.6 | 0.0211 / 0.0042 | 1.46 / 0.79 | 1.40 / 1.67 |
| 6wti_dep | 1.8-2.5 | 32.6 / 17.2 | 0.724 / - | 0.578 / - | 0.18 / - | 98.1 / - | 0.00 / - | 0.20 / - | 1.8 / - | 0.0092 / - | 1.25 / - | 0.95 / - |
| 6wti_p1.0 | 1.8-2.5 | 33.6 / 17.2 | 0.705 / - | 0.547 / - | 0.48 / - | 98.4 / - | 0.00 / - | 0.00 / - | 15.9 / - | 0.0589 / - | 2.84 / - | 1.70 / - |
| 9cbw_dep | 1.8-2.5 | 16.0 / 292.4 | **0.775 / 0.811** | 0.560 / 0.559 | 0.28 / 0.46 | 0.0 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 | 1.3 / 9.9 | 0.0059 / 0.0054 | 1.24 / 0.68 | 2.00 / 2.67 |
| 9cbw_p1.0 | 1.8-2.5 | 14.3 / 483.2 | 0.768 / 0.681 | **0.529 / 0.550** | 0.76 / 0.78 | 0.0 / 0.0 | 0.00 / 0.00 | 0.00 / 0.00 | 1.7 / 10.8 | 0.0041 / 0.0057 | 1.08 / 0.94 | 2.07 / 2.70 |
| 7ozk_dep | 1.8-2.5 | 36.6 / 708.7 | **0.813 / 0.824** | **0.670 / 0.700** | 0.20 / 0.24 | 97.3 / 95.7 | **0.49 / 0.00** | 0.14 / 1.85 | 1.9 / 5.6 | 0.0055 / 0.0057 | 1.14 / 0.73 | 1.09 / 1.81 |
| 7ozk_p1.0 | 1.8-2.5 | 32.4 / 414.8 | **0.789 / 0.816** | **0.640 / 0.691** | **0.37 / 0.27** | 97.3 / 96.0 | **0.62 / 0.00** | 0.28 / 1.71 | 3.7 / 6.5 | 0.0114 / 0.0050 | 1.41 / 0.84 | 1.29 / 1.80 |
| 9ebt_dep | 1.8-2.5 | 34.2 / 21.5 | 0.857 / - | 0.670 / - | 0.16 / - | 98.4 / - | 0.17 / - | 0.00 / - | 1.9 / - | 0.0079 / - | 1.16 / - | 0.96 / - |
| 9ebt_p1.0 | 1.8-2.5 | 36.9 / 19.3 | 0.850 / - | 0.654 / - | 0.31 / - | 98.1 / - | 0.25 / - | 0.00 / - | 2.8 / - | 0.0061 / - | 1.10 / - | 1.07 / - |
| 9i92_dep | 1.8-2.5 | 30.4 / 363.9 | **0.888 / 0.899** | **0.627 / 0.640** | **0.20 / 0.10** | **96.9 / 98.0** | 0.00 / 0.00 | 0.16 / 1.75 | 1.6 / 2.8 | 0.0068 / 0.0040 | 1.04 / 0.57 | 1.09 / 1.26 |
| 9i92_p1.0 | 1.8-2.5 | 34.8 / 373.7 | **0.873 / 0.890** | **0.607 / 0.633** | **0.36 / 0.19** | **97.3 / 97.5** | **0.14 / 0.00** | 0.16 / 1.75 | 2.0 / 4.0 | 0.0048 / 0.0038 | 0.97 / 0.72 | 1.10 / 1.48 |
| 26cw_dep | 1.8-2.5 | 31.4 / 299.5 | **0.859 / 0.876** | **0.601 / 0.629** | 0.22 / 0.22 | **95.9 / 97.9** | **1.07 / 0.00** | 0.29 / 4.65 | 0.7 / 6.8 | 0.0052 / 0.0039 | 0.99 / 0.88 | 1.01 / 1.92 |
| 26cw_p1.0 | 1.8-2.5 | 34.7 / 304.9 | **0.842 / 0.873** | **0.567 / 0.624** | **0.53 / 0.29** | **95.5 / 96.2** | **1.28 / 0.21** | 0.58 / 3.49 | 1.3 / 7.0 | 0.0041 / 0.0048 | 0.93 / 0.96 | 1.17 / 2.06 |
| 9fml_dep | 1.8-2.5 | 39.4 / 643.6 | **0.827 / 0.849** | **0.699 / 0.722** | **0.16 / 0.04** | 98.5 / 97.7 | 0.00 / 0.00 | 0.04 / 1.61 | 0.9 / 2.8 | 0.0056 / 0.0049 | 1.12 / 0.68 | 0.77 / 1.30 |
| 9fml_p1.0 | 1.8-2.5 | 42.1 / 703.6 | **0.819 / 0.845** | **0.668 / 0.712** | **0.45 / 0.27** | 98.0 / 97.7 | 0.03 / 0.03 | 0.04 / 1.48 | 1.0 / 4.1 | 0.0050 / 0.0053 | 1.07 / 0.88 | 0.81 / 1.39 |
| 7td0_dep | 2.5-3.2 | 43.0 / 15.3 | 0.792 / - | 0.536 / - | 0.22 / - | 98.1 / - | 0.11 / - | 0.14 / - | 1.8 / - | 0.0057 / - | 0.94 / - | 0.94 / - |
| 7td0_p1.0 | 2.5-3.2 | 37.1 / 15.4 | 0.786 / - | 0.519 / - | 0.47 / - | 97.9 / - | 0.34 / - | 0.00 / - | 3.7 / - | 0.0056 / - | 0.94 / - | 1.19 / - |
| 7x22_dep | 2.5-3.2 | 37.9 / 500.4 | **0.808 / 0.819** | **0.528 / 0.549** | **0.20 / 0.18** | 97.4 / 95.5 | **0.16 / 0.00** | 0.18 / 2.02 | 2.3 / 7.5 | 0.0847 / 0.0033 | 1.87 / 0.82 | 1.12 / 1.96 |
| 7x22_p1.0 | 2.5-3.2 | 35.3 / 488.3 | **0.799 / 0.807** | **0.516 / 0.529** | **0.45 / 0.42** | 97.5 / 95.8 | **0.24 / 0.08** | 0.28 / 1.75 | 2.1 / 7.5 | 0.0827 / 0.0031 | 1.91 / 0.95 | 1.09 / 1.89 |
| 9n1q_dep | 2.5-3.2 | 39.9 / 475.5 | 0.814 / 0.762 | 0.500 / 0.497 | 0.20 / 0.23 | 97.8 / 96.7 | 0.00 / 0.00 | 0.60 / 1.20 | 2.1 / 4.7 | 0.0055 / 0.0023 | 0.96 / 0.54 | 1.04 / 1.51 |
| 9n1q_p1.0 | 2.5-3.2 | 37.3 / 446.8 | 0.804 / 0.788 | **0.484 / 0.506** | **0.57 / 0.49** | 97.8 / 95.7 | **0.17 / 0.00** | 0.40 / 2.50 | 2.4 / 5.8 | 0.0048 / 0.0037 | 0.92 / 0.80 | 1.06 / 1.92 |
| 9w23_dep | 2.5-3.2 | 39.9 / 331.3 | 0.894 / 0.888 | **0.534 / 0.545** | **0.21 / 0.11** | 95.4 / 93.9 | **0.29 / 0.00** | 0.66 / 2.40 | 3.7 / 4.9 | 0.0081 / 0.0045 | 1.25 / 0.68 | 1.48 / 1.95 |
| 9w23_p1.0 | 2.5-3.2 | 35.8 / 29.5 | 0.880 / - | 0.511 / - | 0.55 / - | 95.6 / - | 0.22 / - | 0.58 / - | 6.2 / - | 0.0583 / - | 2.23 / - | 1.64 / - |
| 8xvm_dep | 2.5-3.2 | 34.6 / 696.3 | 0.800 / 0.495 | **0.319 / 0.323** | **0.22 / 0.16** | **94.7 / 94.8** | **0.56 / 0.00** | 0.28 / 0.63 | 4.2 / 7.6 | 0.0086 / 0.0026 | 1.14 / 0.65 | 1.57 / 1.77 |
| 8xvm_p1.0 | 2.5-3.2 | 33.8 / 662.6 | 0.793 / 0.469 | **0.303 / 0.310** | 0.71 / 0.72 | 95.0 / 94.3 | **0.68 / 0.00** | 0.56 / 2.31 | 4.2 / 9.7 | 0.0064 / 0.0036 | 1.05 / 0.89 | 1.55 / 2.18 |
| 6nsk_dep | 2.5-3.2 | 34.2 / 15.1 | 0.842 / - | 0.599 / - | 0.21 / - | 97.9 / - | 0.37 / - | 0.00 / - | 1.6 / - | 0.0062 / - | 1.00 / - | 0.92 / - |
| 6nsk_p1.0 | 2.5-3.2 | 34.0 / 15.1 | 0.837 / - | 0.586 / - | 0.40 / - | 98.4 / - | 0.37 / - | 0.11 / - | 11.3 / - | 0.0056 / - | 0.95 / - | 1.57 / - |
| 9ogl_dep | 2.5-3.2 | 47.9 / 682.0 | 0.797 / 0.778 | **0.480 / 0.483** | **0.27 / 0.22** | 97.3 / 95.2 | **0.53 / 0.03** | 0.35 / 1.88 | 3.7 / 12.8 | 0.0090 / 0.0050 | 1.28 / 0.80 | 1.29 / 2.16 |
| 9ogl_p1.0 | 2.5-3.2 | 47.2 / 717.8 | 0.794 / 0.743 | 0.476 / 0.444 | 0.52 / 0.69 | 96.9 / 94.9 | **0.47 / 0.16** | 0.57 / 2.69 | 4.7 / 15.3 | 0.0094 / 0.0059 | 1.32 / 0.98 | 1.43 / 2.37 |
| 9nb5_dep | 2.5-3.2 | 42.5 / 578.1 | **0.835 / 0.841** | **0.531 / 0.540** | **0.23 / 0.13** | **97.2 / 97.3** | **0.16 / 0.04** | 0.57 / 2.73 | 3.4 / 4.5 | 0.0068 / 0.0027 | 1.02 / 0.55 | 1.28 / 1.69 |
| 9nb5_p1.0 | 2.5-3.2 | 38.2 / 616.4 | **0.828 / 0.834** | **0.512 / 0.529** | **0.52 / 0.50** | 97.4 / 95.9 | **0.16 / 0.08** | 0.62 / 3.01 | 3.4 / 7.3 | 0.0067 / 0.0044 | 1.04 / 0.84 | 1.25 / 2.05 |
| 7xfi_dep | 2.5-3.2 | 35.2 / 13.9 | 0.821 / - | 0.553 / - | 0.24 / - | 99.2 / - | 0.00 / - | 0.00 / - | 1.3 / - | 0.0212 / - | 1.51 / - | 0.85 / - |
| 7xfi_p1.0 | 2.5-3.2 | 43.5 / 15.0 | 0.812 / - | 0.533 / - | 0.47 / - | 99.3 / - | 0.00 / - | 0.00 / - | 1.5 / - | 0.0211 / - | 1.47 / - | 0.89 / - |
| 9mys_dep | 3.2-4.0 | 36.7 / 353.5 | 0.801 / 0.769 | **0.299 / 0.302** | **0.35 / 0.23** | 98.1 / 95.6 | **0.06 / 0.00** | 0.15 / 2.22 | 4.7 / 13.8 | 0.0177 / 0.0056 | 1.50 / 0.72 | 1.24 / 2.22 |
| 9mys_p1.0 | 3.2-4.0 | 38.2 / 390.8 | 0.797 / 0.760 | 0.293 / 0.286 | **0.77 / 0.73** | 98.0 / 95.4 | 0.06 / 0.06 | 0.15 / 1.70 | 5.6 / 14.2 | 0.0186 / 0.0042 | 1.53 / 0.80 | 1.31 / 2.15 |
| 7o43_dep | 3.2-4.0 | 39.3 / 292.5 | 0.756 / 0.731 | **0.438 / 0.439** | **0.23 / 0.18** | 91.2 / 84.7 | **1.29 / 0.19** | 0.41 / 2.79 | 3.7 / 10.8 | 0.0074 / 0.0039 | 1.25 / 0.72 | 1.67 / 2.56 |
| 7o43_p1.0 | 3.2-4.0 | 37.7 / 305.9 | 0.739 / 0.738 | **0.412 / 0.429** | **0.64 / 0.52** | 91.0 / 84.5 | **1.80 / 0.19** | 0.33 / 3.45 | 4.6 / 13.7 | 0.0058 / 0.0055 | 1.19 / 0.98 | 1.76 / 2.72 |
| 5lk7_dep | 3.2-4.0 | 33.9 / 263.5 | **0.880 / 0.884** | **0.559 / 0.568** | 0.18 / 0.21 | 96.7 / 95.5 | **0.41 / 0.14** | 0.31 / 2.17 | 1.9 / 9.0 | 0.0093 / 0.0043 | 1.31 / 0.72 | 1.16 / 2.05 |
| 5lk7_p1.0 | 3.2-4.0 | 35.1 / 264.0 | 0.864 / 0.865 | **0.543 / 0.549** | 0.43 / 0.51 | 95.9 / 95.2 | 0.00 / 0.14 | 0.46 / 3.41 | 2.8 / 11.2 | 0.0068 / 0.0040 | 1.23 / 0.84 | 1.36 / 2.31 |
| 9uuq_dep | 3.2-4.0 | 37.9 / 438.9 | 0.816 / 0.798 | **0.406 / 0.407** | **0.23 / 0.15** | 96.6 / 95.5 | **0.16 / 0.00** | 0.04 / 1.37 | 5.0 / 7.7 | 0.0052 / 0.0029 | 0.98 / 0.71 | 1.48 / 1.84 |
| 9uuq_p1.0 | 3.2-4.0 | 43.1 / 456.2 | 0.800 / 0.792 | **0.388 / 0.397** | **0.70 / 0.63** | 96.2 / 94.9 | **0.27 / 0.04** | 0.09 / 1.90 | 5.3 / 10.3 | 0.0143 / 0.0036 | 1.11 / 0.94 | 1.54 / 2.10 |
| 9rir_dep | 3.2-4.0 | 37.2 / 70.4 | 0.862 / - | 0.522 / - | 0.18 / - | 97.9 / - | 0.10 / - | 0.11 / - | 2.2 / - | 0.0062 / - | 1.09 / - | 1.02 / - |
| 9rir_p1.0 | 3.2-4.0 | 35.8 / 300.1 | 0.845 / 0.831 | **0.504 / 0.538** | **0.48 / 0.33** | 97.2 / 95.2 | **0.19 / 0.00** | 0.34 / 3.92 | 3.6 / 8.1 | 0.0111 / 0.0051 | 1.17 / 0.83 | 1.29 / 2.22 |
| 8tpq_dep | 3.2-4.0 | 35.3 / 262.0 | **0.847 / 0.872** | **0.506 / 0.513** | **0.19 / 0.17** | 98.0 / 95.8 | 0.00 / 0.00 | 0.00 / 4.60 | 1.6 / 8.0 | 0.0068 / 0.0042 | 1.06 / 0.64 | 0.91 / 2.23 |
| 8tpq_p1.0 | 3.2-4.0 | 34.6 / 256.8 | **0.837 / 0.868** | **0.487 / 0.501** | **0.57 / 0.49** | 98.0 / 95.5 | 0.09 / 0.09 | 0.34 / 3.25 | 4.8 / 10.6 | 0.0269 / 0.0063 | 1.46 / 0.88 | 1.25 / 2.25 |
| 6lpb_dep | 3.2-4.0 | 34.3 / 242.3 | 0.793 / 0.773 | **0.423 / 0.435** | **0.24 / 0.20** | 97.0 / 95.6 | **0.19 / 0.00** | 0.52 / 3.98 | 4.5 / 8.9 | 0.0057 / 0.0041 | 0.99 / 0.64 | 1.39 / 2.24 |
| 6lpb_p1.0 | 3.2-4.0 | 33.7 / 226.0 | 0.773 / 0.759 | **0.392 / 0.415** | **0.70 / 0.60** | 97.2 / 95.9 | **0.28 / 0.00** | 0.31 / 3.77 | 4.2 / 10.2 | 0.0044 / 0.0033 | 0.93 / 0.77 | 1.35 / 2.25 |
| 9n65_dep | 3.2-4.0 | 32.1 / 298.0 | 0.833 / 0.808 | 0.422 / 0.420 | **0.28 / 0.21** | 98.2 / 96.2 | **0.27 / 0.00** | 0.11 / 2.73 | 4.4 / 7.3 | 0.0055 / 0.0030 | 0.98 / 0.73 | 1.22 / 1.99 |
| 9n65_p1.0 | 3.2-4.0 | 34.4 / 303.1 | 0.820 / 0.810 | **0.405 / 0.413** | **0.63 / 0.54** | 97.9 / 96.2 | **0.45 / 0.00** | 0.00 / 3.05 | 3.9 / 8.8 | 0.0054 / 0.0036 | 0.98 / 0.96 | 1.19 / 2.09 |
| 9oe8_dep | 3.2-4.0 | 36.2 / 293.2 | **0.863 / 0.867** | 0.401 / 0.400 | **0.22 / 0.14** | 95.2 / 94.7 | **0.26 / 0.09** | 0.10 / 1.46 | 5.0 / 5.2 | 0.0059 / 0.0025 | 0.98 / 0.64 | 1.59 / 1.77 |
| 9oe8_p1.0 | 3.2-4.0 | 36.6 / 285.3 | **0.846 / 0.850** | **0.375 / 0.379** | **0.68 / 0.67** | 95.7 / 95.0 | **0.43 / 0.09** | 0.21 / 1.88 | 5.6 / 11.3 | 0.0057 / 0.0037 | 0.96 / 0.84 | 1.61 / 2.13 |
| 7pf4_dep | 4.0-4.5 | 35.4 / 323.6 | 0.805 / 0.761 | 0.300 / 0.295 | **0.41 / 0.39** | 98.3 / 98.1 | 0.00 / 0.00 | 0.00 / 1.26 | 10.5 / 14.4 | 0.0223 / 0.0038 | 1.75 / 0.72 | 1.54 / 1.74 |
| 7pf4_p1.0 | 4.0-4.5 | 38.7 / 313.1 | 0.799 / 0.750 | 0.291 / 0.285 | **0.74 / 0.67** | 98.5 / 97.2 | 0.00 / 0.00 | 0.31 / 3.46 | 10.8 / 16.6 | 0.0224 / 0.0040 | 1.77 / 0.82 | 1.55 / 2.28 |
| 9bvo_dep | 4.0-4.5 | 32.5 / 242.9 | 0.803 / 0.759 | 0.351 / 0.348 | **0.31 / 0.26** | 97.8 / 94.7 | **0.31 / 0.16** | **0.52 / 0.00** | 4.0 / 8.7 | 0.0067 / 0.0033 | 1.16 / 0.80 | 1.23 / 1.84 |
| 9bvo_p1.0 | 4.0-4.5 | 34.3 / 467.2 | 0.793 / 0.747 | 0.344 / 0.329 | 0.80 / 0.82 | 97.8 / 95.1 | **0.31 / 0.00** | **0.69 / 0.00** | 8.3 / 9.4 | 0.0316 / 0.0040 | 1.62 / 0.97 | 1.49 / 1.83 |
| 6nr4_dep | 4.0-4.5 | 43.1 / 431.8 | 0.797 / 0.785 | **0.392 / 0.402** | **0.24 / 0.24** | 96.6 / 95.6 | **0.14 / 0.00** | **0.20 / 0.00** | 2.0 / 9.6 | 0.0056 / 0.0049 | 0.90 / 0.69 | 1.18 / 1.81 |
| 6nr4_p1.0 | 4.0-4.5 | 39.6 / 708.6 | 0.777 / 0.776 | **0.372 / 0.391** | **0.67 / 0.54** | 97.0 / 95.4 | **0.03 / 0.00** | **0.05 / 0.00** | **11.2 / 8.5** | 0.0644 / 0.0049 | 1.91 / 0.84 | 1.74 / 1.78 |
| 7wvq_dep | 4.0-4.5 | 42.3 / 512.9 | 0.609 / 0.538 | 0.122 / 0.116 | **0.53 / 0.44** | **96.3 / 97.6** | **0.11 / 0.03** | **0.55 / 0.03** | 7.5 / 10.8 | 0.0057 / 0.0028 | 1.13 / 0.69 | **1.66 / 1.64** |
| 7wvq_p1.0 | 4.0-4.5 | 40.7 / 527.0 | 0.603 / 0.535 | **0.118 / 0.121** | **0.99 / 0.96** | 96.5 / 96.2 | **0.19 / 0.03** | **0.76 / 0.00** | 8.2 / 13.4 | 0.0058 / 0.0034 | 1.14 / 0.84 | 1.68 / 1.89 |
| 9gv5_dep | 4.0-4.5 | 33.0 / 196.1 | 0.700 / 0.639 | 0.246 / 0.241 | 0.16 / 0.28 | 96.6 / 92.5 | 0.00 / 0.00 | 0.00 / 2.46 | 1.3 / 11.7 | 0.0048 / 0.0032 | 1.02 / 0.86 | 1.07 / 2.35 |
| 9gv5_p1.0 | 4.0-4.5 | 34.1 / 166.5 | 0.685 / 0.630 | **0.224 / 0.232** | **0.88 / 0.67** | 96.6 / 93.1 | 0.00 / 0.00 | 0.00 / 1.40 | 2.4 / 18.3 | 0.0049 / 0.0039 | 1.05 / 1.07 | 1.24 / 2.32 |
| 6pw6_dep | 4.0-4.5 | 36.4 / 302.4 | 0.819 / - | 0.372 / - | 0.31 / - | 95.9 / - | 0.94 / - | 1.69 / - | 6.6 / - | 0.0076 / - | 1.27 / - | 1.82 / - |
| 6pw6_p1.0 | 4.0-4.5 | 36.7 / 19.0 | 0.807 / - | 0.362 / - | 0.63 / - | 96.6 / - | 0.78 / - | 1.94 / - | 7.2 / - | 0.0076 / - | 1.30 / - | 1.84 / - |
| 9bzm_dep | 4.0-4.5 | 39.2 / 620.7 | 0.778 / 0.733 | **0.320 / 0.325** | 0.31 / 0.40 | 98.7 / 98.0 | 0.00 / 0.00 | **0.12 / 0.06** | 5.5 / 14.0 | 0.0053 / 0.0042 | 0.94 / 0.73 | 1.30 / 1.65 |
| 9bzm_p1.0 | 4.0-4.5 | 42.0 / 365.0 | 0.772 / 0.750 | **0.310 / 0.325** | **0.76 / 0.69** | 98.5 / 95.9 | **0.10 / 0.00** | **0.23 / 0.00** | 8.0 / 18.6 | 0.0144 / 0.0054 | 1.34 / 0.94 | 1.44 / 2.05 |
| 8rd9_dep | 4.0-4.5 | 46.7 / 354.8 | 0.738 / 0.730 | 0.224 / 0.218 | 0.25 / 0.25 | 97.3 / 94.7 | **0.76 / 0.38** | **0.14 / 0.10** | 6.3 / 16.8 | 0.0050 / 0.0033 | 1.07 / 0.80 | 1.47 / 2.09 |
| 8rd9_p1.0 | 4.0-4.5 | 37.4 / 376.6 | 0.730 / 0.713 | 0.221 / 0.210 | **0.86 / 0.85** | 97.5 / 94.4 | **0.67 / 0.25** | **0.48 / 0.14** | 7.6 / 16.9 | 0.0062 / 0.0038 | 1.16 / 0.94 | 1.52 / 2.11 |
| 8yby_dep | 4.0-4.5 | 49.4 / 558.2 | 0.679 / 0.571 | **0.236 / 0.240** | **0.37 / 0.28** | 92.0 / 89.6 | **0.95 / 0.03** | **1.02 / 0.00** | 9.9 / 21.2 | 0.0082 / 0.0047 | 1.38 / 0.96 | 2.01 / 2.38 |
| 8yby_p1.0 | 4.0-4.5 | 48.2 / 550.8 | 0.666 / 0.537 | 0.224 / 0.221 | **0.86 / 0.82** | 92.0 / 90.7 | **0.98 / 0.06** | **1.02 / 0.03** | 10.0 / 18.2 | 0.0081 / 0.0041 | 1.39 / 1.00 | 2.02 / 2.29 |

![RefineModel vs Phenix per run](model-refine-benchmark.png)

### Medians and counts of better and worse runs

Over the runs both programs finished. Bonds and angles have no better or worse: both are held by their restraints.

| Set | Metric | Cases | Median Celeris | Median Phenix | Median Celeris / Phenix | Celeris better | Celeris worse |
|---|---|---|---|---|---|---|---|
| all dep | CC_mask | 29 | 0.808 | 0.798 | 101.6 % | 17 | 12 |
| all dep | Q | 29 | 0.438 | 0.439 | 98.8 % | 9 | 20 |
| all dep | Cα (Å) | 29 | 0.23 | 0.21 | - | 7 | 21 |
| all dep | Rama fav | 29 | 97.0 | 95.6 | - | 22 | 6 |
| all dep | Rama out | 29 | 0.19 | 0.00 | - | 0 | 21 |
| all dep | Rot out | 29 | 0.18 | 1.75 | - | 22 | 6 |
| all dep | Clash | 29 | 3.7 | 8.0 | - | 29 | 0 |
| all dep | Bonds | 29 | 0.0059 | 0.0039 | - | - | - |
| all dep | Angles | 29 | 1.07 | 0.71 | - | - | - |
| all dep | MolProbity | 29 | 1.24 | 1.84 | - | 28 | 1 |
| all p1.0 | CC_mask | 29 | 0.799 | 0.788 | 101.2 % | 17 | 10 |
| all p1.0 | Q | 29 | 0.412 | 0.429 | 97.0 % | 6 | 23 |
| all p1.0 | Cα (Å) | 29 | 0.64 | 0.54 | - | 5 | 24 |
| all p1.0 | Rama fav | 29 | 97.2 | 95.5 | - | 25 | 3 |
| all p1.0 | Rama out | 29 | 0.24 | 0.03 | - | 1 | 22 |
| all p1.0 | Rot out | 29 | 0.31 | 1.88 | - | 22 | 6 |
| all p1.0 | Clash | 29 | 4.2 | 10.2 | - | 28 | 1 |
| all p1.0 | Bonds | 29 | 0.0067 | 0.0041 | - | - | - |
| all p1.0 | Angles | 29 | 1.16 | 0.88 | - | - | - |
| all p1.0 | MolProbity | 29 | 1.36 | 2.10 | - | 29 | 0 |
| all | CC_mask | 58 | 0.802 | 0.790 | 101.4 % | 34 | 22 |
| all | Q | 58 | 0.430 | 0.437 | 98.2 % | 15 | 43 |
| all | Cα (Å) | 58 | 0.36 | 0.28 | - | 12 | 45 |
| all | Rama fav | 58 | 97.2 | 95.6 | - | 47 | 9 |
| all | Rama out | 58 | 0.21 | 0.00 | - | 1 | 43 |
| all | Rot out | 58 | 0.26 | 1.80 | - | 44 | 12 |
| all | Clash | 58 | 3.8 | 9.0 | - | 57 | 1 |
| all | Bonds | 58 | 0.0066 | 0.0040 | - | - | - |
| all | Angles | 58 | 1.12 | 0.80 | - | - | - |
| all | MolProbity | 58 | 1.29 | 2.02 | - | 57 | 1 |
| 1.8-2.5 | CC_mask | 14 | 0.848 | 0.874 | 97.8 % | 1 | 13 |
| 1.8-2.5 | Q | 14 | 0.654 | 0.696 | 96.0 % | 1 | 13 |
| 1.8-2.5 | Cα (Å) | 14 | 0.29 | 0.21 | - | 4 | 10 |
| 1.8-2.5 | Rama fav | 14 | 97.1 | 97.4 | - | 6 | 6 |
| 1.8-2.5 | Rama out | 14 | 0.31 | 0.00 | - | 0 | 9 |
| 1.8-2.5 | Rot out | 14 | 0.15 | 1.73 | - | 12 | 0 |
| 1.8-2.5 | Clash | 14 | 1.3 | 5.0 | - | 14 | 0 |
| 1.8-2.5 | Bonds | 14 | 0.0055 | 0.0045 | - | - | - |
| 1.8-2.5 | Angles | 14 | 1.06 | 0.76 | - | - | - |
| 1.8-2.5 | MolProbity | 14 | 1.09 | 1.58 | - | 14 | 0 |
| 2.5-3.2 | CC_mask | 11 | 0.804 | 0.788 | 102.0 % | 7 | 4 |
| 2.5-3.2 | Q | 11 | 0.500 | 0.506 | 98.0 % | 2 | 9 |
| 2.5-3.2 | Cα (Å) | 11 | 0.27 | 0.23 | - | 3 | 8 |
| 2.5-3.2 | Rama fav | 11 | 97.3 | 95.5 | 101.6 % | 9 | 2 |
| 2.5-3.2 | Rama out | 11 | 0.24 | 0.00 | - | 0 | 10 |
| 2.5-3.2 | Rot out | 11 | 0.56 | 2.31 | - | 11 | 0 |
| 2.5-3.2 | Clash | 11 | 3.4 | 7.5 | - | 11 | 0 |
| 2.5-3.2 | Bonds | 11 | 0.0081 | 0.0036 | - | - | - |
| 2.5-3.2 | Angles | 11 | 1.14 | 0.80 | - | - | - |
| 2.5-3.2 | MolProbity | 11 | 1.28 | 1.95 | - | 11 | 0 |
| 3.2-4.0 | CC_mask | 17 | 0.820 | 0.808 | 101.2 % | 11 | 5 |
| 3.2-4.0 | Q | 17 | 0.412 | 0.420 | 98.6 % | 3 | 14 |
| 3.2-4.0 | Cα (Å) | 17 | 0.43 | 0.33 | - | 2 | 15 |
| 3.2-4.0 | Rama fav | 17 | 97.0 | 95.5 | 101.8 % | 17 | 0 |
| 3.2-4.0 | Rama out | 17 | 0.26 | 0.04 | - | 1 | 13 |
| 3.2-4.0 | Rot out | 17 | 0.21 | 2.79 | - | 17 | 0 |
| 3.2-4.0 | Clash | 17 | 4.5 | 10.2 | - | 17 | 0 |
| 3.2-4.0 | Bonds | 17 | 0.0068 | 0.0040 | - | - | - |
| 3.2-4.0 | Angles | 17 | 1.11 | 0.77 | - | - | - |
| 3.2-4.0 | MolProbity | 17 | 1.35 | 2.22 | - | 17 | 0 |
| 4.0-4.5 | CC_mask | 16 | 0.755 | 0.731 | 106.2 % | 15 | 0 |
| 4.0-4.5 | Q | 16 | 0.268 | 0.263 | 101.1 % | 9 | 7 |
| 4.0-4.5 | Cα (Å) | 16 | 0.60 | 0.49 | - | 3 | 12 |
| 4.0-4.5 | Rama fav | 16 | 97.2 | 95.3 | 102.1 % | 15 | 1 |
| 4.0-4.5 | Rama out | 16 | 0.12 | 0.00 | - | 0 | 11 |
| 4.0-4.5 | Rot out | 16 | 0.27 | 0.03 | - | 4 | 12 |
| 4.0-4.5 | Clash | 16 | 7.8 | 14.2 | - | 15 | 1 |
| 4.0-4.5 | Bonds | 16 | 0.0065 | 0.0040 | - | - | - |
| 4.0-4.5 | Angles | 16 | 1.16 | 0.84 | - | - | - |
| 4.0-4.5 | MolProbity | 16 | 1.50 | 1.97 | - | 15 | 1 |

The 4.0-4.5 Å bin is the one place where Celeris has more rotamer outliers (0.27 vs 0.03 %, worse in 12 of 16).

**8XVM needs care.** Phenix reads CC_mask 0.495 / 0.469 there against Celeris's 0.800 / 0.793, FSC vs half 2 0.288 vs 0.635, with Q level (0.323 vs 0.319). Its refined B factors fell to a median of 90 Å² from a start of 254, while Celeris stayed at 253. This entry's starts are the ones with B capped for this benchmark (5 % of atoms, see Run notes); the cap was not shown to cause it, and it may be a real effect of Phenix's B refinement on this map. Without 8XVM, CC_mask is 32 better / 22 worse over 56 runs (0.803 vs 0.795) and the half-map count 19 / 6.

### Half-map runs

Refined against half 1, scored against half 2. Median FSC 0.664 vs 0.644 (Celeris better 20, worse 6), work minus free 0.0174 vs 0.0205 (smaller in 19, larger in 7). The six FSC losses, 8A2Z, 9CBW, 7OZK, 9I92, 26CW and 9FML, are all in the 1.8-2.5 Å bin, which agrees with the full-map table: at those resolutions Phenix's better fit holds on the unused half too.

| Half-1 run | FSC half 2 (not used) Celeris / Phenix | Work - free Celeris / Phenix |
|---|---|---|
| 8a2z_half1_dep | 0.7236 / 0.7496 | -0.0002 / 0.0044 |
| 7uze_half1_dep | 0.7019 / 0.6915 | 0.0122 / 0.0176 |
| 9cbw_half1_dep | 0.6822 / 0.7019 | 0.0072 / 0.0100 |
| 7ozk_half1_dep | 0.6540 / 0.6685 | 0.0003 / 0.0049 |
| 9i92_half1_dep | 0.6971 / 0.6982 | 0.0089 / 0.0094 |
| 26cw_half1_dep | 0.6568 / 0.6587 | -0.0012 / -0.0045 |
| 9fml_half1_dep | 0.7600 / 0.7866 | 0.0004 / 0.0029 |
| 7x22_half1_dep | 0.7390 / 0.7385 | 0.0100 / 0.0200 |
| 9n1q_half1_dep | 0.6402 / 0.6043 | 0.0066 / 0.0167 |
| 9w23_half1_dep | 0.7585 / 0.7483 | 0.0148 / 0.0202 |
| 8xvm_half1_dep | 0.6348 / 0.2882 | 0.0229 / 0.0214 |
| 6nsk_half1_dep | 0.6584 / - | 0.0176 / - |
| 9ogl_half1_dep | 0.6915 / 0.6539 | 0.0189 / 0.0275 |
| 7xfi_half1_dep | 0.7072 / - | 0.0145 / - |
| 7o43_half1_dep | 0.5310 / 0.5071 | 0.0279 / 0.0550 |
| 9uuq_half1_dep | 0.6062 / 0.5838 | 0.0159 / 0.0287 |
| 9rir_half1_dep | 0.6843 / 0.6542 | 0.0157 / 0.0297 |
| 8tpq_half1_dep | 0.7216 / 0.7032 | 0.0247 / 0.0282 |
| 6lpb_half1_dep | 0.6934 / 0.6336 | 0.0246 / 0.0315 |
| 9n65_half1_dep | 0.6599 / 0.5929 | 0.0276 / 0.0232 |
| 9oe8_half1_dep | 0.6681 / 0.6288 | 0.0260 / 0.0280 |
| 9bvo_half1_dep | 0.6052 / 0.5431 | 0.0280 / 0.0156 |
| 6nr4_half1_dep | 0.6224 / 0.5736 | 0.0315 / 0.0480 |
| 9gv5_half1_dep | 0.3912 / 0.3178 | 0.0334 / 0.0240 |
| 6pw6_half1_dep | 0.6013 / 0.5349 | 0.0321 / 0.0182 |
| 9bzm_half1_dep | 0.8072 / 0.6993 | 0.0103 / 0.0162 |
| 8rd9_half1_dep | 0.3989 / 0.3483 | 0.0367 / 0.0491 |
| 8yby_half1_dep | 0.4886 / 0.3508 | 0.0216 / 0.0207 |

### Failures

RefineModel: none after the infrastructure retries above. Phenix: 16 of 100 runs, reasons from its logs, all at its defaults with no restraint files supplied.

| Entry | Runs | Reason |
|---|---|---|
| 6WTI, 9EBT, 7TD0, 6NSK, 7XFI | all 12 (6NSK and 7XFI also half 1) | "Fatal problems interpreting model file: unknown nonbonded energy type symbols" (ligands or modified residues with no restraints, for example HEO, A23, NKP, XP4, DI) |
| 9W23, 6PW6 | perturbed start | "Unable to determine the linking chiral atoms" |
| 9RIR | deposited start, twice | RuntimeError: bond distance 63.8 Å > 50 |
| 6PW6 | deposited start, twice | exit code 1 during XYZ refinement, no message |

The first row is not a fair count against Phenix: an eLBOW restraint file, which a user would make, would probably let those run. It was not tried, because the rule keeps what cannot run listed with its reason. It does mean these entries are missing from every paired number above.

### Wall time

Times of the test run. In the rerun with the four later defaults the median was 69 s (max 470 s; "Time" below), on
other cards.

| Program | Machines | Median | Max | Runs |
|---|---|---|---|---|
| RefineModel | one GPU, 4 cores: RTX PRO 4500 Blackwell (45 runs), RTX 4500 Ada (27) | 37 s | 64 s | 72 full-map |
| Phenix | 8 CPU cores | 403 s | 829 s | those of the 72 that finished |

## Deposited rotamer and Ramachandran outliers

The analysis was fixed before the runs.

Per-residue classes are `phenix.rotalyze` / `phenix.ramalyze` on every model. A chi angle counts as moved beyond 30° (terminal symmetric chi of PHE TYR ASP GLU and the amide / ring flips of ASN GLN HIS taken modulo 180).

**(a) Deposited rotamer outliers on the benchmark.** Set: residues OUTLIER in the deposited model. Celeris "moved" = any chi moved or no longer OUTLIER; Phenix "kept" = no chi moved and still OUTLIER. For residues Celeris moves and Phenix keeps: side-chain Q (full map) and side-chain CC in the unused half (half-1 runs, half map 2) before / after in both programs. A change counts as gain or loss at |dQ| >= 0.03 or |dCC| >= 0.03. The deposited model has seen both halves, so "before" on half 2 is favoured; Celeris against Phenix on the same residue is the fair comparison.

**(b) Ground truth.** 10 maps at <= 2.0 Å, not in the benchmark: 92 candidates under the same filters, permuted with seed + 100, models screened in that order, first 10 with >= 2 rotamer outliers by the Top8000 table (a choice made to have cases at all, with no look at maps or refinements).
An outlier is "real" when, in the unfiltered map, its side-chain Q >= 0.5 and beats every library rotamer of the residue by >= 0.1 (neighbours kept). Maps are low-passed to 3.2 Å (cosine edge, no noise added, so these low-pass maps are cleaner than real 3.2 Å maps) and refined from three starts by both programs: deposited, p1.0, and `flip`: the deposited model with up to 40 true non-outliers (favoured >= 2 %, side-chain Q >= 0.6, at least 3 residues apart) turned chi1 +- 120°, and up to 20 favoured residues (backbone Q >= 0.6, not next to a turned side chain) with the peptide to the next residue flipped 180° about CA-CA.
Reported: share of real outliers whose chi angles stay within 30° of the high-resolution model, against the same share for ordinary residues; share of the turned rotamers and flipped peptides restored.

**(c) Ramachandran outliers.** Same two questions. On the benchmark: for each residue that is OUTLIER in Celeris's model, whether it was OUTLIER in the deposited model and in Phenix's, and backbone Q (full map) and CC (unused half) in deposited, Celeris and Phenix. "Density-supported" = Celeris's is not below Phenix's by 0.03 on the same residue; "stuck" = lower by >= 0.03. Ground truth: real Ramachandran outliers of the 10 maps (backbone Q >= 0.5; its peptide oxygens fit better than flipped), phi / psi within 30° of the high-resolution model after refinement against the low-passed map.

**(d) Conclusion and weight.** Whether 0.00 % is better or an artefact, in numbers from (a) - (c). If the term overrides density: `outlier_slack` of `rotamer_search` (the map loss an outlier may take to move; 1.0 in the test run) and `WEIGHTS["rotamer"]` (default 1.0) are scanned, on the tuning set (aldolase, HCN1, TRPV1) and the low-passed ground-truth maps only, never the benchmark, as a recommendation.

### Ground-truth set

| PDB | Map | Res (Å) | Atoms | Box | Rotamer outliers (Top8000) | Title |
|---|---|---|---|---|---|---|
| 8P73 | EMD-17516 | 2.0 | 5169 | 384x384x384 | 10 | Cryo-EM structure of CAK in complex with inhibitor ICEC0829 |
| 8ZAJ | EMD-39878 | 2.0 | 3620 | 300x300x300 | 13 | Cryo-EM structure of a 55 kDa nucleoplasmin domain of AtFKBP53 |
| 9C4O | EMD-45192 | 1.99 | 5283 | 320x320x320 | 2 | Cryo-EM structure of PqqU with ligand PQQ |
| 9O61 | EMD-70156 | 1.68 | 16392 | 360x360x360 | 16 | R-phycoerythrin |
| 8ZWB | EMD-60522 | 1.83 | 21069 | 350x350x350 | 8 | 1.8 Å resolution structure of the Photosystem I assembly intermediate  |
| 8P71 | EMD-17514 | 2.0 | 5217 | 384x384x384 | 4 | Cryo-EM structure of CAK in complex with inhibitor ICEC0574 |
| 9YLR | EMD-73092 | 1.99 | 15987 | 280x280x280 | 7 | Nucleosome scFv complex with a nick at SHL +5.3 |
| 9OTP | EMD-70844 | 1.95 | 29678 | 256x256x256 | 17 | Human glutamine synthetase R298A decamer under turnover conditions |
| 8P72 | EMD-17515 | 1.9 | 5227 | 384x384x384 | 3 | Cryo-EM structure of CAK in complex with inhibitor ICEC0768 |
| 7KQ5 | EMD-22992 | 2.0 | 2331 | 342x342x342 | 3 | Cryo-EM structure of a thermostable encapsulin from T. maritima |

Three of them (8P71, 8P72, 8P73) are one protein from one study; the rule kept them. Screened out: 9GMT (0 rotamer outliers), 9YDQ (1 rotamer outliers).

### Results

Some deposited rotamer outliers are real. In 92 of 333 deposited rotamer outliers (28 %) Celeris moved a residue Phenix kept, and the density usually says that was wrong (Q loss in 62, gain in 5, of 84 with values). In the other 72 % Phenix moved them too and neither program fits the unused half better. The 0.00 - 0.26 % is therefore partly an artefact, of the test run's `outlier_slack` = 1.0 rather than of the rotamer weight. On the same 26 real outliers, low-passed, neither program holds them well: Celeris keeps 11, Phenix 14; at slack 0 Celeris keeps 15.

Counts of residues are small in (b), and it comes from 8 proteins, three of them nearly the same: read 11 vs 14 of 26 as "about the same", not as a ranking.

#### (a) Deposited rotamer outliers on the benchmark

333 deposited rotamer outliers on the entries where both programs ran with the deposited start (moved = chi changed by > 30° or no longer an outlier).

| | Celeris | Phenix |
|---|---|---|
| Moved | 329 (99 %) | 240 (72 %) |
| Still an outlier afterwards | 8 | 99 |

The test set is the 92 that Celeris moved and Phenix kept (84 with both scores). Side-chain density, deposited to refined:

| On these residues | Lost >= 0.03 | Gained >= 0.03 | Same | Median |
|---|---|---|---|---|
| Celeris, Q, full map, vs deposited | 62 | 5 | 17 | -0.069 |
| Phenix, Q, full map, vs deposited | 4 | 7 | 73 | +0.005 |
| Celeris vs Phenix, Q, full map | 67 | 4 | 13 | -0.057 |
| Celeris vs Phenix, side-chain CC, full map | 48 | 13 | 23 | -0.033 |
| Celeris vs Phenix, CC vs the unused half (half-1 runs, n = 48) | 21 | 6 | 21 | -0.022 |
| Celeris vs Phenix, Q vs the unused half (n = 48) | 18 | 5 | 25 | -0.012 |

So on these 92 residues the map disagrees with Celeris's move, in the unused half as well. By bin, Q Celeris vs Phenix: 1.8-2.5 Å -0.094 (31 of 32 lost), 2.5-3.2 Å -0.054 (24 of 32), 3.2-4.0 Å -0.044 (12 of 20); the 4.0-4.5 Å bin has none, since Phenix keeps no such residue there.

The 232 both programs moved look different: on the unused half Celeris vs Phenix CC +0.001 (61 better, 55 worse), Q +0.020 (75, 50). Those outliers are not protected by the density in either program.

#### (b) Ground truth: maps at <= 2 Å low-passed to 3.2 Å

26 residues on 8 entries are real outliers by the pre-registered test (Q >= 0.5 at full resolution and better than the alternatives by 0.1). Kept = chi within 30° of the high-resolution model. 5 entries (8P73, 9O61, 8ZWB, 8P71, 8P72) stopped Phenix on ligands, so its starts had their non-standard residues removed; Celeris kept them.

| Start | Real rotamer outliers kept, Celeris | Phenix | Good favoured rotamers kept (controls), Celeris | Phenix |
|---|---|---|---|---|
| Deposited | 11 / 26 | 14 / 26 | 6656 / 7353 (90.5 %) | 6875 / 7355 (93.5 %) |
| Perturbed 1 Å | 8 / 26 | 11 / 26 | 6376 / 7353 (86.7 %) | 5976 / 7349 (81.3 %) |
| With turned rotamers and flipped peptides | 12 / 26 | 14 / 26 | 6619 / 7352 (90.0 %) | 6859 / 7356 (93.2 %) |

Still classed as an outlier from the deposited start: Celeris 1 of 26, Phenix 3. Their side-chain Q against the full-resolution map falls in both (median -0.106 Celeris, -0.066 Phenix). At 3.2 Å a real outlier is more often lost than kept, in either program.

**Restoring deliberately perturbed rotamers is the larger gap.** A true rotamer turned by 120° on purpose comes back in 135 of 400 runs for Celeris (34 %) and 258 of 399 for Phenix (65 %):

| The turn made it | Celeris | Phenix |
|---|---|---|
| Favored | 89 / 263 (34 %) | 158 / 262 (60 %) |
| Allowed | 19 / 62 (31 %) | 38 / 62 (61 %) |
| Outlier | 27 / 75 (36 %) | 62 / 75 (83 %) |

This does not change with `outlier_slack` or the rotamer weight in the scan below (97 - 107 of 320), so those two are not the cause. The cause was not established; the turned-outlier row shows that the search leaves the outlier but often picks the wrong rotamer.

**Flipped peptides: neither program restores any** (0 of 193 Celeris, 0 of 192 Phenix). They do clear part of the Ramachandran damage: the pair still has an outlier in 90 of 194 (Celeris) and 110 of 193 (Phenix), from 174 in the start.

#### (c) Ramachandran outliers: density-supported or stuck?

Median 0.21 % Celeris, 0.00 % Phenix (worse in 43 of 58). 156 outliers in Celeris's deposited-start models; of the 132 with all values, 20 were outliers already when deposited and 112 are new. Phenix has the residue as an outlier too in 25 of 330 across both starts.

| Residues outlier in Celeris | Better than Phenix | Worse | Same | Median |
|---|---|---|---|---|
| Backbone Q, full map (deposited start, n = 132) | 44 | 23 | 65 | +0.008 |
| Backbone CC vs the unused half (n = 120) | 47 | 25 | 48 | +0.012 |
| Backbone Q vs the unused half (n = 120) | 48 | 42 | 30 | -0.003 |
| New ones, Q vs deposited (n = 112) | 31 | 24 | 57 | +0.006 |

So Celeris's outliers are not paid for in density: where Celeris's model has an outlier and Phenix's does not, the map fits Celeris's model at least as well, slightly better on CC. That is not proof they are right; it means the map does not separate them, and Phenix's 0.00 % comes at no visible density cost either. On ground truth, real Ramachandran outliers (7, too few to weigh) survive 5 of 7 in both from the deposited start, 3 of 7 Celeris vs 5 of 7 Phenix from the perturbed one; good favoured backbones stay in 98.7 % Celeris, 100.0 % Phenix (deposited), 96.6 %, 98.8 % (perturbed). Median Ramachandran outliers on the low-passed maps: 0.32 % Celeris, 0.00 % Phenix. Read together: few are shown to be real, and the map does not separate the rest. Whether they are stuck in a local minimum was not tested directly; the flip runs show only that neither program crosses a peptide flip. Celeris does disturb good backbones a little more than Phenix.

#### (d) Is the low percentage better, or an artefact?

Both. Celeris has fewer rotamer outliers for two reasons, one good and one not:

- **Real part.** 72 % of deposited outliers Phenix moves too, and on those the two programs fit the unused half equally. Clash scores and MolProbity are better across the board.
- **Artefact.** In the other 28 % Celeris's move costs density (median Q -0.069, unused-half CC -0.022 vs Phenix).

**What overrides the density is `outlier_slack`, not the rotamer weight.** Measured only on the tuning set (aldolase, HCN1, TRPV1, deposited starts) and the low-passed ground-truth entries with real outliers, the benchmark never read:

| outlier_slack | Rotamer weight | Real kept (of 26) | Median dQ of those | Turned restored (of 320) | Controls kept (of 7171-7175) | Tuning rot out % | Tuning MolProbity | Tuning clash | GT rot out % | GT MolProbity |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 (test run) | 1.0 | 11 | -0.106 | 102 | 6524 | 0.00 | 1.11 | 3.18 | 0.00 | 0.98 |
| 0.5 | 1.0 | 13 | -0.097 | 106 | 6532 | 0.36 | 1.11 | 3.18 | 0.05 | 1.00 |
| 0.25 | 1.0 | 13 | -0.101 | 102 | 6523 | 0.36 | 1.10 | 3.13 | 0.16 | 0.97 |
| **0.0** | 1.0 | **15** | -0.076 | 104 | 6520 | 0.72 | 1.11 | 3.23 | 0.26 | 1.00 |
| -0.25 | 1.0 | 15 | -0.076 | 99 | 6523 | 0.72 | 1.11 | 3.23 | 0.37 | 0.98 |
| 1.0 | 0.5 | 13 | -0.114 | 103 | 6472 | 0.10 | 1.16 | 3.68 | 0.00 | 0.98 |
| 1.0 | 0.25 | 13 | -0.121 | 105 | 6447 | 0.05 | 1.15 | 3.64 | 0.00 | 1.00 |
| 1.0 | 0 | 13 | -0.110 | 107 | 6420 | 0.10 | 1.16 | 3.75 | 0.00 | 0.98 |
| -0.25 | 0.25 | 17 | -0.067 | 97 | 6443 | 1.49 | 1.28 | 3.60 | 0.57 | 1.00 |
| -0.25 | 0 | 17 | -0.062 | 98 | 6420 | 2.09 | 1.43 | 3.78 | 0.86 | 1.00 |

CC_mask (0.839 - 0.840, ground truth 0.902 - 0.903) and Q (0.473) on the tuning set do not move in any row.

The scan's medians hid one case. At `outlier_slack` 0, TRPV1 (deposited start) went from 0.00 to 6.49 % rotamer
outliers and MolProbity score 1.34 to 1.92, with CC_mask 0.7428 to 0.7403 (Phenix: 3.60 %, 2.48, 0.7889); at 0.5 it read
1.32 %, 1.38, 0.7427 and kept 13 of 26 real outliers. On a weak map the rotamer term's override does real work, so a
slack of 0 alone is not a plain improvement. RefineModel's rotamer search uses a slack of 0 together with a density
gain required of every move that is not an outlier's (0.25 in z units; [refinemodel](wiki/refinemodel.md)).

## Where the test run trailed Phenix

A diagnosis on the test run's outputs, made before any default changed. Every setting comparison uses the tuning
cases (aldolase, HCN1, TRPV1, β-galactosidase chain A) or the low-passed ground-truth entries, never the benchmark's
36 pairs; the comparison of coordinates and B factors and the per-residue parts read the benchmark's existing outputs.
Four tuning cases are too few to rank settings finely.

### Summary, largest first

| Cause | What it explains | Status |
|---|---|---|
| Unconverged coordinates: 100 L-BFGS iterations per blur level | From perturbed starts: on the 3 of 4 tuning cases where Celeris was behind, 300 iterations close 56 - 90 % of the Q gap; on Cα, aldolase and TRPV1 pass and 65 % of β-galactosidase's gap goes. CC_mask gap: 20 - 31 % on β-galactosidase and TRPV1, aldolase passes. Almost nothing from deposited starts | Measured on tuning; not run on the benchmark |
| Side chains in general | Q gap by atoms: side chain -0.0092, backbone +0.0008 (28 perturbed starts). Only at 1.8 - 2.5 Å does the backbone lose too (-0.0123, side chain -0.0196) | Where the gap is: measured. What part iterations and rotamer choice each hold: not separated |
| Remaining fit at 1.8 - 2.5 Å, tight or not | Aldolase deposited start Q 0.624 - 0.626 vs 0.644 with 100 or 300 iterations; β-galactosidase CC_mask 0.913 vs 0.9332 with 300, 0.9217 with bonds at 0.017 | Gap measured; cause unknown |
| Geometry weight stops at the 1.0° angle target | Doubling the weight on top of 300 iterations gains CC_mask 0.006 - 0.018 and Q 0.009 - 0.023, at bonds 0.009 - 0.015 (Phenix 0.004 - 0.006) | Measured on tuning |
| Rotamer search scoring | 71 % of lost rotamers: the true one did not score best | Measured on ground truth; its effect on Q not sized |
| No peptide flip step | The Ramachandran gap only, which costs no visible density (section (c)) | Measured; a flip step with a density-gain test was added afterwards (below) |
| B factors | Not the cause of the bin gap. At 2.5 - 4.5 Å Celeris's B is better | Measured |

So the gap is coordinates, not B. Q's gap is mostly side chains, and CC_mask only trails at 1.8 - 2.5 Å (0.848 vs 0.874), where it is entirely coordinates.

### 1. Coordinates or B?

CC_mask by `phenix.map_model_cc`, 56 of the 58 full-map runs where both programs finished (7PF4's swapped models did not score; not investigated).

| Set | Runs | Celeris | Celeris xyz, Phenix B per atom | Celeris xyz, Phenix B per residue | Phenix xyz, Celeris's B | Phenix | Phenix B on Celeris's xyz: better / worse | Same B, Phenix xyz vs Celeris: better / worse | Phenix vs Celeris: better / worse | Median B Celeris / Phenix |
|---|---|---|---|---|---|---|---|---|---|---|
| All | 56 | 0.802 | 0.785 | 0.782 | 0.803 | 0.795 | 20 / 36 | 30 / 26 | 23 / 33 | 36.8 / 76.2 |
| 1.8 - 2.5 Å | 14 | 0.848 | 0.848 | 0.840 | 0.875 | 0.874 | 8 / 6 | 12 / 2 | 13 / 1 | 10.7 / 30.8 |
| 2.5 - 3.2 Å | 11 | 0.804 | 0.782 | 0.770 | 0.804 | 0.788 | 4 / 7 | 5 / 6 | 4 / 7 | 32.0 / 69.5 |
| 3.2 - 4.0 Å | 17 | 0.820 | 0.810 | 0.808 | 0.815 | 0.808 | 6 / 11 | 9 / 8 | 6 / 11 | 46.7 / 86.7 |
| 4.0 - 4.5 Å | 14 | 0.734 | 0.733 | 0.733 | 0.710 | 0.721 | 2 / 12 | 4 / 10 | 0 / 14 | 134 / 165 |

B as the cause holds on the three entries that suggested it and fails as an account of the gap. On 8A2Z, 7UZE and 9I92 (deposited starts) Phenix's B per atom on Celeris's coordinates gains 0.015, 0.003 and 0.005. Across 1.8 - 2.5 Å it gains nothing at the median, while Phenix's coordinates with Celeris's B gain 0.027 and reach Phenix's own number. One B per residue costs little: Phenix's B averaged per residue reads 0.008 below its per-atom B on Celeris's coordinates at 1.8 - 2.5 Å, 0.012 at 2.5 - 3.2 Å, and at most 0.002 above that. Celeris's lower B values are not the problem by this score, though nothing here says they are physically right.

Q does not use B: the largest change in Q when B is swapped is 0.0000 in all four models, so Q's gap is coordinates.

### 2. Where the coordinates lose

28 perturbed starts, 46,541 residues; Q parts are atom-weighted, Celeris minus Phenix.

| Set | Backbone Q | Side chain Q | Cα rms Celeris / Phenix |
|---|---|---|---|
| All | +0.0008 | -0.0092 | 0.675 / 0.629 |
| 1.8 - 2.5 Å | -0.0123 | -0.0196 | 0.394 / 0.233 |
| 2.5 - 3.2 Å | +0.0081 | -0.0077 | 0.554 / 0.599 |
| 3.2 - 4.0 Å | +0.0005 | -0.0084 | 0.650 / 0.580 |
| 4.0 - 4.5 Å | +0.0028 | -0.0060 | 0.842 / 0.787 |
| Helix | +0.0038 | -0.0080 | 0.662 / 0.612 |
| Strand | -0.0016 | -0.0102 | 0.655 / 0.612 |
| Other | -0.0008 | -0.0099 | 0.741 / 0.698 |

There is no secondary-structure preference. The side chain loss grows with B (-0.0055, -0.0067, -0.0095, -0.0157 by quartile). The Cα gap is uneven: the worst 5 % of residues hold 87 % of the squared gap, and the worst 1 % hold 30 %.

Settings on perturbed starts (base = 100 iterations per level):

| Case | Settings | Cα | CC_mask | Q | Clash | Bond | Angle | MolProbity | s |
|---|---|---|---|---|---|---|---|---|---|
| Aldolase | Phenix | 0.439 | 0.8739 | 0.621 | 6.08 | 0.0057 | 0.85 | 1.77 | |
| | base | 0.618 | 0.8623 | 0.573 | 2.09 | 0.0042 | 0.97 | 0.98 | 86 |
| | 300 iterations | 0.381 | 0.8798 | 0.616 | 2.37 | 0.0051 | 1.01 | 1.02 | 75 |
| | 1000 iterations | 0.286 | 0.8811 | 0.624 | 2.66 | 0.0052 | 1.00 | 1.05 | 180 |
| | 5 macro-cycles at full resolution | 0.512 | 0.8744 | 0.598 | 2.42 | 0.0051 | 1.01 | 1.02 | 68 |
| | 300 iterations, weight x 2 | 0.317 | 0.8867 | 0.630 | 2.71 | 0.0090 | 1.17 | 1.06 | |
| | no angle / bond target to speak of (bond 0.019, angle 2) | 0.316 | 0.8910 | 0.634 | | 0.0156 | 1.42 | | |
| HCN1 | Phenix | 0.544 | 0.8184 | 0.463 | 10.52 | 0.0039 | 0.82 | 2.05 | |
| | base | 0.499 | 0.8339 | 0.465 | 3.03 | 0.0077 | 0.97 | 1.23 | 49 |
| | 300 iterations | 0.418 | 0.8384 | 0.472 | 3.57 | 0.0079 | 0.98 | 1.27 | 65 |
| | 300 iterations, weight x 2 | 0.420 | 0.8473 | 0.486 | 6.09 | 0.0148 | 1.31 | 1.41 | |
| TRPV1 | Phenix | 0.852 | 0.7921 | 0.321 | 18.12 | 0.0049 | 1.05 | 2.58 | |
| | base | 0.857 | 0.7357 | 0.305 | 4.46 | 0.0059 | 1.00 | 1.34 | 53 |
| | 300 iterations | 0.840 | 0.7471 | 0.315 | 5.41 | 0.0058 | 0.98 | 1.38 | 62 |
| | 300 iterations, weight x 2 | 0.868 | 0.7651 | 0.338 | 10.59 | 0.0141 | 1.43 | 1.67 | |
| β-galactosidase A | Phenix | 0.146 | 0.9332 | 0.706 | 5.00 | 0.0046 | 0.78 | 1.44 | |
| | base | 0.324 | 0.9039 | 0.681 | 1.75 | 0.0047 | 1.07 | 1.08 | 44 |
| | 300 iterations | 0.209 | 0.9130 | 0.695 | 2.06 | 0.0057 | 1.10 | 1.13 | 68 |
| | 1000 iterations | 0.194 | 0.9127 | 0.697 | | 0.0057 | 1.09 | | 143 |
| | 300 iterations, weight x 2 | 0.177 | 0.9188 | 0.704 | 2.13 | 0.0099 | 1.25 | 1.10 | |
| | no angle / bond target to speak of | 0.182 | 0.9217 | 0.708 | | 0.0168 | 1.48 | | |

- **0.18 Å on β-galactosidase:** both routes reach it, looser geometry (0.182 Å, bonds 0.0168) and more iterations at tight geometry (0.194 Å with 1000, bonds 0.0057). The cascade is not the cause: without it β-galactosidase reads 0.747 Å, or 0.452 Å with 300 iterations. Convergence, not tight geometry, is the larger part of the gap.
- **Macro-cycles:** no sign of an advantage from the shape itself, but the budgets differ. 5 cycles at full resolution (500 iterations in all) give aldolase 0.512 Å, β-galactosidase 0.230 Å; the cascade plus 3 cycles (600) 0.455 / 0.221 Å; 300 per level (900) 0.381 / 0.209 Å; base (300) 0.618 / 0.324 Å.
- **Weight trials:** the last level's 130 trials stopped on the angle limit 93 times, top of the grid 18, bonds 12, nothing 7, and Rama, clash or rotamer 0. Bonds end at about 0.006 because angles reach 1.0 first. Removing the Rama / clash / rotamer limits gives identical results (β-galactosidase 0.324, HCN1 0.499, TRPV1 0.857, aldolase 0.613 Å). So the Rama and clash limits are not why it stops short.

**300 iterations are not free.** From deposited starts Q and CC_mask stay level (aldolase 0.624 to 0.626, 0.8837 to 0.8833; HCN1 0.473 to 0.474, 0.8388 to 0.8398) and the model drifts further from the deposited one (aldolase 0.135 to 0.168 Å; HCN1 0.240 to 0.333 Å). On ground truth, good side chains kept fall from 89.6 % to 87.0 % (lower in 9 of 10 entries), real outliers kept from 13 to 8 of 26, and turned rotamers restored from 36 % to 31 %. The cause of that loss was not traced.

**What is left after convergence:** β-galactosidase is the clear case. Phenix reaches CC_mask 0.9332 at bonds 0.0046 and Cα 0.146 Å; Celeris's best at any tried setting is 0.9217 at bonds 0.0168. Nothing tried explains that. TRPV1's remaining CC_mask gap (0.7471 vs 0.7921) is also unexplained: weight x 2 gains 0.018 at clash 10.59 (Phenix 18.12), while Q passes Phenix (0.338 vs 0.321), so B may matter there. It is a tuning case and was not in the 2x2.

### 3. What keeps the Ramachandran outliers

219 outlier sites in the 36 deposited-start models (general 131, Ile / Val 38, Gly 30, trans-Pro 18, pre-Pro 2).

- **No peptide flip step is the largest keeper.** Flipping the peptide fixes 183 of 219 sites, 144 of them without density loss (> 0.05 z). Nothing checks that those flips are correct.
- **Rama weight 4 comes second, and raising it is costly.** Continued refinement at 4 frees 1 of 219. x 4 frees 15 with 13 new outliers; x 16 frees 59 with 14 new. On tuning, weight 32 cuts HCN1's outliers from 0.42 to 0 % but takes CC_mask 0.834 to 0.768 and Cα 0.50 to 0.91 Å.
- **Surface shape is not a barrier.** The nearest allowed region is a median 7.6° away (90th percentile 19.9), the barrier on the straight path is median 0 (> 0.5 at 21 sites), and the available drop is only median 0.16. The term has force at all but one site (median 54).
- **Geometry holds them, not the map.** The Rama force is opposed by angles at 72 sites, planes 48, Cβ 34, nonbonded 25, torsions 21, bonds 14, the map 5.

These counts used Ramachandran contours other than the Top8000 percentile tables that ModelValidate classifies on and RefineModel restrains with. On ground truth, peptides flipped on purpose came back 0 of 193 (Celeris) and 0 of 192 (Phenix), so a flip step needs its own test of correctness.

### 4. Rotamer restoration: 36 % vs 65 %

40 turned residues per entry on 10 ground-truth entries at 3.2 Å; 380 of 400 have a trace from the base run (36 % restored here, 34 % in the benchmark's scoring).

| Fate | Residues |
|---|---|
| Restored by the search / later / already there | 118 / 22 / 1 |
| Lost: a wrong rotamer scored best, no move | 115 |
| Lost: search moved to a wrong rotamer | 54 |
| Lost: true rotamer best, gain under the margin (median 0.057, margin 0.25) | 59 |
| Lost: chosen, then moved away afterwards | 11 |

Of the 169 where the true rotamer was not best, 147 had a wrong rotamer ahead on map score alone, and 22 lost on clash or frequency. Less blur corrects 5 of those 147. True rotamer ranked first: map score at the search's blur 176 of 380 (46 %), sharper (0.6 r) 179, final score 193, and the original high-resolution map 208 (55 %).

So in order: **scoring** (71 % of losses), **margin** (25 %), **order** (5 %). The last blur level hardly matters. Even the unfiltered map picks the truth only 55 % of the time, which suggests (inferred, not tested) that scoring unrelaxed library rotamers against unmoved neighbours is the limit.

| Settings (one change) | Turned restored | Real kept of 26 | Controls kept |
|---|---|---|---|
| Base | 146 / 400 (36 %) | 13 | 89.6 % |
| Margin 0 | 184 (46 %) | 12 | 88.7 % |
| Margin 0.1 | 167 (42 %) | 13 | 89.2 % |
| Sharper map (0.6 r) | 158 (40 %) | 12 | 89.5 % |
| Margin 0, sharper | 188 (47 %) | 12 | 88.7 % |
| Search after the last L-BFGS | 146 (36 %) | 13 | 89.8 % |
| No frequency term | 146 (36 %) | 12 | 89.2 % |
| Margin 0, no frequency term | 178 (44 %) | 12 | 85.2 % |
| Clash weight 1 | 145 (36 %) | 12 | 89.7 % |
| Slack 0 | 138 (34 %) | 16 | 89.6 % |
| 300 iterations | 124 (31 %) | 8 | 87.0 % |
| 300 iterations, slack 0, margin 0.1 | 133 (33 %) | 11 | 86.6 % |
| Phenix | 258 / 399 (65 %) | 14 | 93.2 % |

No setting reaches 65 %. The controls may matter more than the restoration: Phenix keeps 3.6 points more of the good side chains, about 265 of 7,358 residues, against about 115 of the 400 turned ones. Which step of Celeris moves them was not traced.

300 iterations with margin 0 (one entry, 8ZAJ, did not run): 126 of 360 against 127 base, 104 with 300 iterations alone and 161 with margin 0 alone on the same nine entries.

Of the options measured here, only the peptide-flip step became a default, with a density-gain test ("The current defaults: CDL, peptide flips, B bound and last-level blur" below).

## Held-out checks

None of these pairs was used to tune RefineModel. They are EMDB / PDB pairs released 2019 - 2025 with 4,000 - 12,000
deposited atoms, at 2.4 - 3.9 Å. Each was refined with the defaults, from the deposited model ("dep") and from that
model after a smooth 1.0 Å rms perturbation plus 0.15 Å noise per atom ("p1"). The runs were on one GPU.
The scores are those of Celeris's model report (CC_mask, Q, Rama-Z, CaBLAM, Top8000 rotamers, heavy-atom clash score). On
top of those, two statistics no restraint is built from:
- omega: the rms of |ω| − 180° over trans peptides, and the share more than 15° off;
- the Cα virtual angle Cα(i−1) Cα(i) Cα(i+1): the share outside 82 - 148°.

### Ramachandran weight K

The Rama term is −K ln(percentile) (restraints.RAMA_K, default 1.2). "off" sets the term's weight to 0. Eight pairs:
6NSK, 6WTI, 7TD0, 7XFI, 9B2Z, 9BI6, 9ITB, 9J51.

| Start | Metric | Deposited | K 0.6 | K 1.2 | K 1.6 | off |
|---|---|---|---|---|---|---|
| dep | CC_mask | 0.731 | 0.797 | 0.796 | 0.795 | 0.793 |
| dep | Q | 0.558 | 0.561 | 0.559 | 0.557 | 0.557 |
| dep | Rama-Z (whole) | −1.63 | −1.78 | +1.07 | +2.38 | −5.20 |
| dep | Rama favoured / outliers % | 96.1 / 0.06 | 97.5 / 0.19 | 98.7 / 0.08 | 98.9 / 0.03 | 93.7 / 0.51 |
| dep | CaBLAM outliers % | 1.77 | 1.69 | 1.38 | 1.24 | 2.37 |
| dep | ω rms (°) / share > 15° (%) | 4.88 / 1.00 | 4.50 / 0.32 | 4.56 / 0.52 | 4.57 / 0.60 | 3.86 / 0.11 |
| dep | Cα angle outside 82 - 148° (%) | 0.15 | 0.47 | 0.52 | 0.56 | 0.18 |
| dep | rotamer outliers % / clash score | 2.16 / 5.76 | 0.78 / 0.08 | 0.92 / 0.05 | 0.84 / 0.04 | 0.40 / 0.01 |
| p1 | CC_mask | 0.731 | 0.794 | 0.793 | 0.792 | 0.773 |
| p1 | Q | 0.558 | 0.556 | 0.554 | 0.553 | 0.535 |
| p1 | Rama-Z (whole) | −1.63 | −1.61 | +1.37 | +2.45 | −7.25 |
| p1 | Rama favoured / outliers % | 96.1 / 0.06 | 97.6 / 0.12 | 98.7 / 0.05 | 99.1 / 0.03 | 91.4 / 0.95 |
| p1 | CaBLAM outliers % | 1.77 | 1.61 | 1.31 | 1.22 | 3.16 |
| p1 | ω rms (°) / share > 15° (%) | 4.88 / 1.00 | 4.37 / 0.34 | 4.50 / 0.45 | 4.60 / 0.55 | 3.99 / 0.20 |
| p1 | Cα angle outside 82 - 148° (%) | 0.15 | 0.41 | 0.53 | 0.56 | 0.35 |
| p1 | rotamer outliers % / clash score | 2.16 / 5.76 | 0.76 / 0.04 | 0.72 / 0.07 | 0.74 / 0.09 | 0.82 / 0.07 |

Per pair, against K 1.2:
- K 0.6: CC_mask +0.001 (better on 6 / 7 of 8 pairs), Rama-Z −2.9 / −3.0 lower on 8 of 8.
- K 1.6: CC_mask −0.002 / −0.000, Rama-Z +1.3 / +1.1.
- off: CC_mask −0.004 / −0.020, Rama-Z −6.3 / −8.6.

Celeris's Rama-Z reads about 1.25 times Phenix's (modelgeom.rama_z), so K 1.2's +1.1 / +1.4 is about +0.9 / +1.1 on
Phenix's scale.

What the scan shows:
- K 1.2 leaves Rama-Z inside |Z| < 2 on the side of too regular. K 0.6 matches the deposited models' Rama-Z, but it
  has 2 - 3 times the Rama outliers and more CaBLAM outliers for +0.001 in CC_mask. K 1.6 goes past +2.
- Without the term, the map pulls residues into sparse regions (Rama-Z −5 to −7), and from a perturbed start it also
  loses CC_mask (−0.020) and Q (−0.019).
- K 1.2 stays the default. The zero of Rama-Z lies between K 0.6 and 1.2, near 0.9, which was not run.
- Two side effects grow with K. Neither is restrained:
  - ω: the share more than 15° off rises from 0.11 % (off) to 0.60 % (K 1.6). It is still below the deposited
    models' 1.00 %.
  - Cα virtual angles: the share outside 82 - 148° rises from 0.18 % (off) to 0.56 %, against 0.15 % deposited. The
    Rama term moves φ / ψ more than the Cα trace allows on a few residues.

### Energy terms: library chi torsions, contact margins and the splat radius

Nine pairs: 6NSK, 6WTI, 7TD0, 7XFI, 8TPQ, 9UUQ, 6LPB, 6NR4, 8RD9 (2.4 - 4.3 Å). Each arm against the defaults, as
dep / p1 means:

| Arm | CC_mask | Q | Rotamer outliers % | Clash score | Angles rmsd (°) |
|---|---|---|---|---|---|
| Library chi torsions dropped (rotamer term alone) | −0.0003 / +0.0023 | +0.002 / +0.004 | +1.47 / +3.88 | +0.18 / −0.02 | −0.016 / +0.003 |
| NB_MARGIN 0 | −0.0086 / −0.0062 | −0.009 / −0.006 | +0.44 / +1.00 | −0.22 / −0.12 | +0.36 / +0.39 |
| NB_MARGIN 0.3 | +0.0070 / +0.0025 | +0.008 / +0.002 | +0.39 / −0.14 | +38.2 / +25.5 | −0.01 / −0.15 |
| NB_MARGIN_H 0.3 (pairs with an H) | +0.0038 / +0.0024 | +0.005 / +0.002 | +0.30 / +0.01 | +0.20 / +0.01 | −0.03 / −0.12 |
| NB_MARGIN_H 0 | −0.0098 / −0.0046 | −0.010 / −0.006 | +0.13 / +0.82 | −0.07 / +0.29 | +0.32 / +0.37 |
| SPLAT_SIGMAS 3 (radius from B) | −0.0002 / −0.0002 | 0.000 / −0.000 | −0.01 / −0.01 | −0.02 / 0.00 | 0.00 / 0.00 |

All defaults stay:
- Chi angles held by both the library torsion and the rotamer mixture give fewer rotamer outliers.
- A wider H margin gains a little CC_mask. Its cost in MolProbity's all-atom clashscore (which counts H) was not
  measured.
- The splat radius changes nothing. TRPV1 (3J5P in EMD-5778): CC_mask 0.7431 → 0.7432. Its gap to Phenix (0.789)
  is B_MAX (0.788 at B 1000, above).

## The current defaults: CDL, peptide flips, B bound and last-level blur

After the test run, four defaults of RefineModel jobs were set on the tuning cases (aldolase, HCN1, TRPV1,
β-galactosidase chain A; deposited and 1 Å perturbed starts) and the ten low-passed ground-truth maps (deposited,
perturbed and `flip` starts) only. The benchmark's 36 pairs were not read until they were fixed. Every number is scored
as in the benchmark: `phenix.molprobity`, `phenix.map_model_cc`, the Q-score and the Cα RMSD to the deposited model.
The job's other defaults with which the comparisons at the top of this page ran (restraint standard deviations equal to
the spread measured in X-ray structures at 1.0 Å or better, a weight-trial angle limit of 0.7°, per-atom B factors)
were set later and are not part of these runs.

| Setting | Test run | Job default | What it does |
|---|---|---|---|
| `cdl` | geostd: one target per backbone angle and bond | CDL v1.2 (Berkholz et al. 2009; Moriarty et al. 2014) | The seven backbone angles and five bonds of each of the 20 standard amino acids with φ and ψ take target and σ from its class (Gly, Pro, Ile / Val, other; before a Pro or not) and 10° φ / ψ bin, set once per L-BFGS call; no residue next to a cis peptide |
| `peptide_flips` | none | on | At the last blur level, after the rotamer search: each trans peptide next to a residue below the 2 % Ramachandran percentile is also tried turned 180° about CA(i) - CA(i+1); both are relaxed (residues i and i + 1 free, 30 iterations), and the turn is kept when the refinement energy prefers it and the two residues' density rises by at least 0.02 (z); none at maps coarser than 4 Å |
| `b_max` | 300 Å² | 999 Å² | The upper bound of the B factors; residues near it are counted and a job warns above 5 % |
| `final_blur` | 0.225 d | 0.15 d | The last blur level's Gaussian, as a fraction of the resolution |

The refinement function called by other jobs (FitModel's refine morph, StatePathway) keeps the test-run values unless
a job's settings pass these four. The numbers of "Tuning results", "Time" and "Benchmark rerun" below were measured
with a broader CDL rule (the CDL also given to residues next to cis peptides and to modified residues, its targets
updated within an L-BFGS call) and without the flip search's density-gain test; the ablation further down uses
the job's CDL rule and flip test. On the tuning set and ground truth the two rules gave numbers within 0.001 of each other, except
the flips. In this study the comparison with Phenix at these defaults is not like for like: RefineModel's
models ended at looser bonds and angles; the matched-geometry arm of the ablation is the like-for-like comparison.

### Why the weight stopped short, and what CDL changes

The weight trials stop at the 1.0° angle limit: the trial above the chosen weight broke it in most runs, and an
upward extension of the trial grid (three more trials, each 1.4x the last, while the largest one met every limit)
changed nothing on any tuning case (the last level's weight was the top of its grid in 6 of 37 runs).

Part of the strain is the target itself. The map term is the cross term of a least-squares fit of the map by the
model's density, without the model's density with itself, so each atom climbs its bonded neighbours' density. The
force of the map term along the bonds of the deposited models, as a share of the mean force at the atoms:

| Deposited model | Level | Plain target | Bonds compressed | With MapSelf | Bonds compressed |
|---|---|---|---|---|---|
| aldolase (2.6 Å) | 2d / d | -0.37 / -0.39 | 96 / 93 % | -0.013 / -0.013 | 51 / 50 % |
| β-galactosidase A (1.9 Å) | 2d / d | -0.39 / -0.39 | 97 / 94 % | -0.022 / -0.009 | 53 / 50 % |
| HCN1 (3.5 Å) | 2d / d | -0.20 / -0.31 | 90 / 90 % | +0.015 / -0.010 | 48 / 47 % |
| TRPV1 (3.3 Å) | 2d / d | -0.15 / -0.23 | 78 / 81 % | +0.005 / -0.011 | 46 / 45 % |
| 8P73 low-passed to 3.2 Å | 2d / d | -0.29 / -0.34 | 92 / 88 % | +0.002 / -0.011 | 49 / 49 % |

Negative: the map pulls the two atoms of a bond toward each other (the force difference along the bond, half of it,
over the mean force at the atoms; blur 0.225 d).

`MapSelf` adds the left-out term, with a kernel (four Gaussians, coefficients of either sign) fitted by least squares to
the map's force at the atoms; it removes the pull. On the tuning set it lowered rms bonds (0.0062 -> 0.0043 Å) and
the clash score (3.1 -> 1.2) but left CC_mask (+0.000) and Q (+0.001) where they were, and moved the deposited starts
further from the deposited models (Cα 0.31 -> 0.36 Å): the angles, not the bonds, bind. It stays off.

What does move the angle limit is the angle targets. On the protein test fragment the deposited model reads 1.07° rms
against geostd and 0.71° against the CDL. With CDL targets the trials take 2 - 3 times the weight (β-galactosidase deposited:
10 -> 28) at 0.85 - 0.89° against the CDL. MolProbity, which does not score against the CDL, then reads 1.22° and
bonds 0.009 Å (test-run defaults: 0.99°, 0.006 Å; Phenix 0.69 - 0.88°, 0.004 - 0.005 Å). Tighter trial limits with the CDL
(0.8°, 0.007 Å): on the ground truth CC_mask 0.890 -> 0.883 and Q 0.573 -> 0.563, real outliers kept 53 -> 46 %, flipped peptides restored 74 -> 64 %, for MolProbity angles 1.23 -> 1.13 - 1.18°: a loss of fit, so the limits stay at 1.0° and 0.010 Å.

### Tuning results

Means of the four tuning cases per start; ground truth: the ten low-passed maps, three starts each (30 runs). Kept:
chi within 30° of the high-resolution model; restored: the turned rotamer's chi, or psi(i) and phi(i + 1) of the
flipped peptide, back within 30°. "Good rotamers kept": favoured rotamers with side-chain Q >= 0.6 in the
high-resolution map, not turned on purpose. Baseline: the test-run defaults, measured again; they were already
ahead of the diagnosis's base above (aldolase perturbed start: Q 0.615 against 0.573, CC_mask 0.888 against 0.862),
so that section's sizes do not carry over.

| Metric | Baseline | CDL alone | All four | Phenix |
|---|---|---|---|---|
| CC_mask, deposited / perturbed | 0.856 / 0.854 | 0.860 / 0.859 | 0.871 / 0.869 | 0.858 / 0.854 |
| Q | 0.533 / 0.527 | 0.538 / 0.535 | 0.542 / 0.539 | 0.535 / 0.528 |
| Cα to deposited (Å) | 0.31 / 0.46 | 0.27 / 0.43 | 0.27 / 0.43 | 0.21 / 0.50 |
| MolProbity score | 1.20 / 1.16 | 1.30 / 1.32 | 1.25 / 1.30 | 1.74 / 1.96 |
| Clash score | 3.1 / 2.9 | 3.5 / 3.5 | 3.1 / 3.3 | 7.7 / 9.9 |
| Rotamer outliers (%) | 1.09 / 0.97 | 2.22 / 2.22 | 2.28 / 2.39 | 2.00 / 2.29 |
| Ramachandran outliers (%) | 0.04 / 0.07 | 0.04 / 0.06 | 0.04 / 0.08 | 0.01 / 0.06 |
| rms bonds (Å) / angles (°), MolProbity | 0.006 / 0.99 | 0.009 / 1.22 | 0.009 / 1.23 | 0.004 / 0.69 - 0.88 |
| Ground truth: CC_mask / Q | 0.881 / 0.559 | 0.888 / 0.568 | 0.890 / 0.573 | 0.882 / 0.571 |
| Ground truth: MolProbity / clash score | 1.14 / 2.6 | 1.23 / 2.8 | 1.09 / 2.3 | 1.69 / 7.4 |
| Real rotamer outliers kept | 32 / 78 (41 %) | 42 / 78 (54 %) | 41 / 78 (53 %) | 39 / 78 (50 %) |
| Good rotamers kept | 87.2 % | 89.0 % | 89.2 % | 89.3 % |
| Good backbones kept | 98.6 % | 99.0 % | 99.1 % | 99.4 % |
| Turned rotamers restored | 99 / 400 (25 %) | 108 / 400 (27 %) | 119 / 400 (30 %) | 258 / 399 (65 %) |
| Flipped peptides restored | 1 / 193 | 0 / 193 | 142 / 193 (74 %) | 0 / 192 |

The ground-truth counts sum the three starts (the real outliers and good rotamers and backbones are counted in each);
Phenix's are those of section (b), the same starts and maps.

- `b_max` 999 alone: TRPV1 CC_mask 0.760 -> 0.803 (deposited) and 0.759 -> 0.803 (perturbed), Phenix 0.789 / 0.792;
  the other tuning cases within 0.0005.
- Final blur 0.15 alone: Q +0.003 / +0.004, ground-truth Q +0.002.
- Flips alone: flipped peptides restored 1 -> 105 of 193; on every deposited and perturbed start, tuning and ground
  truth, no peptide was turned.

Rotamer restoration stays the largest gap: turned rotamers come back in about 30 % of runs (Phenix 65 %).

### Time

Wall time of the benchmark rerun (full-map runs, deposited and perturbed starts): one GPU (RTX A5000 36 runs, RTX
4500 Ada 31, RTX PRO 4500 Blackwell 5) and 4 cores per run; Phenix 8 cores. The test run used a
different mix (RTX PRO 4500 Blackwell 45 runs, RTX 4500 Ada 27), so the two Celeris columns are not a controlled
comparison.

| Bin | RefineModel, rerun: median / max (s) | RefineModel, test run | Phenix |
|---|---|---|---|
| 1.8-2.5 Å | 63 / 108 | 35 / 64 | 542 / 829 |
| 2.5-3.2 Å | 75 / 189 | 38 / 48 | 578 / 718 |
| 3.2-4.0 Å | 64 / 192 | 36 / 43 | 293 / 456 |
| 4.0-4.5 Å | 112 / 470 | 39 / 49 | 404 / 709 |
| All | 69 / 470 | 37 / 64 | 403 / 829 |

The added time is mostly the flip search's shells on the CPU, a few hundred milliseconds per candidate peptide;
8YBY (4.4 Å, 28,024 atoms, 372 - 392 candidates) is the slowest at 464 - 470 s. Shell scoring uses 2 CPU threads
(`SHELL_THREADS`).

### Benchmark rerun

With the four later defaults on the 36 pairs, as in the test run (these defaults were set after the test run, partly
from this set, so the rerun is a development result): 100 runs, all finished
(4 stopped because their GPU was held by another process and were run again unchanged). Phenix's models and the test run's were scored
again with this scorer; the test run's numbers came back as published above. Medians over the 58 full-map runs both
programs finished; Celeris / Phenix, with the number of runs Celeris is better / worse:

| Set | CC_mask | Q | Cα (Å) | MolProbity | Clash | Rotamer out (%) | Rama out (%) | Bonds (Å) / angles (°) |
|---|---|---|---|---|---|---|---|---|
| All, rerun | 0.837 / 0.790 (46 / 12) | 0.449 / 0.437 (41 / 16) | 0.35 / 0.28 (18 / 38) | 1.42 / 2.02 (53 / 4) | 4.0 / 9.0 (56 / 2) | 1.29 / 1.80 (39 / 17) | 0.09 / 0.00 (4 / 30) | 0.0083 / 1.25 vs 0.0040 / 0.80 |
| All, test run | 0.802 / 0.790 (34 / 22) | 0.430 / 0.437 (15 / 43) | 0.36 / 0.28 (12 / 45) | 1.29 / 2.02 (57 / 1) | 3.8 / 9.0 (57 / 1) | 0.26 / 1.80 (44 / 12) | 0.21 / 0.00 (1 / 43) | 0.0066 / 1.12 |
| Deposited starts | 0.838 / 0.798 (22 / 7) | 0.451 / 0.439 (21 / 7) | 0.28 / 0.21 (3 / 25) | 1.49 / 1.84 (25 / 3) | 4.3 / 8.0 (28 / 1) | 1.29 / 1.75 (19 / 9) | 0.11 / 0.00 | |
| Perturbed starts | 0.833 / 0.788 (24 / 5) | 0.439 / 0.429 (20 / 9) | 0.50 / 0.54 (15 / 13) | 1.36 / 2.10 (28 / 1) | 3.9 / 10.2 (28 / 1) | 1.30 / 1.88 (20 / 8) | 0.08 / 0.03 | |

By bin, rerun (test run in brackets), Celeris / Phenix:

| Bin | Runs | CC_mask | Q | Cα (Å) | MolProbity | Clash | Rotamer out (%) |
|---|---|---|---|---|---|---|---|
| 1.8-2.5 Å | 14 | 0.868 / 0.874, 99.5 % (97.8 %) | 0.671 / 0.696, 99.1 % (96.0 %) | 0.21 / 0.21 (0.29) | 0.88 / 1.58 (1.09) | 1.0 / 5.0 | 0.38 / 1.73 (0.15) |
| 2.5-3.2 Å | 11 | 0.835 / 0.788, 105.7 % (102.0 %) | 0.525 / 0.506, 102.5 % (98.0 %) | 0.33 / 0.23 (0.27) | 1.35 / 1.95 (1.28) | 3.6 / 7.5 | 1.30 / 2.31 (0.56) |
| 3.2-4.0 Å | 17 | 0.850 / 0.808, 105.1 % (101.2 %) | 0.439 / 0.420, 103.0 % (98.6 %) | 0.36 / 0.33 (0.43) | 1.58 / 2.22 (1.35) | 5.7 / 10.2 | 1.88 / 2.79 (0.21) |
| 4.0-4.5 Å | 16 | 0.779 / 0.731, 110.2 % (106.2 %) | 0.275 / 0.263, 103.6 % (101.1 %) | 0.65 / 0.49 (0.60) | 1.61 / 1.97 (1.50) | 7.6 / 14.2 | 1.61 / 0.03 (0.27) |

Against the test run on all 72 full-map runs: CC_mask higher in 72 of 72 (median 0.839 against 0.806), Q in 67
(0.521 against 0.493), Ramachandran outliers 0.08 against 0.21 %; rotamer outliers 1.21 against 0.20 %, MolProbity
score 1.35 against 1.29, clash score 3.9 against 3.7.

Half-map runs (refined against half 1, scored against half 2, 26 with Phenix's): FSC to the unused half 0.673
against Phenix's 0.644, higher in 22 of 26 (test run: 0.664, 20 of 26). Work minus free 0.030 against Phenix's
0.020, smaller in 5 of 26 (test run 0.017, smaller in 19): the larger weight fits more of half 1's noise as well
as more of its signal; the unused half still fits better than in the test run.

Read together:
- Map fit is at or above Phenix in every bin but 1.8-2.5 Å, where CC_mask is 99.5 % and Q 99.1 % of Phenix's
  (test run: 97.8 % and 96.0 %); on the ground truth CC_mask, Q, real rotamer outliers kept are above Phenix's and good
  rotamers kept level (89.2 against 89.3 %).
- Geometry stays ahead of Phenix by MolProbity's score (1.42 against 2.02, better in 53 of 58) and clash score (4.0
  against 9.0, 56 of 58), and Ramachandran favoured (97.7 against 95.6 %), but by less than in the test run: rotamer outliers
  rose from 0.26 to 1.29 % (Phenix 1.80; at 4.0 - 4.5 Å 1.61 against Phenix's 0.03 %), Ramachandran outliers are
  lower than in the test run but still above Phenix's 0.00 %, and rms bonds / angles as MolProbity reads them are 0.0083 Å /
  1.25° against Phenix's 0.0040 Å / 0.80°.
- Cα to the deposited models: closer than in the test run on deposited and perturbed starts, still further than Phenix's from
  the deposited starts (0.28 against 0.21 Å), closer from the perturbed ones (0.50 against 0.54 Å).
- Phenix's failures are those listed above (16 of 100 runs): the paired numbers leave those entries out.

## Ablation on the half-map runs

With the job's CDL rule and flip test, the comparison was run on the half-map runs, where a model is refined against half 1
and scored against half 2.

The 28 benchmark entries with half maps were refined against half 1 from two starts: the deposited model ("deposited";
it was refined against the full map, so half 2 is not entirely unseen) and the deposited model perturbed by 1 Å
("perturbed"). Scored against half 2: FSC to the unused half in the model mask ("free FSC") and work minus free (FSC to
half 1 minus FSC to half 2). Arms, all with the job's CDL rule and flip test:

- **New**: the four later defaults (CDL, flips, B bound 999 Å², last blur 0.15 d), with the other settings of this study;
- **Old**: the test run's defaults (no CDL, no flips, 300 Å², 0.225 d);
- **No CDL**, **No flips**, **B 300**, **Blur 0.225**: New with one change switched off;
- **Matched**: New with the weight trials' limits at 0.004 Å / 0.8° measured against geostd (`TRIAL_GEOSTD`), to come
  near Phenix's geometry;
- **CV weight**: New with the weight trial chosen by its fit to half 2 instead of the largest weight that meets the
  limits (`refine_model(free_map=)`);
- **Phenix**: phenix.real_space_refine 1.21.2 at its defaults against half 1, 8 CPU cores (Celeris: one GPU, 4 cores).

Medians over the runs every arm in a table finished, then the paired mean difference to New and the number of runs
better / worse than New. Phenix finished 20 of the 28 perturbed runs, so the perturbed table has 15 cases (the
one-change rows 13); deposited 21. Bonds and angles as MolProbity reads them (against geostd).

Perturbed starts, 15 cases (No flips, B 300, Blur 0.225: 13):

| Arm | Free FSC | Work - free | Q | CC_mask | MolProbity | Rotamer out (%) | Bonds (Å) / angles (°) | Cα to deposited (Å) | Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| New | 0.672 | 0.030 | 0.493 | 0.822 | 1.63 | 1.38 | 0.0083 / 1.26 | 0.51 | 84 |
| Old | 0.663, -0.008 (1 / 14) | 0.025 | 0.489, -0.011 | 0.799, -0.010 | 1.27 | 0.45 | 0.0053 / 0.99 | 0.53 | 42 |
| No CDL | 0.662, -0.009 (0 / 14) | 0.025 | 0.482, -0.013 | 0.810, -0.010 | 1.23 | 0.42 | 0.0054 / 0.99 | 0.57 | 79 |
| No flips | 0.672, +0.000 (5 / 2) | 0.030 | 0.493, +0.000 | 0.822, +0.000 | 1.62 | 1.38 | 0.0083 / 1.26 | 0.51 | 48 |
| B 300 | 0.672, -0.001 (5 / 5) | 0.030 | 0.493, -0.000 | 0.809, -0.003 (8 / 4) | 1.62 | 1.38 | 0.0083 / 1.25 | 0.51 | 84 |
| Blur 0.225 | 0.668, +0.001 (7 / 5) | 0.028 | 0.493, +0.000 | 0.822, +0.000 | 1.70 | 1.38 | 0.0084 / 1.22 | 0.50 | 69 |
| Matched | 0.650, -0.025 (0 / 15) | 0.021 | 0.456, -0.031 | 0.791, -0.025 | 1.16 | 0.29 | 0.0041 / 1.06 | 0.65 | 84 |
| CV weight | 0.672, -0.000 (2 / 8) | 0.030 | 0.493, +0.000 | 0.822, -0.000 | 1.65 | 1.35 | 0.0084 / 1.25 | 0.51 | 81 |
| Phenix | 0.617, -0.062 (2 / 13) | 0.026 | 0.441, -0.022 | 0.721, -0.086 | 2.25 | 2.55 | 0.0038 / 0.89 | 0.66 | 413 |

Deposited starts, 21 cases:

| Arm | Free FSC | Work - free | Q | CC_mask | MolProbity | Rotamer out (%) | Bonds (Å) / angles (°) | Cα to deposited (Å) | Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| New | 0.673 | 0.030 | 0.479 | 0.820 | 1.35 | 1.47 | 0.0083 / 1.22 | 0.34 | 95 |
| Old | 0.663, -0.005 (5 / 16) | 0.024 | 0.463, -0.009 | 0.818, -0.007 | 1.25 | 0.67 | 0.0055 / 0.99 | 0.35 | 40 |
| No CDL | 0.660, -0.007 (1 / 20) | 0.026 | 0.463, -0.009 | 0.816, -0.006 | 1.17 | 0.50 | 0.0052 / 0.99 | 0.36 | 74 |
| Matched | 0.666, -0.008 (2 / 19) | 0.019 | 0.455, -0.012 | 0.809, -0.010 | 1.08 | 0.32 | 0.0042 / 1.05 | 0.25 | 80 |
| CV weight | 0.673, -0.000 (5 / 9) | 0.030 | 0.478, -0.000 | 0.822, -0.000 | 1.42 | 1.47 | 0.0083 / 1.25 | 0.34 | 80 |
| Phenix | 0.654, -0.047 (2 / 19) | 0.021 | 0.464, -0.010 | 0.735, -0.075 | 2.02 | 1.86 | 0.0034 / 0.72 | 0.25 | 428 |

Phenix's paired mean free FSC is pulled down by single entries (8XVM 0.29 among them): read the medians and the
counts. The matched arm against Phenix directly, on the runs both finished: perturbed (18) free FSC 0.650 against
0.628, Celeris higher in 12; Q 0.467 against 0.480, Phenix's higher in 12; CC_mask 0.790 against 0.725, Celeris higher in 17;
MolProbity score 1.15 against 2.19, Celeris lower in 18. Deposited (22): free FSC 0.662 against 0.644, Celeris higher in 17;
Q 0.434 against 0.437, Phenix's higher in 13; CC_mask 0.808 against 0.734; MolProbity 1.08 against 2.02.

What the ablation shows:

- **The gain on the unused half is the CDL's, and it is small.** New against Old: free FSC +0.008 (perturbed, higher
  in 14 of 15) and +0.005 (deposited, 16 of 21); without the CDL the other three changes are where Old is. The flips,
  the B bound and the blur each move the free FSC by 0.001 or less: not measurable on these 13 cases. The flip search
  costs time (median 84 s with it, 48 s without).
- **Part of the CDL's in-sample gain is fitted noise.** Work minus free grows by 0.005 - 0.006 (0.024 - 0.025 ->
  0.030), and Q and CC_mask rise by 0.01 - 0.02, more than the free FSC.
- **It costs geometry as MolProbity reads it.** Angles 0.99 -> 1.22 - 1.26°, bonds 0.0053 -> 0.0083 Å, rotamer
  outliers 0.5 -> 1.4 %, MolProbity score +0.1 - 0.4. The weight trials meet their limits against the CDL's targets,
  which MolProbity does not use.
- **The B bound moves CC_mask only.** B 999 against 300: CC_mask +0.003 (TRPV1 +0.04 in the tuning set), free FSC and Q
  unchanged. In the New runs a median 0.9 % of the residues sit at 90 % of the bound or above, and 10 of 56 runs have
  more than 5 % there (at most 43 %); the job counts them and warns above 5 %.
- **Choosing the weight by the free half changes nothing.** The free half ranks the trials as the largest weight that
  meets the limits does (free FSC within 0.0002), so the job does not use it.
- **Against Phenix, the comparison at the New arm's settings is not like for like.** There RefineModel is ahead on free FSC,
  Q and CC_mask, at bonds twice and angles 1.4 - 1.7 times Phenix's rms. At matched bonds (0.004 Å; angles still 1.05°
  against Phenix's 0.72 - 0.89°) it stays ahead on free FSC (+0.02 in the medians, most runs) and CC_mask, and clearly on
  MolProbity and clash score, while Phenix's Q is higher in most runs (medians 0.003 - 0.013 apart). Old, at 0.99°, was
  already ahead of Phenix on free FSC. Matched is the arm to compare with Phenix; its free FSC is 0.008 - 0.025 below New.

Flip margin (`FLIP_MIN_GAIN`), ten low-passed ground-truth maps, flip and deposited starts (20 runs): margins 0 / 0.02 /
0.05 restored 118 / 112 / 99 of the 193 peptides flipped on purpose and turned 3 / 3 / 3 peptides of the deposited
models. A larger margin lost flips and stopped none of the three, so the margin is 0.02. In the 56 New half-map runs 16
of 2,540 candidate peptides were flipped (12 runs coarser than 4 Å had no search).

The tuning set and ground truth with the job's CDL rule and flip test (margin 0.05, read as in "Tuning results"): tuning CC_mask
0.871 / 0.870, Q 0.542 / 0.540, MolProbity 1.24 / 1.30, rotamer outliers 2.0 / 2.4 %, angles 1.25°; ground truth CC_mask
0.890, Q 0.572, MolProbity 1.13, clash score 2.4, real rotamer outliers kept 42 of 78, good rotamers kept 89.0 %,
turned rotamers restored 125 of 400, flipped peptides restored 99 of 193 (112 at 0.02). These are within 0.001 of the
numbers with the broader CDL rule, except the flips.

The full-map rerun ("Benchmark rerun" above) was measured with the broader CDL rule and was not run again.

### Further details

A default job (side chains built, B fitted after the refinement) counts residues at the B bound from the B factors it
writes (`modelrefine.b_bound`). The editor's side-chain builder and its rotamer / backrub scoring take the job's CDL
targets, and a job saved from the editor keeps its parent's `cdl` and `b_max`. A flip candidate is relaxed against the
CDL bins of the unflipped peptide (the bins of the last L-BFGS call), which works against flips; re-binning each
candidate was not tried.

## Reproducing

The runs, the scoring and the tables come from `scripts/modelrefine_benchmark.py`; the draw is saved in
`tests/data/modelrefine_benchmark.json` (the database grows, so the same seed will not redraw the same list later).

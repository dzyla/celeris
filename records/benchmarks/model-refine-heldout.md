# RefineModel vs phenix.real_space_refine on held-out EMDB / PDB pairs (experiment C3)

Protocol fixed on 2026-11-17 before any entry was drawn or refined. Nothing in it is changed after results are seen; an
entry or run that cannot be done stays listed with its reason. Code and records:
`scripts/modelrefine_heldout.py` (draw, data, AlphaFold DB starts, Phenix runs, external scoring, analysis) together
with `scripts/modelrefine_benchmark.py` (start files, Celeris runs); record
`records/data/model-refine-heldout-2026-11-17.json`.

## Frozen code

- Celeris: the `celeris` package at commit `2397d412e8e2aecb1e2609449b3dcfe88eff49af` (2026-11-17), copied by
  `git archive` before the draw and used unchanged for every run. `scripts/modelrefine_heldout.py` is not in that
  commit. Its SHA-256 at the draw was `6f0b4e5e...3ef3684ae` (after the relation-test amendment below); the final one,
  recorded in the result file, is `d487e3ee...0707a14b`. Changes in between, none touching Celeris or a Phenix command:
  the `prep` wrapper (first conformer, Run notes), the symmetry-conflict retry of `map_correlations` and `rescore_cc`,
  fuller Phenix error messages, and the analysis printout (free metrics left out of set C).
- Only a pure input / output bug (a reader or writer that loses or corrupts data, like the map-axis bug of the earlier
  benchmark) may be fixed during the experiment. It is then recorded here and every Celeris run is repeated. Any other
  problem is a failure with its reason.

## Selection rule

- RCSB Search API on the day of the draw: `exptl.method` = ELECTRON MICROSCOPY, `em_experiment.reconstruction_method` =
  SINGLE PARTICLE, deposited atoms 2000 - 30000, initial release 2026-09-01 to 2026-11-17 (both included). Only 22
  entries in the 1.8-2.5 and 4.0-4.5 A bins were released after the earlier benchmark's draw (2026-11-02), too few for
  nine per bin after the filters, so the window starts at 2026-09-01. No entry in it was used to develop RefineModel:
  the earlier sets were drawn on or before 2026-11-02 and are excluded below in any case.
- Bins of `resolution_combined` as before: 1.8-2.5, 2.5-3.2, 3.2-4.0, 4.0-4.5 A (lower bound included, 4.5 included).
- Each bin's ids sorted, permuted by `numpy.random.default_rng(20261117 + bin index)`, taken in that order until the
  bin has 9 (36 entries).
- Passed over, with the reason recorded:
  - used before: the earlier benchmark's 36 entries, its ground-truth set (10) and the 2 ground-truth candidates it
    screened, the tuning and held-out cases (6CVM 6KFH 8S4U 5VY5 5U6O 3J5P 5K12 6VXX 7EZ0; 9B2Z 9BI6 9ITB 9J51), their
    maps and the maps of the Exemplar building evaluations (EMD-64329, EMD-82349); by id only, the 1,050 cryo-EM
    entries of the hydrogen / clash checks of 2026-11-16;
  - related to an entry used before or to an earlier pick of this draw: the same `pdbx_deposit_group`, the same
    primary citation (DOI, PubMed id, or title when neither is given), or a shared 95 % sequence-identity cluster
    together with a shared author;
  - the earlier rule: links other than exactly one EMDB map; several models; under 5 atoms per residue; a map box over
    400 px;
  - no half maps (all 36 must have them: every entry has half-map runs).
- Everything else is kept: proteins, nucleic acids, glycans, ligands, any symmetry. Distinct structures = entries; each
  entry is counted once however many runs it has.

**Amendment before any download or refinement (2026-11-17).** The first draw under this rule (kept as
`list_draw1_cluster_rule.json` with the run files) let two pairs from one study through, 9NT8 / 9NT9 and 9WCE / 9WCH:
entries released in recent weeks carry no 95 % cluster membership yet, and their citation is the unpublished entry
title. The relation test now also counts a shared UniProt accession (with a shared author) as the same protein, and the
draw was made again with the same seed. Nothing else changed; no data had been fetched.

## The list

Drawn 2026-11-17. Pool sizes (release window, atoms): 1.8-2.5: 114, 2.5-3.2: 569, 3.2-4.0: 429, 4.0-4.5: 46.
52 entries were passed over (18 traces under 5 atoms per residue, 12 boxes over 400 px, 9 used before, 4 without half
maps, 9 related to a used entry or an earlier pick); the list file records each with its reason. All 36 have half maps.

| Bin (A) | PDB | Map | Res (A) | Atoms | Box | Released | Also | Title |
|---|---|---|---|---|---|---|---|---|
| 1.8-2.5 | 9YCY | EMD-72791 | 2.2 | 8407 | 304x304x304 | 2026-09-23 | - | Neurotensin Receptor 1 (NTSR1) bound to Octotensin in complex with Gi3 |
| 1.8-2.5 | 45IP | EMD-83305 | 2.22 | 8085 | 280x280x280 | 2026-09-16 | ligands | Cryo-EM structure of the R323A mutant (ICD-ordered class) of the outwa |
| 1.8-2.5 | 38RH | EMD-79079 | 2.29 | 13786 | 255x226x172 | 2026-09-30 | ligands | Structure of the DAB1 Complex in State A |
| 1.8-2.5 | 10AL | EMD-75028 | 2.45 | 28485 | 360x360x360 | 2026-09-16 | ligands | indoleacetate decarboxylase with bound indole-3-acetate |
| 1.8-2.5 | 23VW | EMD-69299 | 2.39 | 6907 | 170x170x170 | 2026-09-02 | nucleic acid, ligands | Cryo-EM structure of the TfCas12m3-crRNA-tgDNA ternary complex |
| 1.8-2.5 | 9ZBC | EMD-73982 | 2.25 | 12914 | 153x187x141 | 2026-09-09 | - | Human GGPPS in the Open Hexamer Conformation |
| 1.8-2.5 | 9X3I | EMD-66500 | 2.1 | 11880 | 352x352x352 | 2026-10-28 | ligands | Human Short-chain acyl-CoA dehydrogenase with buCOA |
| 1.8-2.5 | 31AK | EMD-58198 | 2.18 | 9619 | 256x256x256 | 2026-10-07 | glycans, ligands | Structure of native human leukocyte myeloperoxidase |
| 1.8-2.5 | 9XHA | EMD-66871 | 2.39 | 6327 | 240x240x240 | 2026-11-04 | nucleic acid, ligands | Cryo-EM structure of unnatural-base aptamer AptD2 with DENV2 NS1 |
| 2.5-3.2 | 9XGX | EMD-66861 | 2.8 | 3246 | 320x320x320 | 2026-09-09 | ligands | Cryo-EM structure of SARS-CoV-2 receptor binding domain in complex wit |
| 2.5-3.2 | 9URL | EMD-64460 | 3.04 | 7834 | 256x256x256 | 2026-11-04 | ligands | Cryo-EM structure of SKF-83566 bound dopamine receptor DRD1-Gs signali |
| 2.5-3.2 | 9WTY | EMD-66227 | 3.11 | 4045 | 320x320x320 | 2026-09-23 | - | Structure of hOCTN1 in apo state |
| 2.5-3.2 | 10GG | EMD-75150 | 2.7 | 28981 | 400x400x400 | 2026-10-28 | ligands | The eukaryotic translation initiation factor 2B from Homo sapiens with |
| 2.5-3.2 | 44DN | EMD-82525 | 2.84 | 24720 | 320x320x320 | 2026-11-04 | - | Cryo-EM Structure of Dimeric EcCaspase Filament in Apo State |
| 2.5-3.2 | 24DM | EMD-69449 | 3.08 | 24625 | 350x350x350 | 2026-10-28 | ligands | Structural snapshots of F1-ATPase catalysis in drug resistant Acinetob |
| 2.5-3.2 | 9YYD | EMD-73630 | 2.8 | 8520 | 288x288x288 | 2026-09-02 | ligands | the structure of ERMA Mg2+ bound form |
| 2.5-3.2 | 32TO | EMD-59152 | 2.77 | 11388 | 256x256x256 | 2026-09-16 | nucleic acid, ligands | T. cruzi topoisomerase II alpha bound to dsDNA and the covalent inhibi |
| 2.5-3.2 | 35VK | EMD-77226 | 3.16 | 3096 | 360x360x360 | 2026-10-14 | ligands | cAMP-bound SthK monomer from symmetry expanded particles - POPA class  |
| 3.2-4.0 | 9WCE | EMD-65861 | 3.34 | 8561 | 320x320x320 | 2026-11-04 | glycans, ligands | Cryo-EM structure of hACE2 in complex with antibodies F9-26 and F9-8S |
| 3.2-4.0 | 9TL5 | EMD-56042 | 3.25 | 11717 | 256x256x256 | 2026-10-21 | ligands | cryo-EM structure of human Tryptophan 2,3-dioxygenase (TDO2) |
| 3.2-4.0 | 9TXK | EMD-56399 | 3.3 | 7056 | 168x168x168 | 2026-09-23 | glycans, ligands | Cryo-EM structure of active ITIH4N with 12A12 F(ab) |
| 3.2-4.0 | 9XSG | EMD-67181 | 3.4 | 7564 | 336x336x336 | 2026-09-09 | - | CryoEM structure of hGZMA-hGSDMB |
| 3.2-4.0 | 13DU | EMD-77011 | 3.3 | 8306 | 300x300x300 | 2026-10-07 | ligands | BRAF/CRAF/14-3-3 complex |
| 3.2-4.0 | 11IB | EMD-75709 | 3.33 | 17124 | 320x320x320 | 2026-09-02 | ligands | 2-APB bound human TRPV2, S651H/T654D/D655N |
| 3.2-4.0 | 9X32 | EMD-66491 | 3.31 | 7777 | 256x256x256 | 2026-10-28 | ligands | Cryo-EM structure of R. castenholzii ModBC with ATP-bound in the pre-c |
| 3.2-4.0 | 9X9K | EMD-66669 | 3.75 | 14840 | 256x256x256 | 2026-09-23 | ligands | Structure of the human aminopeptidase N (CD13) ectodomain |
| 3.2-4.0 | 26QI | EMD-80826 | 3.43 | 3130 | 256x256x256 | 2026-09-02 | ligands | Cryo-EM structure of human UGCG bound to Ibiglustat |
| 4.0-4.5 | 9T3H | EMD-55495 | 4.22 | 6076 | 320x320x320 | 2026-11-11 | nucleic acid | Cryo-EM structure of a human KEOPS sub-complex bound to tRNA |
| 4.0-4.5 | 27ZK | EMD-81562 | 4.0 | 15997 | 320x320x320 | 2026-10-28 | - | Atomic structure of the ASFV virus early transcription factor in ER st |
| 4.0-4.5 | 9RF3 | EMD-53939 | 4.0 | 11078 | 200x200x200 | 2026-09-09 | - | Structure of complement C3 in an extended conformation |
| 4.0-4.5 | 9YUC | EMD-73503 | 4.07 | 3879 | 190x190x190 | 2026-11-04 | - | 14-3-3 heterodimer bound to phosphorylated Pyrin linkers |
| 4.0-4.5 | 9NHX | EMD-49433 | 4.5 | 6732 | 320x320x320 | 2026-09-02 | - | The cryo-EM structure of the periplasmic chaperone Skp from Neisseria  |
| 4.0-4.5 | 9PB7 | EMD-71456 | 4.4 | 26523 | 384x384x384 | 2026-09-30 | nucleic acid, ligands | TFIIH of PIC-Med-SWI/SNF |
| 4.0-4.5 | 9V7X | EMD-64795 | 4.0 | 3994 | 220x220x220 | 2026-09-16 | nucleic acid | TypeIII toxin-antitoxin complex TenpIN |
| 4.0-4.5 | 23MM | EMD-69085 | 4.17 | 7091 | 360x360x360 | 2026-10-28 | - | Cryo-EM structure of E.coli BrxC in monomer state |
| 4.0-4.5 | 9TX4 | EMD-56387 | 4.2 | 5544 | 384x384x384 | 2026-10-07 | - | Mature MoMLV capsid hexamer 3-fold interface from capsid-like particle |

## Starts and runs

Five runs per entry and program, all at the entry's reported resolution:

| Case | Map refined against | Start | Independent of half map 2? |
|---|---|---|---|
| `<id>_dep` | full map | deposited model: first conformer, no hydrogens, every other atom (5-letter CCD residues left out for both programs, as before) | no (full map) |
| `<id>_p1.0` | full map | the deposited model perturbed as before: about 1 A smooth + 0.15 A per atom, seed 1 | no |
| `<id>_half1_dep` | half map 1 | deposited | no: the deposited model was refined against the full map, which holds half 2 |
| `<id>_half1_p1.0` | half map 1 | perturbed | no: its coordinates are the deposited ones plus noise |
| `<id>_half1_af` | half map 1 | AlphaFold DB models (below) | yes, except for each chain's rigid placement (6 parameters per chain) and the choice of which residues to keep, both taken from the deposited model |

AlphaFold DB start (`afstart`), fixed in advance: for each protein chain whose entity has exactly one UniProt
accession with an AlphaFold DB model (fragment F1, the current version at download), the model's residues aligned to
the deposited chain's modelled residues (one-letter sequences, `difflib` matching blocks), with the same residue name and
CA pLDDT >= 50, superposed on the deposited CAs (Kabsch; refitted on pairs within 3 A, up to 10 rounds, at least 20
pairs), renamed to the deposited chain id and residue numbers, B = 60 A^2, occupancy 1. Ligands, nucleic acids,
glycans, waters and chains without a model are left out (the same start for both programs). An entry gets this start
only if it covers at least 50 % of the deposited protein residues; otherwise its `half1_af` run is "not attempted" with
the coverage recorded.

## Programs

- Celeris: `scripts/modelrefine_benchmark.py ours` = `modelrefine.refine_model` with the RefineModel job's refinement
  defaults at the frozen commit (`cdl` on, `peptide_flips` on, `b_max` 999, `final_blur` 0.15, `rotamers` on, `adp` on,
  weight from the trials at 0.010 A / 1.0 deg, `disulfides` auto) and the job's `morph` default `auto` (passed with
  `--kw morph=auto`). Not included, as in the earlier benchmark: the job's side-chain building after refinement (it
  would change the atom set, which must match Phenix's for paired scores). One GPU per run (cluster nodes; each record
  names the card), 4 CPU cores.
- Phenix 2.1-6048 `phenix.real_space_refine` at its defaults with `resolution` = the entry's and `nproc=8`. Planned on a
  32-thread workstation (AMD Ryzen Threadripper PRO 9955WX); 32 of the completed runs were made there, the rest on the
  cluster's CPU nodes (Run notes). No restraint files are made for ligands: a run Phenix refuses is a failure with the
  reason from its log. (The earlier benchmark used Phenix 1.21.2-5419.)
- Limits: 2 h per Celeris run, 6 h per Phenix run; beyond that the run is a failure ("timeout"). Infrastructure
  failures (a busy Exclusive_Process GPU, a node lost) are run again unchanged and counted in the run notes.

## External scoring (the same for both programs' models)

All with Phenix 2.1-6048 (the workstation's install; most scoring ran on the cluster with a copy of it, Run notes); no
Celeris validator is used for any number in the comparison.

- `phenix.molprobity`: MolProbity score, clashscore, Ramachandran favoured / outliers, rotamer outliers, Rama-Z
  (whole), RMS bonds / angles. (CaBLAM was in the first version of this list; this command does not print it, so it was
  dropped on the first scoring test, before any refined model existed.)
- `phenix.map_correlations` (the successor of map_model_cc in 2.x): CC_mask (also CC_volume, CC_peaks, CC_box) against
  the full map, half 1 and half 2.
- Q-score: cctbx's implementation (`cctbx.maptbx.qscore.calc_qscore`, the code behind `mmtbx.development.qscore`) with the
  program's defaults (32 probes, shells 0.1 - 2.0 A in 20 steps, rtol 0.9), mean over non-hydrogen atoms. The program
  itself stops in its per-residue printout in this install (a pandas error after the scores are computed), so a
  10-line wrapper (`QSCORE_PY` in the script) calls the same function and averages the per-atom values. Against the
  full map; for half-map runs also against half 2 ("free Q").
- `phenix.mtriage <half map> <model> resolution=<d>`: FSC between the model map and each half map, masked
  (`fsc_model.masked.mtriage.log`); "FSC" = its mean over 1/(2d) <= s <= 1/d, the band of the earlier benchmark.
  Free FSC = against half 2, work FSC = against half 1, gap = work - free.
- Cα (P for nucleic acids) RMSD to the deposited model after sequence matching per chain (plain coordinates,
  `modelrefine_vs_phenix.ca_rmsd`).
- A model counts as scored when MolProbity and CC_mask (full map) both return numbers.

## Analysis fixed in advance

- Flow table per program: attempted -> completed (a model written) -> scored -> analysed (both programs scored on the
  same run), with every failure's reason.
- Paired difference per run, Celeris - Phenix, on the runs both programs completed and scored. Three sets:
  - A (primary): `half1_af`, the start independent of half 2;
  - B: `half1_dep` + `half1_p1.0`;
  - C: `dep` + `p1.0` (full map).
- Primary endpoint: free FSC on set A. Secondary: free FSC on B; free CC_mask and free Q on A and B; work - free FSC gap
  on A and B; CC_mask and Q against the full map on C; MolProbity score, clashscore, Ramachandran outliers and favoured,
  rotamer outliers on all three; Cα RMSD, RMS bonds / angles and Rama-Z reported without a direction;
  wall time.
- Statistic: the median of the paired differences, with a 95 % percentile bootstrap interval that resamples entries
  with replacement (10,000 resamples, `default_rng(20261117)`; all runs of a drawn entry go in together). Medians of
  each program and counts of runs better / worse are reported beside it. Per resolution bin: the same for free FSC,
  CC_mask, Q and MolProbity score (descriptive; 9 entries a bin).
- Reading: a difference is "detected" when its interval excludes 0, in favour of the program it points to; otherwise
  "no detectable difference". No other threshold, no subgroup chosen after the fact.

## Commands

Paths are placeholders: `<map>` the full map, `<half1>` / `<half2>` the half maps, `<model>` the model file scored,
`<start>` the start file, `<d>` the entry's reported resolution in A, `<case>` the run name.

Celeris (Python 3, torch, the frozen package on `PYTHONPATH`):
```
python scripts/modelrefine_benchmark.py prep --list <list.json> --data <data> --out <out>
python scripts/modelrefine_heldout.py afstart --list <list.json> --data <data> --out <out>
python scripts/modelrefine_benchmark.py ours --list <list.json> --data <data> --out <out> --kw morph=auto <case>
```
which calls, for each run (map = `<map>` or `<half1>`):
```
modelrefine.refine_model(<start>, <map array>, apix, <d>, origin, cdl=True, flips=True, b_max=999.0, final_blur=0.15, morph="auto")
```
with every other argument at its default (`rotamers=True`, `adp=True`, `iters=100`, `trial_iters=25`,
`targets` bond 0.010 A / angle 1.0 deg, `disulfides="auto"`).

Phenix 2.1-6048:
```
phenix.real_space_refine <start> <map or half1> resolution=<d> nproc=8 output.prefix=<case>
phenix.molprobity <model> keep_hydrogens=False outliers_only=True output.prefix=mp coot=False probe_dots=False
phenix.map_correlations <model> <map> resolution=<d>
phenix.map_correlations <model> <half1> resolution=<d>
phenix.map_correlations <model> <half2> resolution=<d>
phenix.map_correlations <model> <map or half> resolution=<d> ignore_symmetry_conflicts=True   # only after a symmetry-conflict stop
phenix.mtriage <half1> <model> resolution=<d>
phenix.mtriage <half2> <model> resolution=<d>
phenix.python qscore_cctbx.py <model> <map or half2> <out.json> 2
```
`qscore_cctbx.py` (written by `score`):
```
calc_qscore(mmm, selection=None, n_probes=32, rtol=0.9, shells=list(numpy.linspace(0.1, 2.0, 20)), nproc=2)
```
on the DataManager's map-model manager with hydrogens removed; Q = mean of `qscore_per_atom`.

## Results

Run 2026-11-17. 36 entries drawn, 176 planned runs per program (4 AlphaFold DB starts not attempted: coverage under
50 %). Celeris finished 176 of 176 after infrastructure retries; Phenix 162 of 176. Both were scored on 162 runs, from
35 distinct structures (9XHA has no paired run: Phenix refused all four of its starts and it has no AlphaFold DB start).
Per-run values, the AlphaFold DB start log and the bootstrap settings are in
`records/data/model-refine-heldout-2026-11-17.json`.

**Primary endpoint (set A, AlphaFold DB starts refined against half 1, scored against half 2):** free FSC 0.552 for
Celeris against 0.490 for Phenix, median paired difference +0.045 (95 % CI +0.022 to +0.072, 32 runs on 32 entries,
Celeris higher in 27, lower in 5): a detected difference in Celeris's favour. Free CC_mask (+0.036, CI +0.028 to +0.076)
and free Q (+0.029, CI +0.022 to +0.058) point the same way.

**From deposited and perturbed starts (set B, half 1):** free FSC +0.023 (CI +0.014 to +0.033, 64 runs on 34 entries,
51 higher / 13 lower), free CC_mask +0.016 (CI +0.006 to +0.025), free Q +0.013 (CI +0.009 to +0.020). **Full map
(set C):** CC_mask +0.032 (CI +0.016 to +0.042), Q +0.013 (CI +0.007 to +0.019), 66 runs on 34 entries.

**Geometry (external MolProbity):** MolProbity score lower for Celeris in every set (-0.53, -0.53, -0.51; CIs exclude
0), clashscore lower (-6.6, -5.3, -4.0), Ramachandran favoured higher (+0.8 to +2.0 %). Ramachandran outliers: medians
0.00 to 0.10 % for both, no detectable difference by the median, but Phenix has fewer in most runs where they differ
(Celeris worse in 11 / 29 / 33 runs against better in 4 / 1 / 1). Rotamer outliers: no detectable difference (-0.19 to
-0.31 %, each CI reaches 0). Bonds and angles are looser in Celeris's models (0.0083 - 0.0087 A / 1.21 - 1.25 deg against
0.0034 - 0.0040 A / 0.73 - 0.78 deg): the comparison is not at matched geometry.

**Overfitting:** the work - free FSC gap is larger for Celeris, +0.005 (set A, CI +0.003 to +0.011) and +0.006 (set B,
CI +0.003 to +0.009); its median gap is 0.030 against Phenix's 0.021. Celeris fits more of half 1 than Phenix does,
noise included, and still fits half 2 better.

**By resolution (descriptive, 7 - 18 runs a cell):** the free-FSC advantage is not detected at 1.8 - 2.5 A (set A
+0.014, CI -0.006 to +0.080; set B +0.009, CI -0.004 to +0.038), and the full-map CC_mask advantage is not detected
there either (+0.011, CI -0.005 to +0.036). From 2.5 A down it is detected in every free-FSC cell but set B at 4.0 -
4.5 A (+0.033, CI -0.002 to +0.078).

**Time:** median 62 s for Celeris (one GPU, 4 cores) against 462 s for Phenix (8 cores), on the paired runs. Different
hardware, Phenix partly on a loaded workstation: this is not a controlled speed comparison.

**Reading.** On 35 new structures with the defaults frozen, the models Celeris writes fit the half map neither program
saw better than Phenix's, from all three kinds of start, with better MolProbity and clash scores. Four qualifications
belong next to that sentence:
- Geometry is looser (about twice Phenix's rms bonds, 1.6 times its angles) and the work - free gap is larger. The
  earlier benchmark's matched-geometry arm kept a free-FSC advantage of about +0.02 at bonds 0.004 A; that arm was not
  run here.
- Part of set A's margin comes from five AlphaFold DB starts placed 6 - 21 A from the deposited model (9WTY, 9TXK,
  11IB, 27ZK, 9RF3), where Celeris's `morph` stage (on by default in the RefineModel job) moves domains and Phenix's
  defaults (no morphing) do not: free FSC 0.29 - 0.63 against 0.10 - 0.38. On the 24 AlphaFold DB runs whose start is
  within 3 A, the median difference is +0.030 (a post-hoc subset, reported for reading only).
- At 1.8 - 2.5 A no advantage is detected; the earlier benchmark found Phenix ahead in that bin.
- Phenix refused 14 runs on 7 entries (8 for ligands without restraints, 2 for a covalent link whose chiral atoms it could
  not set, 3 for chain-break "bonds" over 50 A in perturbed starts, 1 silent exit, repeated): those are absent from every
  paired number.

### Flow (runs)

| Set | Starts | Runs planned | Not attempted | Celeris completed | Phenix completed | Celeris scored | Phenix scored | Analysed (both) |
|---|---|---|---|---|---|---|---|---|
| A | half1_af | 36 | 4 | 32 | 32 | 32 | 32 | 32 (32 entries) |
| B | half1_dep, half1_p1.0 | 72 | 0 | 72 | 64 | 72 | 64 | 64 (34 entries) |
| C | dep, p1.0 | 72 | 0 | 72 | 66 | 72 | 66 | 66 (34 entries) |

Failures:

| Run | Program | Reason |
|---|---|---|
| 45ip_p1.0 | Phenix | Bond distance > max_reasonable_bond_distance: 56.7176 > 50: |
| 31ak_p1.0 | Phenix | Unable to determine the linking chiral atoms for atom groups group 1 |
| 31ak_half1_p1.0 | Phenix | Unable to determine the linking chiral atoms for atom groups group 1 |
| 9xha_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_half1_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_half1_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_half1_af | both | no AlphaFold DB start (cover 0.0) |
| 9xgx_half1_af | both | no AlphaFold DB start (cover 0.456) |
| 32to_half1_p1.0 | Phenix | Bond distance > max_reasonable_bond_distance: 57.2752 > 50: |
| 9tl5_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9tl5_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9tl5_half1_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9tl5_half1_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9x9k_half1_p1.0 | Phenix | Bond distance > max_reasonable_bond_distance: 54.8902 > 50: |
| 9rf3_half1_dep | Phenix | exit 1, no message in the log |
| 9v7x_half1_af | both | no AlphaFold DB start (cover 0.0) |
| 9tx4_half1_af | both | no AlphaFold DB start (cover 0.095) |

### A: half 1, AlphaFold DB start: 32 runs on 32 entries

| Metric | Runs | Median Celeris | Median Phenix | Median paired difference (C - P) | 95 % CI (entries resampled) | Celeris better / worse |
|---|---|---|---|---|---|---|
| Free FSC (half 2) | 32 | 0.552 | 0.490 | 0.045 | 0.022 to 0.072 | 27 / 5 |
| Free CC_mask (half 2) | 32 | 0.740 | 0.683 | 0.036 | 0.028 to 0.076 | 25 / 7 |
| Free Q (half 2) | 32 | 0.421 | 0.373 | 0.029 | 0.022 to 0.058 | 29 / 3 |
| FSC work - free | 32 | 0.030 | 0.021 | 0.005 | 0.003 to 0.011 | 6 / 25 |
| CC_mask (full map) | 32 | 0.787 | 0.684 | 0.104 | 0.056 to 0.139 | 30 / 2 |
| Q (full map) | 32 | 0.538 | 0.450 | 0.041 | 0.026 to 0.081 | 29 / 3 |
| MolProbity score | 32 | 1.27 | 1.75 | -0.53 | -0.64 to -0.37 | 31 / 1 |
| Clashscore | 32 | 3.95 | 11.07 | -6.63 | -9.37 to -5.29 | 32 / 0 |
| Rama outliers % | 32 | 0.00 | 0.00 | 0.00 | 0.00 to 0.05 | 4 / 11 |
| Rama favoured % | 32 | 98.51 | 97.68 | 0.84 | 0.51 to 1.32 | 28 / 3 |
| Rotamer outliers % | 32 | 1.46 | 1.60 | -0.19 | -0.64 to 0.30 | 18 / 14 |
| Rama-Z (whole) | 32 | 0.14 | 0.99 | -0.60 | -1.14 to -0.34 | - |
| RMS bonds (A) | 32 | 0.0083 | 0.0040 | 0.0044 | 0.0031 to 0.0054 | - |
| RMS angles (deg) | 32 | 1.21 | 0.73 | 0.43 | 0.32 to 0.52 | - |
| CA RMSD to deposited (A) | 32 | 1.80 | 2.03 | -0.12 | -0.32 to -0.05 | - |
| Wall time (s) | 32 | 60 | 337 | -228 | -387 to -149 | 32 / 0 |

### B: half 1, deposited / perturbed: 64 runs on 34 entries

| Metric | Runs | Median Celeris | Median Phenix | Median paired difference (C - P) | 95 % CI (entries resampled) | Celeris better / worse |
|---|---|---|---|---|---|---|
| Free FSC (half 2) | 64 | 0.591 | 0.553 | 0.023 | 0.014 to 0.033 | 51 / 13 |
| Free CC_mask (half 2) | 64 | 0.779 | 0.767 | 0.016 | 0.006 to 0.025 | 45 / 19 |
| Free Q (half 2) | 64 | 0.461 | 0.446 | 0.013 | 0.009 to 0.020 | 60 / 4 |
| FSC work - free | 64 | 0.030 | 0.021 | 0.006 | 0.003 to 0.009 | 10 / 53 |
| CC_mask (full map) | 64 | 0.819 | 0.750 | 0.059 | 0.045 to 0.079 | 60 / 4 |
| Q (full map) | 64 | 0.567 | 0.552 | 0.014 | 0.008 to 0.021 | 57 / 7 |
| MolProbity score | 64 | 1.52 | 2.06 | -0.53 | -0.60 to -0.39 | 62 / 2 |
| Clashscore | 64 | 4.79 | 9.80 | -5.31 | -6.32 to -3.78 | 62 / 2 |
| Rama outliers % | 64 | 0.00 | 0.00 | 0.00 | 0.00 to 0.10 | 1 / 29 |
| Rama favoured % | 64 | 97.80 | 95.89 | 1.97 | 1.43 to 2.42 | 63 / 1 |
| Rotamer outliers % | 64 | 1.58 | 2.15 | -0.27 | -0.80 to 0.00 | 39 / 21 |
| Rama-Z (whole) | 64 | -0.48 | -0.34 | -0.29 | -0.62 to 0.22 | - |
| RMS bonds (A) | 64 | 0.0083 | 0.0037 | 0.0047 | 0.0041 to 0.0055 | - |
| RMS angles (deg) | 64 | 1.25 | 0.78 | 0.51 | 0.45 to 0.56 | - |
| CA RMSD to deposited (A) | 64 | 0.41 | 0.34 | 0.04 | 0.01 to 0.07 | - |
| Wall time (s) | 64 | 61 | 476 | -396 | -498 to -301 | 64 / 0 |

### C: full map, deposited / perturbed: 66 runs on 34 entries

| Metric | Runs | Median Celeris | Median Phenix | Median paired difference (C - P) | 95 % CI (entries resampled) | Celeris better / worse |
|---|---|---|---|---|---|---|
| CC_mask (full map) | 66 | 0.848 | 0.804 | 0.032 | 0.016 to 0.042 | 56 / 10 |
| Q (full map) | 66 | 0.592 | 0.572 | 0.013 | 0.007 to 0.019 | 56 / 10 |
| MolProbity score | 66 | 1.35 | 1.86 | -0.51 | -0.61 to -0.39 | 62 / 3 |
| Clashscore | 66 | 3.84 | 8.20 | -4.04 | -5.43 to -2.92 | 62 / 4 |
| Rama outliers % | 66 | 0.10 | 0.00 | 0.01 | 0.00 to 0.11 | 1 / 33 |
| Rama favoured % | 66 | 97.86 | 95.91 | 1.73 | 1.15 to 2.19 | 65 / 0 |
| Rotamer outliers % | 66 | 1.35 | 1.75 | -0.31 | -0.51 to 0.11 | 40 / 25 |
| Rama-Z (whole) | 66 | -0.73 | 0.07 | -0.73 | -1.15 to -0.31 | - |
| RMS bonds (A) | 66 | 0.0087 | 0.0034 | 0.0050 | 0.0046 to 0.0057 | - |
| RMS angles (deg) | 66 | 1.25 | 0.76 | 0.57 | 0.50 to 0.60 | - |
| CA RMSD to deposited (A) | 66 | 0.36 | 0.32 | 0.04 | 0.02 to 0.08 | - |
| Wall time (s) | 66 | 68 | 476 | -406 | -456 to -369 | 66 / 0 |

### By bin (median Celeris / Phenix, paired difference and 95 % CI)

| Bin | Set | Metric | Runs | Celeris / Phenix | Difference | 95 % CI |
|---|---|---|---|---|---|---|
| 1.8-2.5 | A | fsc_h2 | 8 | 0.577 / 0.557 | 0.014 | -0.006 to 0.080 |
| 1.8-2.5 | A | cc_mask_full | 8 | 0.830 / 0.737 | 0.090 | 0.009 to 0.106 |
| 1.8-2.5 | A | q_full | 8 | 0.716 / 0.617 | 0.033 | 0.003 to 0.111 |
| 1.8-2.5 | A | molprobity | 8 | 0.96 / 1.56 | -0.63 | -0.81 to -0.45 |
| 1.8-2.5 | B | fsc_h2 | 15 | 0.646 / 0.620 | 0.009 | -0.004 to 0.038 |
| 1.8-2.5 | B | cc_mask_full | 15 | 0.852 / 0.772 | 0.064 | 0.039 to 0.098 |
| 1.8-2.5 | B | q_full | 15 | 0.742 / 0.730 | 0.006 | 0.004 to 0.021 |
| 1.8-2.5 | B | molprobity | 15 | 1.00 / 1.47 | -0.57 | -0.77 to -0.47 |
| 1.8-2.5 | C | cc_mask_full | 14 | 0.857 / 0.848 | 0.011 | -0.005 to 0.036 |
| 1.8-2.5 | C | q_full | 14 | 0.747 / 0.745 | 0.003 | 0.001 to 0.019 |
| 1.8-2.5 | C | molprobity | 14 | 0.92 / 1.50 | -0.51 | -0.74 to -0.39 |
| 2.5-3.2 | A | fsc_h2 | 8 | 0.539 / 0.490 | 0.036 | 0.018 to 0.104 |
| 2.5-3.2 | A | cc_mask_full | 8 | 0.823 / 0.720 | 0.113 | 0.039 to 0.125 |
| 2.5-3.2 | A | q_full | 8 | 0.556 / 0.485 | 0.041 | 0.018 to 0.166 |
| 2.5-3.2 | A | molprobity | 8 | 1.12 / 1.79 | -0.63 | -0.95 to -0.34 |
| 2.5-3.2 | B | fsc_h2 | 17 | 0.556 / 0.538 | 0.017 | 0.008 to 0.028 |
| 2.5-3.2 | B | cc_mask_full | 17 | 0.836 / 0.774 | 0.056 | 0.032 to 0.083 |
| 2.5-3.2 | B | q_full | 17 | 0.589 / 0.568 | 0.021 | 0.008 to 0.029 |
| 2.5-3.2 | B | molprobity | 17 | 1.56 / 2.22 | -0.63 | -0.79 to -0.40 |
| 2.5-3.2 | C | cc_mask_full | 18 | 0.843 / 0.835 | 0.013 | 0.000 to 0.032 |
| 2.5-3.2 | C | q_full | 18 | 0.611 / 0.609 | 0.012 | 0.007 to 0.019 |
| 2.5-3.2 | C | molprobity | 18 | 1.27 / 1.86 | -0.54 | -0.71 to -0.38 |
| 3.2-4.0 | A | fsc_h2 | 9 | 0.588 / 0.523 | 0.067 | 0.010 to 0.169 |
| 3.2-4.0 | A | cc_mask_full | 9 | 0.795 / 0.671 | 0.141 | -0.002 to 0.221 |
| 3.2-4.0 | A | q_full | 9 | 0.487 / 0.457 | 0.033 | 0.026 to 0.151 |
| 3.2-4.0 | A | molprobity | 9 | 1.45 / 1.97 | -0.47 | -0.89 to -0.25 |
| 3.2-4.0 | B | fsc_h2 | 15 | 0.625 / 0.602 | 0.029 | 0.023 to 0.044 |
| 3.2-4.0 | B | cc_mask_full | 15 | 0.825 / 0.746 | 0.060 | 0.036 to 0.095 |
| 3.2-4.0 | B | q_full | 15 | 0.558 / 0.538 | 0.012 | 0.011 to 0.018 |
| 3.2-4.0 | B | molprobity | 15 | 1.64 / 2.20 | -0.46 | -0.59 to -0.31 |
| 3.2-4.0 | C | cc_mask_full | 16 | 0.856 / 0.810 | 0.034 | 0.029 to 0.052 |
| 3.2-4.0 | C | q_full | 16 | 0.581 / 0.565 | 0.022 | 0.019 to 0.026 |
| 3.2-4.0 | C | molprobity | 16 | 1.40 / 2.04 | -0.56 | -0.75 to -0.31 |
| 4.0-4.5 | A | fsc_h2 | 7 | 0.303 / 0.245 | 0.064 | 0.021 to 0.109 |
| 4.0-4.5 | A | cc_mask_full | 7 | 0.706 / 0.510 | 0.159 | 0.050 to 0.240 |
| 4.0-4.5 | A | q_full | 7 | 0.249 / 0.187 | 0.042 | 0.018 to 0.068 |
| 4.0-4.5 | A | molprobity | 7 | 1.93 / 2.02 | -0.20 | -0.55 to -0.09 |
| 4.0-4.5 | B | fsc_h2 | 17 | 0.380 / 0.368 | 0.033 | -0.002 to 0.078 |
| 4.0-4.5 | B | cc_mask_full | 17 | 0.756 / 0.681 | 0.061 | 0.023 to 0.096 |
| 4.0-4.5 | B | q_full | 17 | 0.290 / 0.291 | 0.014 | -0.016 to 0.024 |
| 4.0-4.5 | B | molprobity | 17 | 1.67 / 2.18 | -0.30 | -0.58 to -0.09 |
| 4.0-4.5 | C | cc_mask_full | 18 | 0.790 / 0.719 | 0.062 | 0.041 to 0.123 |
| 4.0-4.5 | C | q_full | 18 | 0.321 / 0.304 | 0.011 | -0.001 to 0.035 |
| 4.0-4.5 | C | molprobity | 18 | 1.81 / 2.14 | -0.25 | -0.63 to -0.02 |

## Run notes (written during the runs)

- **Start files with alternate conformers (harness bug, fixed).** `modelrefine_benchmark.prep` relied on the reader
  keeping one conformer; `modelval.read_cif` now keeps every alternate location, so 9X32's starts held both conformers
  of B:14 (10 atoms) and RefineModel refused them ("multiple positions for N"). `modelrefine_heldout.py prep` now takes
  the first conformer (labels cleared, occupancy 1 where split), as the protocol says. Only 9X32 had alternates; its
  `dep` / `p1.0` starts were written again (7,772 atoms) before Phenix had run them, and all its Celeris runs were
  repeated. No Celeris code changed.
- **Busy GPUs.** In the first array, 35 Celeris runs stopped on "CUDA-capable device(s) is/are busy or unavailable"
  (Exclusive_Process GPUs shared with another user's jobs); they were run again unchanged.
- **Phenix and scoring moved to the cluster.** The workstation was shared with other benchmarks (load average 55 - 80
  on 32 threads), and another benchmark needed it quiet. After 33 Phenix runs there (32 completed), the same Phenix 2.1-6048
  installation was copied to the cluster (dispatchers are relocatable; only the `phenix_bin` symlinks were re-pointed)
  and the remaining 143 Phenix runs and all scoring ran on cluster CPU nodes under LSF (a CPU queue, 8 slots per
  Phenix run, 2 per scoring run; each Phenix record names its node). The program and its version are unchanged; Phenix
  wall times therefore come from two kinds of machine (workstation median 338 s, 32 runs; cluster 476 s, 130 runs), the
  first from a loaded workstation.
- **Phenix restarts.** At 13:52 the Phenix queue was restarted to run six at a time instead of three, and at 14:01 the
  Phenix and scoring workers were stopped for another benchmark's timing on the workstation. Both times the runs in
  flight were discarded and later run again from the start, so no Phenix wall time includes a pause.
- **Phenix exits without a message.** 35VK `half1_af` exited 1 after 21 s on the loaded workstation with no message in
  its log; run again unchanged on the cluster, it finished (300 s) and that run is used. 9RF3 `half1_dep` exited 1 with
  no message twice (642 s and 440 s, two cluster nodes) and stays a failure.
- **Symmetry conflicts in scoring (harness, fixed).** For 38RH and 9ZBC the half maps are boxed differently from the
  full map. Phenix writes the refinement map's cell as CRYST1, and `phenix.map_correlations` then stops on "symmetry
  conflicts between model and map" against the other map (10 Phenix models; Celeris's PDB files carry no CRYST1). Those
  correlations were computed again with `ignore_symmetry_conflicts=True` (`rescore_cc`; each such value is flagged in
  the score file). Q, FSC and MolProbity were not affected.
- **One case scored slowly.** `phenix.mtriage` took about 20 min per half map on 38RH (non-cubic box); no effect on
  values.

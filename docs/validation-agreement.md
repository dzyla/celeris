# ModelValidate against the reference validation programs

This benchmark asks whether ModelValidate (`celeris/modelval.py`, `report`) gives the same numbers as the programs
that define each metric, when both are run on the same deposited map and model. The reference programs are Phenix
1.21.2 (`phenix.map_model_cc`, `phenix.molprobity`, `phenix.rama_z`, `phenix.emringer`, `phenix.cablam_validate`,
`phenix.mtriage`) and the wwPDB validation reports (MapQ Q-scores and atom inclusion, as deposited with each entry).

The test of ModelValidate in the Celeris 0.4.4 manuscript (Supplementary Note 20) is arm D of the model benchmark on 19
EMDB entries, under a rule fixed before the runs ([model-benchmark](../records/benchmarks/model-benchmark.md)): the six
primary metrics agreed with Phenix 2.1 and the wwPDB validation reports within tolerance on every entry, CC_mask on 17
of 17 entries (differences at most 0.002; `phenix.map_model_cc` refused two models with charged oxygen atoms), the mean
Q-score against the reports' MapQ values on 19 of 19 (mean difference +0.009, largest 0.012), Ramachandran favoured and
outlier residues on 19 of 19, rotamer outliers on 19 of 19 (largest difference 3.90 against 3.41 % on one entry) and
MolProbity's clashscore on 19 of 19 (largest difference 0.11). Outside the rule, the Ramachandran Z-score agreed with
`phenix.rama_z` within 0.5 on 11 of 19 entries, C-beta deviation counts on 19 of 19 and the masked 0.5 crossing of the
map-model FSC on 15 of 18. The rest of this page is a larger development benchmark against Phenix 1.21.2, whose per-bin
statistics are in [agreement.csv](figures/validation-agreement/agreement.csv).

## Pairs

The main set has 150 EMDB map / PDB model pairs, 25 in each resolution bin (1.5-2.5, 2.5-3.0, 3.0-3.5, 3.5-4.0,
4.0-5.0 and 5.0-7.0 Å by the EMDB resolution), released 2016-2025. They were drawn with a fixed seed (20261107) from
the RCSB search results (`select`: electron microscopy, one EMDB map and one model per entry, map box at most 640
voxels). Each bin has a quota of large models (2), models with at least 30 % nucleic acid (3), helical
reconstructions (2), models with hydrogens (1) and, in bins finer than 3 Å, models with alternate conformations (2);
the rest is random. The main set contains 86 models with ligands, 24 with hydrogens, 20 large models (up to 281,510
atoms), 18 nucleic-acid-rich models, 17 with glycans, 12 helical reconstructions and 4 with alternate conformations;
the median model has 18,397 atoms. A separate tuning set holds the 8 pairs that ModelValidate's settings were
developed on (3J5P, 3J9J and 3J9I in EMD-5778 / EMD-5623, 6CVM / EMD-7770, 6YWE / EMD-10965, 6KFH / EMD-9973,
6SAE / EMD-10129, 5U6O / EMD-8511). These pairs are reported in their own row and are not in the main statistics.
The 36 models of the RefineModel benchmark were excluded from selection.

Every program received the deposited map, the deposited model and the EMDB resolution. ModelValidate received the
EMDB primary contour level for atom inclusion. Non-cubic maps were padded to a cube for ModelValidate. Celeris ran on
the CPU (16 threads); Phenix ran on 16 CPU threads. A Phenix program that failed was retried once
on a copy of the model with formal charges removed and the secondary-structure records dropped (map_model_cc does not
accept formal charges such as "O-1"; one model had a SHEET record that molprobity rejects).

## Metrics and tolerances

For each metric the tables give the number of pairs n, the Pearson correlation r, the mean and standard deviation of
the difference (Celeris minus reference), the slope and intercept of a least-squares line of Celeris on the reference,
and the share of pairs within a tolerance: 0.02 for correlations, Q-scores and inclusion shares, 0.05 for EMRinger
scores, 0.5 percentage points for residue shares, 0.5 for Rama-Z and C-beta counts, 0.2 Å for FSC crossings.

## How the correlations are defined

ModelValidate computes CC_mask, CC_volume, CC_peaks and CC_box with the definitions of `phenix.map_model_cc`
(Afonine et al. 2018), which this benchmark established by reproducing Phenix's values from its definitions (the
`diagnose` step):

1. The overall CC_mask is taken in the molecular mask of Jiang & Brünger (1994): voxels within the van der Waals
   radius plus 1.1 Å of an atom, shrunk by 0.9 Å. The atom radius (3-10 Å, chosen from the resolution and the mean
   B) defines only the per-chain and per-residue CCs; the CC of the whole model in that region is reported as
   `cc_mask_atom_radius`.
2. CC_volume, CC_peaks and CC_box are taken in the model's bounding box with a 5 Å cushion, not over the whole map.
3. The model map is the model's structure factors with a sharp cut at the resolution.

A report whose summary shows other definitions (CC_mask in the atom-radius region, CC_volume, CC_peaks and CC_box over
the whole grid, a raised-cosine model map) is recognised as such. Its correlations are not comparable with those of the
definitions above, so the side-by-side comparison of two reports shows no CC difference for such a pair and asks for the
model to be validated again.

Of the three, the mask matters most: with Phenix's mask alone, CC_mask already agreed with Phenix within 0.002 on
average (sd 0.013), while Phenix's model map alone, in the atom-radius region, left an sd of 0.081.

The remaining CC_peaks and CC_box differences come mostly from two models whose mmCIF files carry non-crystallographic
symmetry operators of type "generate" (`_struct_ncs_oper`): 8WIY and 8QN6. Phenix expands these models to the full
assembly (5,162 instead of 2,581 atoms; 2,910 instead of 582), so its model box and model map contain copies that the
deposited coordinates do not. ModelValidate reads the coordinates as deposited. Without these two pairs, CC_peaks
agrees within 0.02 on 97 % of pairs (sd 0.010) and CC_box on 99 % (sd 0.002). The next largest CC_peaks differences
(6OJ5 at 5-7 Å, 0.355 vs 0.444; 5X8P, 0.720 vs 0.786) are reproduced by the emulation as well; CC_peaks takes the
union of the highest voxels of two maps and moves with small changes in either map. CC_mask was within 0.02 of Phenix's
in every resolution bin (the largest difference 0.021).

![CC_mask](figures/validation-agreement/cc_mask.png)
![CC_box](figures/validation-agreement/cc_box.png)
![CC_peaks](figures/validation-agreement/cc_peaks.png)

## All metrics

Main set (150 pairs) and tuning set (8 pairs):

| Metric | Reference | Set | n | r | mean diff | sd diff | slope | intercept | within tolerance |
|---|---|---|---|---|---|---|---|---|---|
| CC_mask | phenix.map_model_cc | main | 150 | 1.000 | -0.001 | 0.002 | 1.00 | 0.000 | 99 % |
| CC_volume | phenix.map_model_cc | main | 150 | 1.000 | -0.001 | 0.003 | 1.00 | 0.002 | 100 % |
| CC_peaks | phenix.map_model_cc | main | 150 | 0.993 | -0.005 | 0.025 | 1.01 | -0.012 | 95 % |
| CC_box | phenix.map_model_cc | main | 150 | 0.995 | -0.002 | 0.015 | 1.02 | -0.016 | 98 % |
| Mean Q-score | wwPDB report (MapQ) | main | 150 | 1.000 | +0.007 | 0.003 | 1.01 | 0.005 | 99 % |
| Atom inclusion, all atoms | wwPDB report | main | 150 | 1.000 | -0.004 | 0.004 | 1.01 | -0.009 | 100 % |
| Atom inclusion, backbone, models without H | wwPDB report | main | 126 | 0.979 | +0.002 | 0.026 | 1.03 | -0.026 | 83 % |
| EMRinger score | phenix.emringer | main | 147 | 1.000 | +0.004 | 0.042 | 1.00 | 0.006 | 98 % |
| Ramachandran favoured (%) | phenix.molprobity | main | 149 | 0.998 | -0.021 | 0.274 | 1.00 | -0.010 | 99 % |
| Ramachandran outliers (%) | phenix.molprobity | main | 149 | 0.992 | +0.062 | 0.138 | 1.12 | 0.038 | 97 % |
| Rotamer outliers (%) | phenix.molprobity | main | 146 | 0.998 | +0.036 | 0.149 | 1.00 | 0.040 | 97 % |
| Rotamer outliers (%) | wwPDB report (MolProbity) | main | 142 | 0.996 | +0.022 | 0.224 | 0.98 | 0.052 | 94 % |
| C-beta deviations (count) | phenix.molprobity | main | 149 | 0.985 | -0.087 | 3.24 | 0.91 | 0.169 | 74 % |
| CaBLAM outliers (%) | phenix.cablam_validate | main | 150 | 0.990 | -0.116 | 0.407 | 0.97 | -0.042 | 91 % |
| CaBLAM disfavoured (%) | phenix.cablam_validate | main | 150 | 0.995 | -0.272 | 0.543 | 0.96 | 0.071 | 76 % |
| CaBLAM C-alpha outliers (%) | phenix.cablam_validate | main | 150 | 0.953 | -0.069 | 0.152 | 0.94 | -0.027 | 99 % |
| Rama-Z, whole model | phenix.rama_z | main | 149 | 0.969 | -0.142 | 0.960 | 1.31 | 0.304 | 45 % |
| CC_mask | phenix.map_model_cc | tuning | 8 | 1.000 | -0.001 | 0.001 | 1.00 | -0.003 | 100 % |
| Mean Q-score | wwPDB report (MapQ) | tuning | 8 | 1.000 | +0.008 | 0.001 | 1.00 | 0.008 | 100 % |
| Atom inclusion, all atoms | wwPDB report | tuning | 8 | 1.000 | -0.005 | 0.005 | 1.02 | -0.023 | 100 % |
| EMRinger score | phenix.emringer | tuning | 7 | 1.000 | 0.000 | 0.000 | 1.00 | 0.000 | 100 % |
| Ramachandran favoured (%) | phenix.molprobity | tuning | 8 | 0.999 | +0.040 | 0.212 | 1.03 | -3.10 | 100 % |
| Rotamer outliers (%) | phenix.molprobity | tuning | 8 | 1.000 | -0.001 | 0.004 | 1.00 | -0.002 | 100 % |

Per bin, CC_mask, CC_volume, mean Q, all-atom inclusion and EMRinger were within tolerance on at least 96 % of
pairs in every bin; per-bin statistics for every metric are in
[agreement.csv](figures/validation-agreement/agreement.csv). Per residue, ModelValidate's Q-scores correlated with
the wwPDB reports' MapQ values with a median r of 0.990 over the 150 pairs (10th percentile 0.981, minimum 0.963),
and its Ramachandran class (favoured / allowed / outlier) was the same as MolProbity's in the wwPDB report for a
median of 99.90 % of residues (minimum 98.84 %).

![Mean Q-score](figures/validation-agreement/q_mean.png)
![Atom inclusion](figures/validation-agreement/atom_inclusion.png)
![EMRinger](figures/validation-agreement/emringer.png)
![Ramachandran favoured](figures/validation-agreement/rama_favoured.png)
![Rotamer outliers](figures/validation-agreement/rotamer_outliers.png)
![CaBLAM outliers](figures/validation-agreement/cablam_outliers.png)

## Largest differences

- **Mean Q-score.** ModelValidate reads 0.007 higher on average (sd 0.003), at every resolution; the largest
  difference is 0.025 (9K3B, 4-5 Å, 0.226 vs 0.201). The sampling differs from MapQ's (fixed points per shell instead
  of MapQ's spiral; see the ModelValidate wiki page, docs/wiki/modelvalidate.md).
- **Backbone atom inclusion.** For the 24 models with hydrogens, the wwPDB report's backbone inclusion equals its
  all-atom inclusion (mean difference 0.001, sd 0.010, r 0.998), while ModelValidate counts N, CA, C and O. Counting
  the backbone hydrogens as well does not reproduce the report's values (mean difference 0.072, sd 0.103); taking
  all heavy atoms does (-0.002, sd 0.010). The report's backbone value for such models is therefore its all-atom
  value, and ModelValidate's definition was kept. Without hydrogens the two agree (mean +0.002, sd 0.026); the largest
  remaining differences are nucleic-acid-rich models (6FXC 0.530 vs 0.656, 8RCS 0.672 vs 0.786, 5X8P 0.574 vs 0.688),
  whose nucleotides have no atom in ModelValidate's backbone set (N, CA, C, O) but presumably do in the report's.
- **EMRinger.** One pair differs by more than 0.05: 6K4M (4-5 Å), -0.302 vs -0.727. Neither program finds a peak above
  noise in that map (2 vs about 15 rotamer peaks at the top thresholds), and the score of a flat scan depends on the
  threshold grid. In 5FXK, 5OCU and 6VY0 phenix.emringer scans no residue and stops; ModelValidate scans none
  either and reports no score.
- **Ramachandran.** 9JAZ (helical, 3 Å): favoured 93.55 % vs 96.55 %, although every residue's class agrees with the
  wwPDB report (372 of 372); the denominators differ (molprobity counts 396 residues). 7KXY and 7E93 (4-7 Å) have
  more outliers in ModelValidate (102 vs 62 residues in 7E93; MolProbity's 62 are all among ModelValidate's 102).
  These residues were not examined one by one.
- **Rotamers.** The largest differences are 0.5-0.7 percentage points (8TPM, 9E08, 9EKT, 6DBT, 8JHR), with
  ModelValidate higher; both use the Top8000 rotamer distributions and a 0.3 % threshold. The residues involved were
  not examined one by one.
- **C-beta deviations.** Counts differ by up to 22 (7E93: 28 vs 6) in the main set and by 110 in one tuning model
  (3J9I: 464 vs 574); 74 % of pairs have the same count. ModelValidate builds the ideal C-beta position from geostd
  angles, MolProbity from its own ideal geometry; the residues involved were not examined one by one.
- **CaBLAM.** Outliers agree within 0.5 percentage points on 91 % of pairs, disfavoured on 76 %, with ModelValidate
  lower by 0.27 points on average; the largest differences are helical models (9JAZ 0 vs 3.8 % outliers, 7ZKY 10.1 vs
  13.1 % disfavoured).
- **Rama-Z.** ModelValidate's Rama-Z uses its own reference distribution (697 X-ray chains at 1.6 Å or
  better), not phenix.rama_z's. The two are correlated (r 0.969 for the whole model) but not
  interchangeable: slope 1.31, sd of the difference 0.96, 45 % within 0.5.

![Backbone inclusion](figures/validation-agreement/backbone_inclusion.png)
![Rama-Z](figures/validation-agreement/rama_z.png)

## Not compared, or compared only as side tables

- **Map-model FSC.** phenix.mtriage computes the model FSC in its own soft mask and box; ModelValidate's masked
  map-model FSC uses another mask. ModelValidate reads each crossing after the longest run of shells at or above the
  threshold, so that density the model lacks, which can pull the first shells of the unmasked curve below 0.5, is not
  read as the crossing; an unmasked curve that never reaches 0.5 reports the box size. The values were collected
  (`fsc05_masked`, `fsc05_unmasked` in agreement.csv) but are not the same quantity (masked: r 0.27). mtriage gave no
  model FSC on 5 pairs and refused 8G4W (2 % of atoms at occupancy 0). On the 18 entries of the model benchmark
  ([model-benchmark](../records/benchmarks/model-benchmark.md), unmasked crossings by
  `scripts/validation_fsc_unmasked.py` on the CPU), the unmasked crossing is within 0.2 Å of mtriage's on 10 and
  9U4O reads 3.12 against 3.54 Å; on the other 7 mtriage reads 34.7-235.4 Å, where ModelValidate reads 3.5-7.4 Å on
  6 and half the box (327.6 Å) on 9XA3.
- **Clashscore.** In this benchmark ModelValidate's heavy-atom clash score (heavy atoms only, waters and ions left
  out) was compared with MolProbity's clashscore, which counts all atoms with hydrogens added: r 0.62, ModelValidate
  lower by 5.8 on average. The two are different quantities. The report also gives MolProbity's all-atom clashscore,
  computed by Celeris with hydrogens placed by Reduce's rules and contacts scored by Probe's (Word et al. 1999a,
  1999b). On 1,050 other released cryo-EM models (≤ 6 Å, ≤ 150,000 atoms; 600 drawn at random and 150 each with
  nucleic acid, glycans or a metal, fixed seed) its clash list on Reduce's own hydrogens is phenix.molprobity 2.1's for
  474,168 pairs, with 40 pairs only in its list and 16 only in Phenix's; with its own hydrogens the clashscore differs
  from Phenix's by +0.004 ± 0.125 (r 0.9999, within 0.5 for 99 % of the models, largest 1.87). The wwPDB validation
  reports (MolProbity 4.5.2) differ from it by -0.04 ± 0.28 and from Phenix 2.1 by -0.04 ± 0.24. On 217
  neutron-diffraction crystal structures the difference is +0.07 ± 0.55 (94 % within 0.5), larger where alternate
  conformations meet waters; 45 further entries are left out because Phenix's run kept some of their deposited
  deuterium atoms. Against the hydrogen and deuterium positions those 262 structures located (their own hydrogens
  removed first), the placed hydroxyl hydrogens lie within 30° of the deposited ones for 38.1 % of Ser, 43.4 % of Thr
  and 48.1 % of Tyr (Phenix's Reduce: 37.7 %, 42.8 %, 47.2 %). The His protonation state matches for 57.9 % of 693 His
  (Reduce: 58.1 % of 687; the two choose the same state for 670). For the clashscore, Reduce is run so that it never puts
  hydrogens on both ring nitrogens of a His; the model editor's option to write a model with hydrogens may protonate
  both, as Reduce does by default, and then matches for 60.6 %. Against phenix.clashscore (Phenix 2.1-6048: Reduce
  4.16.250520, Probe 2.26.021123) on a further 160 cryo-EM entries (1.5 to 4.5 Å; drawn at random and by content:
  nucleic acid, glycans, metals, waters, ligands), the remaining differences were hydroxyl, NH3+ or His choices of
  Reduce's and hydrogen counts on single residues (among them a glycan residue whose chemical component entry differs
  from Reduce's dictionary); the per-entry list is produced by `scripts/hydrogen_check.py`.
- **Bond and angle rmsd.** ModelValidate measures the backbone and C-beta terms (Engh & Huber), molprobity every bond
  and angle: r 0.58 and 0.70.

## Failures

No ModelValidate run failed (158 of 158). Phenix failures, each listed in `failures.csv`: molprobity and rama_z on
8AA5 (SHEET record rejected, also after the retry), mtriage on 8G4W (zero-occupancy atoms) and without a model FSC
on 8B3G, 8WAQ, 6FXC, 8ETT and 7E93, emringer on 5OCU, 5FXK and 6VY0 (no residue scanned) and on 6SAE (a
multi-model file).

## Time

Median wall time per pair on 16 CPU threads: ModelValidate's report 8.8 s (maximum 164 s, the median model 18,397
atoms; Q-scores, EMRinger, CaBLAM, geometry and all correlations included). Phenix programs, each alone:
map_model_cc 28.5 s, molprobity 44.6 s, rama_z 12.4 s, emringer 24.8 s, cablam_validate 9.9 s, mtriage 214 s
(maximum 3,490 s).

## Reproducing

```bash
python scripts/validation_benchmark.py select                     # the pair list (RCSB / EMDB queries)
python scripts/validation_benchmark.py fetch   --data DATA        # maps, models, wwPDB validation XML
python scripts/validation_benchmark.py phenix  --data DATA --out OUT --retry
python scripts/validation_benchmark.py parse   --data DATA --out OUT
python scripts/validation_benchmark.py ours    --data DATA --out OUT --tag fix
python scripts/validation_benchmark.py diagnose --data DATA --out OUT
python scripts/validation_benchmark.py analyse --out OUT --tag fix --docs-figs docs/figures/validation-agreement
```

The all-atom clashscore comparison is reproduced with `python scripts/hydrogen_check.py` (usage in its docstring).

## References

- Afonine PV, Klaholz BP, Moriarty NW, Poon BK, Sobolev OV, Terwilliger TC, Adams PD, Urzhumtsev A (2018) New tools for
  the analysis and validation of cryo-EM maps and atomic models. Acta Crystallographica Section D 74:814-840.
  doi:10.1107/S2059798318009324.
- Barad BA, Echols N, Wang RYR, Cheng Y, DiMaio F, Adams PD, Fraser JS (2015) EMRinger: side chain-directed model and
  map validation for 3D cryo-electron microscopy. Nature Methods 12:943-946. doi:10.1038/nmeth.3541.
- Chen VB, Arendall WB, Headd JJ, Keedy DA, Immormino RM, Kapral GJ, Murray LW, Richardson JS, Richardson DC (2010)
  MolProbity: all-atom structure validation for macromolecular crystallography. Acta Crystallographica Section D
  66:12-21. doi:10.1107/S0907444909042073.
- Hintze BJ, Lewis SM, Richardson JS, Richardson DC (2016) Molprobity's ultimate rotamer-library distributions for
  model validation. Proteins 84:1177-1189. doi:10.1002/prot.25039.
- Jiang JS, Brünger AT (1994) Protein hydration observed by X-ray diffraction. Solvation properties of penicillopepsin
  and neuraminidase crystal structures. Journal of Molecular Biology 243:100-115. doi:10.1006/jmbi.1994.1633.
- Lovell SC, Davis IW, Arendall WB, de Bakker PIW, Word JM, Prisant MG, Richardson JS, Richardson DC (2003) Structure
  validation by Calpha geometry: phi, psi and Cbeta deviation. Proteins 50:437-450. doi:10.1002/prot.10286.
- Pintilie G, Zhang K, Su Z, Li S, Schmid MF, Chiu W (2020) Measurement of atom resolvability in cryo-EM maps with
  Q-scores. Nature Methods 17:328-334. doi:10.1038/s41592-020-0731-1.
- Prisant MG, Williams CJ, Chen VB, Richardson JS, Richardson DC (2020) New tools in MolProbity validation: CaBLAM for
  CryoEM backbone, UnDowser to rethink "waters," and NGL Viewer to recapture online 3D graphics. Protein Science
  29:315-329. doi:10.1002/pro.3786.
- Sobolev OV, Afonine PV, Moriarty NW, Hekkelman ML, Joosten RP, Perrakis A, Adams PD (2020) A global Ramachandran
  score identifies protein structures with unlikely stereochemistry. Structure 28:1249-1258.
  doi:10.1016/j.str.2020.08.005.
- Williams CJ, Headd JJ, Moriarty NW, Prisant MG, Videau LL, Deis LN, Verma V, Keedy DA, Hintze BJ, Chen VB, et al.
  (2018) MolProbity: More and better reference data for improved all-atom structure validation. Protein Science
  27:293-315. doi:10.1002/pro.3330.
- Word JM, Lovell SC, LaBean TH, Taylor HC, Zalis ME, Presley BK, Richardson JS, Richardson DC (1999a) Visualizing and
  quantifying molecular goodness-of-fit: small-probe contact dots with explicit hydrogen atoms. Journal of Molecular
  Biology 285:1711-1733. doi:10.1006/jmbi.1998.2400.
- Word JM, Lovell SC, Richardson JS, Richardson DC (1999b) Asparagine and glutamine: using hydrogen atom contacts in the
  choice of side-chain amide orientation. Journal of Molecular Biology 285:1735-1747. doi:10.1006/jmbi.1998.2401.

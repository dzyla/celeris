# Trimming residues the map does not support, against what depositors left out

Question: would removing loops and residues that the map does not support be beneficial? It needs to be checked
for quality. Test: on maps with good AlphaFold structures, where the deposited model is cut but the AlphaFold model is
not, are the same loops cut after refinement?

A trimming rule reads per-residue density features of a refined model and removes stretches the map does not support.
This benchmark scores such a rule against the residues depositors left out of their models, on EMDB entries whose
AlphaFold DB models cover those residues. Script `scripts/residue_trim_benchmark.py`; rule code `celeris/lowdensity.py`
(named `celeris/residuetrim.py` at the time of these runs); record `records/data/residue-trim.json`. The two
rule files were frozen in the development repository before the held-out features and the held-out table were computed
(commits 942da4e1, 64549150); their copies in records/data/ (`residue-trim-rule.json`,
`residue-trim-misplace-rule.json`) were added on 2026-11-23 and are byte-identical to the frozen files.

## Protocol (fixed 2026-11-21, committed before the draw and before any scored run)

Nothing below is changed after results are seen. An entry or run that cannot be done stays listed with its reason; a
slot left empty by the draw stays empty. Only a pure input / output bug of the harness may be fixed during the runs (then
recorded under "Run notes" and the affected runs repeated). A Celeris bug found by the runs is a result: the runs keep
the frozen code, and the bug is fixed separately.

### Frozen code

- The `celeris` package, `celeris/residuetrim.py` (features and the rule family) and the script at this protocol's
  commit, copied to the workstation by `git archive`, used unchanged for every run. RefineModel at its defaults
  (settings version 4).
- Only the rule's parameters are chosen, on the development split, from the grid below. They are recorded in an
  amendment to this file and in a rule file (public copy `records/data/residue-trim-rule.json`), committed before any feature of
  a held-out entry is computed. Held-out RefineModel jobs (arm R) may run before that commit; their per-residue
  features are neither computed nor read before it.

### Selection rule

- RCSB Search API on the day of the draw: `exptl.method` ELECTRON MICROSCOPY, `em_experiment.reconstruction_method`
  SINGLE PARTICLE, protein only (`selected_polymer_entity_types` "Protein (only)"), deposited atoms 2,000 - 30,000,
  initial release 2026-01-01 to 2026-04-30 (both included). This window is used by no earlier model record
  (model-benchmark: 2026-05-01 to 2026-08-31; the held-out refinement test: 2026-09-01 on), and no entry in it
  was used to develop the model code (exclusions below in any case).
- Three resolution bins (`resolution_combined`): fine 2.0 - 3.0 A, mid 3.0 - 3.6 A, coarse 3.6 - 4.5 A (lower bound
  included, upper excluded except 4.5).
- Per bin the pool's ids are sorted, permuted by `numpy.random.default_rng(2026112201 + bin index)` (fine 0, mid 1,
  coarse 2) and taken in that order; the first 4 qualifying entries of a bin form the development split, the next 6 the
  held-out split (12 + 18 entries). At most 250 candidates per bin are looked at; slots then left are empty.
- Passed over, with the reason recorded:
  - an id named anywhere in the repository (docs, development notes, scripts, tests, celeris; this benchmark's own files
    excepted) or in the ids-only list of the 1,050 clashscore entries (kept privately); an EMDB map named in the
    repository;
  - the first benchmark's rule (`modelrefine_benchmark.qualify`): exactly one EMDB map, one model, >= 5 atoms per
    residue, box <= 400 px;
  - related to an entry of the earlier model records (deposition group, primary citation, or a 95 % cluster / UniProt
    accession with a shared author; the model-benchmark list included), or to an earlier pick of this draw by
    deposition group, citation, or ANY shared UniProt accession or 95 % cluster (one protein appears once);
  - the start does not qualify (below).
- Scored chains: protein chains with exactly one UniProt accession and an AlphaFold DB model (F1); the model put on the
  chain's construct - the entity sequence of the deposited mmCIF's `pdbx_poly_seq_scheme` - by `fragments.to_query`
  (ModelFromSequence's step: numbered by sequence position, mismatches mutated) with identity >= 0.95, covering >= 90 %
  of the chain's observed residues, mean pLDDT >= 75 over its aligned residues. An entry qualifies when its scored
  chains hold >= 80 % of the deposited model's observed protein residues, and its start (below) has >= 10 residues the
  deposited model omits, of which >= 4 in one internal run.
- The map's point group is the deposition's, stated to ImportMap; the reported resolution is the map's.

### The start and the labels

Per scored chain: the AlphaFold DB model on the construct, residues with pLDDT >= 50 kept (below 50 is not a structure
prediction; ModelFromSequence and phenix.process_predicted_model cut at 70, so the 50 - 70 residues are a harder case
the rule must also handle), superposed on the deposited C-alphas (pairs with pLDDT >= 70, refitted on pairs within 3 A,
10 rounds; the placement a correct FitModel / ModelFromSequence run gives), B factors from pLDDT
(`fragments.plddt_to_b`, as ModelFromSequence writes them), the deposited chain id, numbered by sequence position.
Ligands, glycans and chains that do not qualify are left out. Each start residue is labelled from the deposited model:
**modelled** (observed in `pdbx_poly_seq_scheme`), or omitted - **terminal** (before the chain's first or after its last
observed residue) or **internal**. Deposited residues the start lacks (pLDDT < 50, unaligned) are counted, not scored.
The deposited model is the reference, not the truth: an omission is the depositor's choice, not a measurement of
absent density.

### Arms

- **R (after refinement; primary).** A project per entry: ImportMap of the deposited map (point group, resolution), then
  RefineModel at its defaults on the start against the full map. `residuetrim.features` of the refined model in the
  deposited map; the rule applied to them.
- **Before refinement.** The frozen rule applied to the start's own features (same map) gives a trimmed start;
  RefineModel at its defaults on it. Its removals are scored like arm R's; the two final models are compared by the
  map-model numbers below.
- **Baseline.** Every residue with pLDDT < 70 removed (what ModelFromSequence's default does before placement).

### Features and the rule family (`celeris/residuetrim.py`)

Per protein residue: `q_rel` = mean Q-score of its atoms (sigma 0.4 A) / `modelval.expected_q(resolution)` - the map's
resolution enters here; `dens_rel` = (mean map value at N, CA, C, O - solvent level) / (the model's median of that -
solvent level), the solvent level being the median map value farther than 6 A from every atom; `ss` (H / S / L,
`modelgeom.rama_z_terms`). The rule: the feature (`q_rel`, `dens_rel`, or both below their thresholds) smoothed by a
running median of `window` residues along each chain segment (consecutive numbers); residues below the threshold
removed only in runs of >= `min_run`; `ss_guard`: a helix or strand residue whose own unsmoothed value is at or above the
threshold stays; `plddt_max` > 0: only residues with pLDDT below it are removed. The deposited model is not used by
the rule.

Development grid: `q_rel` threshold 0.2, 0.3, 0.4, 0.5, 0.6; `dens_rel` threshold 0.1, 0.2, 0.3, 0.4, 0.5; both
(every pair of the two); window 1, 3, 5; min_run 1, 3, 5; ss_guard off / on; plddt_max 0 (none), 70, 90 - 1,890 rules.

**Choice on the development split (arm R).** Admissible: pooled share of removed residues that the deposited model has
(below: "removals of modelled residues", DSR) <= 5 %, and in every development entry DSR <= 2 % of its modelled start
residues. Among admissible rules without a pLDDT gate (the **primary** rule, usable on any model) the highest pooled
recall of internal omitted residues; ties within 0.005 by termini recall, then the smaller DSR share. The best
pLDDT-gated rule (for predicted models) is chosen the same way and reported beside it. If no rule is admissible, the
held-out split is scored with the rule of the smallest pooled DSR share that removes anything (ties: higher loop
recall), and that is recorded as a failed development. The development bars are stricter than the pass bars so that
the held-out result is not decided by the selection's optimism.

### Measures (held-out, arm R unless named)

Pooled over entries and per entry: removed residues; DSR (removed residues the deposited model has) and its share of
the removed; precision (removed residues the deposited model omits / removed); recall of internal and of terminal
omitted residues; each by pLDDT stratum (50 - 70, >= 70); DSR split by the deposited model's own fit in the same map
(`q_rel` of the deposited residue < 0.5: weak in the deposited model too); the same for arm before and the baseline;
map-model numbers (`modelval.report`: CC_mask, mean Q) of arm R's model, its trimmed subset and arm before's model, and
the C-alpha RMSD to the deposited model over the modelled residues each keeps.

### Pass rule (held-out, arm R, primary rule; all four)

1. DSR <= 10 % of the removed residues, pooled (precision against the deposited model >= 0.90; the bar ModelFromSequence's
   placements are held to). Depositors' choices are noisy (some modelled residues are weak, some omitted ones visible),
   so zero is not reachable.
2. In >= 90 % of the entries, DSR <= 2 % of the entry's modelled start residues. A helix or a domain removed in one
   entry - the error that matters most, since the user must rebuild it - shows as more than 2 % (10 residues of a
   500-residue model); 90 % allows one or two entries of 18 for depositor noise.
3. Recall of internal omitted residues >= 0.50, pooled.
4. Recall of terminal omitted residues >= 0.50, pooled.

Bars 3 - 4: a rule that removes less than half of what depositors leave out still leaves most unsupported stretches for
the user to find, and saves little. A held-out entry whose RefineModel job fails is listed and left out; with more than
two such entries the result is "not decided".

### Reading

Pass: the option may be proposed on by default. Bars 1 - 2 met, 3 or 4 not: the option
is conservative and ships off. Bar 1 or 2 not met: the option removes supported residues and ships off with the
numbers in its help, or not at all. Whatever the result, the option is implemented off by default (the request), with
the removed residues written so that they can be restored.

## The list

Drawn 2026-11-21 with the protocol's commit (655c131e; the draw's list file, not in the repository, keeps
the pools' sizes and every entry passed over with its reason). Pools: fine 506, mid 502, coarse 206 entries; 30 slots
filled, none empty; 109 candidates passed over (26 traces under 5 atoms per residue, 22 boxes over 400 px, 13 related to
an earlier pick of this draw, 4 related to an earlier model record, 2 named in the repository or the ids-only list, 42
whose start did not qualify: no internal omitted run of 4, too few omitted residues, or no chain with one UniProt
accession and a confident AlphaFold DB model covering 80 % of the protein).

Start residues: development 25,950 (22,867 modelled, 1,350 omitted internal, 1,733 omitted terminal); held-out 37,237
(32,918 / 2,827 / 1,492). Two development entries carry most terminal residues (9Y08: 1,122, VCP hexamer termini; 9QPE)
and one held-out entry most internal ones (10AY: 722); pooled rates are therefore also reported per entry.

| Split | Bin | PDB | Map | Res (A) | Point group | Atoms | Box | Released | Start residues | Modelled | Omitted internal | Omitted terminal | Title |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dev | fine | 9Y08 | EMD-72388 | 2.78 | C6 | 25692 | 400 | 2026-04-29 | 4488 | 3252 | 114 | 1122 | Cryo-EM structure of human VCP/p97-G128D mutant bound to ADP |
| dev | fine | 9OLK | EMD-70595 | 2.8 | C4 | 24568 | 300 | 2026-03-25 | 3048 | 2936 | 84 | 28 | Structure of wild-type human TRPC3 |
| dev | fine | 9ODM | EMD-70369 | 2.8 | C1 | 6483 | 380 | 2026-03-04 | 1092 | 879 | 137 | 76 | Structure of the MOR/Gi/DAMGO Complex, Nucleotide Free, Baseline |
| dev | fine | 9LNN | EMD-63237 | 2.6 | C1 | 4231 | 256 | 2026-01-28 | 551 | 519 | 14 | 18 | human Betaine/GABA transporter 1 in complex with Betaine |
| heldout | fine | 9SIQ | EMD-54930 | 2.96 | C1 | 14645 | 320 | 2026-02-11 | 1880 | 1755 | 125 | 0 | Structure of the honeybee GABAA RDL receptor with Chrodrimanin B |
| heldout | fine | 9SGQ | EMD-54877 | 2.76 | C1 | 9608 | 288 | 2026-01-14 | 1440 | 1258 | 159 | 23 | S315R KatG mutant one Heme |
| heldout | fine | 9YJZ | EMD-73040 | 2.76 | C1 | 9122 | 384 | 2026-03-18 | 1200 | 1156 | 40 | 4 | cryoEM structure of Apo Aspergillus fumigatus acetolactate synthase (A |
| heldout | fine | 9UWI | EMD-64555 | 2.8 | C1 | 4582 | 330 | 2026-01-28 | 658 | 534 | 50 | 74 | Cryo-EM structure of human V1aR bound with atosiban at a resolution of |
| heldout | fine | 10AY | EMD-75038 | 2.9 | C1 | 20140 | 360 | 2026-04-22 | 3458 | 2522 | 722 | 214 | Cryo-EM structure of CRBN-DDB1 in complex with HBS1L and TNG961 |
| heldout | fine | 9SE4 | EMD-54801 | 2.5 | C1 | 7349 | 360 | 2026-04-22 | 958 | 894 | 55 | 9 | E. coli cytochrome bd-I monomer |
| dev | mid | 9QO0 | EMD-53252 | 3.26 | C1 | 29373 | 320 | 2026-02-18 | 4206 | 3719 | 306 | 181 | Pre-activated 9-subunit COP9 signalosome and neddylated SCF (Skp1-Skp2 |
| dev | mid | 9Q7N | EMD-72308 | 3.48 | C1 | 21010 | 358 | 2026-03-04 | 2690 | 2635 | 50 | 5 | Cofilin barbed end, cofilin on the two barbed end subunits |
| dev | mid | 9RD8 | EMD-53929 | 3.2 | C1 | 10329 | 340 | 2026-04-29 | 1339 | 1311 | 20 | 8 | Structure of DabA2B2 complex under 0.1M bicarbonate |
| dev | mid | 9UW4 | EMD-64545 | 3.2 | C1 | 5269 | 192 | 2026-04-01 | 694 | 639 | 38 | 17 | The complex of human pMEK1 and uERK1 (ANP)(from pY204ERK1) |
| heldout | mid | 9ZKW | EMD-74387 | 3.33 | C1 | 16169 | 392 | 2026-04-29 | 1650 | 1578 | 28 | 44 | The LBD-TMD structure of native mouse AMPAR with 3 TARPs |
| heldout | mid | 9UMG | EMD-64273 | 3.04 | C1 | 9877 | 320 | 2026-01-21 | 890 | 819 | 69 | 2 | Cryo-EM structure of VTC complex(Vtc5/Vtc4/Vtc3/Vtc1) |
| heldout | mid | 9Y7X | EMD-72674 | 3.55 | C1 | 14199 | 304 | 2026-03-18 | 1985 | 1732 | 165 | 88 | Homomeric Glycine Receptor alpha2 with 0.1 mM Glycine in an Open State |
| heldout | mid | 9SYT | EMD-55353 | 3.22 | C1 | 19104 | 300 | 2026-01-28 | 3240 | 2507 | 373 | 360 | Asymmetric hexameric MmpS4-MmpL4 complex from Mycobacterium tuberculos |
| heldout | mid | 9Y2A | EMD-72405 | 3.3 | C1 | 29708 | 384 | 2026-02-04 | 4252 | 3912 | 228 | 112 | Cryo-EM structure of the human TRPM4 channel in complex with calcium a |
| heldout | mid | 9UUH | EMD-64511 | 3.07 | C1 | 21000 | 400 | 2026-03-04 | 2692 | 2528 | 164 | 0 | binary complex of ATP-bound polyphosphate kinase 1 (PPK1) |
| dev | coarse | 9WZX | EMD-66411 | 3.72 | C1 | 12117 | 384 | 2026-02-18 | 1720 | 1485 | 218 | 17 | Cryo-EM structure of Fks1 in open state |
| dev | coarse | 9QPE | EMD-53274 | 3.8 | C1 | 6071 | 320 | 2026-04-08 | 1186 | 794 | 268 | 124 | Hcp3-Tce1 complex from the Pseudomonas aeruginosa Type VI Secretion Sy |
| dev | coarse | 10FO | EMD-75138 | 4.46 | C1 | 24462 | 400 | 2026-03-25 | 3252 | 3089 | 69 | 94 | SK5B-Germline in complex with GluN1-GluN2B, full refinement |
| dev | coarse | 9JRG | EMD-61754 | 3.63 | C1 | 12854 | 340 | 2026-04-08 | 1684 | 1609 | 32 | 43 | Structure of ATD truncated glutamate receptor mGluD1 |
| heldout | coarse | 9EDR | EMD-47947 | 3.8 | C1 | 21378 | 400 | 2026-02-04 | 2313 | 2262 | 15 | 36 | Tubulin Cofactors D,E,G,C and Tubulin complex -- TBCC N Terminus Bound |
| heldout | coarse | 9UNJ | EMD-64353 | 3.93 | C1 | 20716 | 400 | 2026-02-18 | 3198 | 3147 | 50 | 1 | native NMDA receptor-GluN1/N2A-S1 in closed state |
| heldout | coarse | 9QWW | EMD-53429 | 3.8 | C2 | 14400 | 400 | 2026-04-29 | 2068 | 1799 | 20 | 249 | Cryo-EM structure of plant resistance protein NRC2 dimer bound to nema |
| heldout | coarse | 9U9J | EMD-63966 | 4.2 | C1 | 12243 | 256 | 2026-03-04 | 1700 | 1524 | 74 | 102 | M4-CTD-docked AP-4 core in apo form |
| heldout | coarse | 9WMI | EMD-66092 | 3.9 | C1 | 14823 | 256 | 2026-04-15 | 2290 | 1858 | 418 | 14 | PsdAB dimer(LMNG) |
| heldout | coarse | 9ONJ | EMD-70642 | 3.72 | C1 | 7264 | 288 | 2026-02-18 | 1365 | 1133 | 72 | 160 | L-cluster free apo-NifEN expressed in E. coli |

## Development

Arm R (RefineModel, defaults, on the AlphaFold start) ran on the 12 development entries (31 - 210 s each, one GPU);
features of the refined models, then the 1,890 rules of the grid (`develop`, out/dev.json on <host>).

**No rule is admissible.** No rule without a pLDDT gate reaches a pooled DSR share of 5 %; the lowest is 16.7 %.
Most of the DSR comes from one entry, 9qo0 (3.26 A; refined model CC_mask 0.63, modelled residues' median q_rel 0.40:
the map is weak over much of the model), 232 of 330 DSR residues; of the 330 DSR residues, 74 are weak in the deposited
model too (deposited q_rel < 0.5). With the gate the best rule reaches 5.02 % - just above the bar - by removing very
little. As the protocol states, the held-out split is scored with the rule of the smallest pooled DSR share that
removes anything, and the development is recorded as failed.

Frozen (the rule file, committed before any held-out feature; public copy records/data/residue-trim-rule.json):

| | rule | removed | DSR | DSR share | loop recall | termini recall | worst entry DSR | entries within 2 % |
|---|---|---|---|---|---|---|---|---|
| primary | `dens_rel` < 0.2, window 1, run >= 5, no ss_guard | 1,977 | 330 | 0.167 | 0.395 | 0.643 | 0.062 | 10 / 12 |
| pLDDT-gated | `q_rel` < 0.3 and `dens_rel` < 0.3, window 3, run >= 5, pLDDT < 70 | 239 | 12 | 0.050 | 0.103 | 0.051 | 0.003 | 12 / 12 |

(ss_guard on gives the same primary numbers; the first in grid order is kept.) Per development entry, primary rule:
removed / DSR / internal recall / terminal recall - 9y08 863 / 15 / 0 of 114 / 848 of 1,122; 9olk 107 / 19 / 60 of 84 /
28 of 28; 9odm 184 / 7 / 126 of 137 / 51 of 76; 9lnn 31 / 6 / 8 of 14 / 17 of 18; 9qo0 528 / 232 / 195 of 306 / 101 of
181; 9q7n 0; 9rd8 5 / 0 / 5 of 20 / 0 of 8; 9uw4 53 / 20 / 27 of 38 / 6 of 17; 9wzx 124 / 5 / 112 of 218 / 7 of 17; 9qpe
11 / 5 / 0 of 268 / 6 of 124; 10fo 26 / 0 / 0 of 69 / 26 of 94; 9jrg 45 / 21 / 0 of 32 / 24 of 43.

Expectation stated before the held-out run: bar 1 (DSR <= 10 %) is likely to fail, since the development share was
16.7 %; the held-out run measures how far.

## Held-out results

18 of 18 held-out entries scored (no RefineModel failure); arm R 27 - 210 s per entry on one GPU, arm before the same.
Omitted residues in the held-out starts: 2,827 internal, 1,492 terminal; modelled 32,918.

| arm / rule | removed | DSR | DSR share | loop recall | termini recall | entries DSR <= 2 % |
|---|---|---|---|---|---|---|
| R, primary (`dens_rel` < 0.2, run >= 5) | 1,974 | 442 | **0.224** | **0.260** | 0.534 | **14 / 18** |
| before (primary on the start's own features) | 2,338 | 727 | 0.311 | 0.300 | 0.511 | 12 / 18 |
| R, pLDDT-gated | 338 | 50 | 0.148 | 0.048 | 0.101 | 17 / 18 |
| baseline pLDDT < 70 | 2,629 | 1,396 | 0.531 | 0.250 | 0.352 | - |

**Pass rule: FAILED** - bar 1 (DSR share 0.224 > 0.10), bar 2 (14 / 18 < 90 %), bar 3 (loop recall 0.260 < 0.50);
bar 4 met (termini 0.534 >= 0.50). Of the 442 DSR residues, 187 are weak in the deposited model too (deposited
q_rel < 0.5).

Per entry (arm R, primary): removed / DSR / internal / terminal, CC_mask refined -> trimmed subset -> arm before, mean Q
the same, C-alpha RMSD to the deposited model (refined, arm before):

| entry | res (A) | removed | DSR | internal | terminal | CC_mask R / trimmed / before | Q R / trimmed / before | CA RMSD R / before |
|---|---|---|---|---|---|---|---|---|
| 9siq | 2.96 | 49 | 0 | 49 / 125 | 0 / 0 | 0.866 / 0.865 / 0.865 | 0.460 / 0.471 / 0.481 | 1.34 / 1.20 |
| 9sgq | 2.76 | 21 | 0 | 21 / 159 | 0 / 23 | 0.895 / 0.895 / 0.895 | 0.548 / 0.552 / 0.552 | 0.57 / 0.57 |
| 9yjz | 2.76 | 30 | 0 | 30 / 40 | 0 / 4 | 0.815 / 0.815 / 0.816 | 0.560 / 0.569 / 0.571 | 0.52 / 0.58 |
| 9uwi | 2.8 | 93 | 9 | 28 / 50 | 56 / 74 | 0.811 / 0.814 / 0.731 | 0.430 / 0.492 / 0.411 | 1.02 / 1.14 |
| 10ay | 2.9 | 300 | 0 | 100 / 722 | 200 / 214 | 0.796 / 0.799 / 0.800 | 0.452 / 0.485 / 0.483 | 0.56 / 0.56 |
| 9se4 | 2.5 | 56 | 1 | 49 / 55 | 6 / 9 | 0.852 / 0.853 / 0.854 | 0.596 / 0.626 / 0.624 | 0.66 / 0.60 |
| 9zkw | 3.33 | 30 | 25 | 5 / 28 | 0 / 44 | 0.708 / 0.711 / 0.757 | 0.374 / 0.379 / 0.413 | 15.0 / 14.5 |
| 9umg | 3.04 | 73 | 19 | 54 / 69 | 0 / 2 | 0.767 / 0.767 / 0.768 | 0.418 / 0.460 / 0.460 | 3.04 / 1.00 |
| 9y7x | 3.55 | 133 | 0 | 73 / 165 | 60 / 88 | 0.860 / 0.858 / 0.856 | 0.410 / 0.434 / 0.430 | 0.80 / 0.78 |
| 9syt | 3.22 | 629 | 145 | 255 / 373 | 229 / 360 | 0.757 / 0.765 / 0.760 | 0.312 / 0.377 / 0.374 | 15.1 / 6.40 |
| 9y2a | 3.3 | 68 | 0 | 0 / 228 | 68 / 112 | 0.771 / 0.769 / 0.840 | 0.295 / 0.299 / 0.388 | 3.51 / 2.06 |
| 9uuh | 3.07 | 60 | 0 | 60 / 164 | 0 / 0 | 0.877 / 0.877 / 0.878 | 0.535 / 0.545 / 0.546 | 0.43 / 0.43 |
| 9edr | 3.8 | 238 | 203 | 7 / 15 | 28 / 36 | 0.703 / 0.702 / 0.715 | 0.199 / 0.226 / 0.242 | 9.85 / 7.94 |
| 9unj | 3.93 | 0 | 0 | 0 / 50 | 0 / 1 | 0.809 / 0.809 / 0.811 | 0.278 / 0.278 / 0.284 | 2.24 / 2.24 |
| 9qww | 3.8 | 122 | 0 | 0 / 20 | 122 / 249 | 0.605 / 0.606 / 0.673 | 0.132 / 0.142 / 0.199 | 6.28 / 6.27 |
| 9u9j | 4.2 | 44 | 40 | 4 / 74 | 0 / 102 | 0.720 / 0.722 / 0.728 | 0.201 / 0.206 / 0.220 | 8.61 / 8.05 |
| 9wmi | 3.9 | 0 | 0 | 0 / 418 | 0 / 14 | 0.826 / 0.826 / 0.820 | 0.333 / 0.333 / 0.332 | 1.04 / 1.08 |
| 9onj | 3.72 | 28 | 0 | 0 / 72 | 28 / 160 | 0.811 / 0.806 / 0.807 | 0.230 / 0.235 / 0.234 | 1.79 / 1.75 |

Reading (post hoc, not part of the pass rule): the DSR sits in the entries whose refined AlphaFold model is far from
the deposited one (C-alpha RMSD 8.6 - 15 A: 9zkw, 9syt, 9edr, 9u9j hold 413 of the 442) - domains or chains of the
prediction that the placement and refinement did not bring into their density. There the rule removes residues that
are, where they sit, unsupported; the error is the placement, and a trimmed model hides it. On the other 14 entries the
rule removed 1,033 residues with 29 DSR (2.8 %), loop recall 0.25 (the omitted loops it misses keep backbone density
above 0.2 of the median after refinement: refinement pulls them into the edge of neighbouring density or noise).
Trimming the start before refinement (arm before) removed more modelled residues (0.311) and gained CC_mask / Q only
where the start was misplaced (9y2a, 9qww, 9zkw: a smaller model refines more freely). The trimmed subset's CC_mask is
within 0.01 of the full refined model's in every entry; its mean Q rises because low-Q residues leave the mean.

Verdict: fails the pre-registered rule; per the protocol's reading (bar 1 not met) the option ships off, with the
numbers in its help. Not proposed as a default.

## Run notes

- <host>, GPU 3 only (GPUs 0 - 2 busy at the start). Frozen code: git archive of 655c131e into
  <work>/code; venv there (bg env + mrcfile, zstandard, tifffile, imagecodecs).
- Order kept: dev refinements and features, `develop`, rule committed (e954eadb) and pushed, then held-out features,
  trimstart, arm before, features, metrics, score (one script, logs/held.log). The held-out arm R refinements ran
  before the rule was frozen (they do not depend on it); no held-out feature was computed before e954eadb.
- Records: records/data/residue-trim.json (held-out and development scores, metrics).

## Report instead of trimming (decided after the held-out result)

Trimming is not shipped. RefineModel / ModelValidate report low-density stretches instead (the same measure and runs as
the frozen rule, nothing removed) and flag possible misplacement: a chain of >= 50 residues with >= 25 % of its residues
in low-density stretches.

**Misplacement threshold, chosen on the development entries only** (scripts/residue_trim_misplace.py, frozen in
its rule file and committed before the held-out table was computed; public copy
records/data/residue-trim-misplace-rule.json).
Truth: an entry is misplaced when some chain of >= 50 residues has >= 20 % of its C-alphas > 5 A from the deposited ones.
Development: 9odm, 9qo0, 9jrg misplaced. Grid: share of a chain's residues in low-density stretches, or in stretches of
>= 20 residues, at 0.10 - 0.40; choice by entry-level hits minus false alarms, then chain-level TP minus FP, then the
larger threshold. Chosen: share >= 0.25 - development 2 of 3 misplaced entries flagged, 0 of 9 false alarms (chains: 2
true, 1 false - 9qo0 L, well placed at 44 % low density). 9jrg is missed: its four chains are 6 - 13 A off but sit in
density (shares 0.01 - 0.04), which no density measure can see. The distribution of the measure overlaps: 9y08's
well-placed chains carry 17 - 22 % (predicted regions the map does not show).

Disclosure: before this threshold was chosen, the held-out trim study had shown each held-out entry's removed count and
C-alpha RMSD (the four misplaced entries were named from them). The held-out per-chain shares were not computed before
the freeze.

**Held-out result** (threshold frozen in 64549150 before this table; records/data/residue-trim-misplace-heldout.json):

| entry | flagged | chains flagged (share in stretches, share of C-alphas > 5 A off) | max chain share | CA RMSD (A) |
|---|---|---|---|---|
| 9syt (misplaced) | yes | D 0.40 / 0.28, E 0.51 / 0.28, F 0.55 / 0.28 | 0.554 | 15.1 |
| 9edr (misplaced) | yes | C 0.31 / 1.00 | 0.306 | 9.85 |
| 9zkw (misplaced) | no | - | 0.036 | 15.0 |
| 9u9j (misplaced) | no | - | 0.105 | 8.61 |
| 10ay | yes (false alarm) | A 0.46 / 0.00, D 0.46 / 0.00 | 0.457 | 0.56 |
| other 13 | no | - | <= 0.195 | 0.43 - 6.28 |

Against the four entries named misplaced: **2 of 4 flagged, 1 false alarm of 14** (10ay: two chains whose predicted
termini - 200 of 214 omitted terminal residues fall in stretches - the map does not show; placed correctly). By the
development truth rule 9qww (6.3 A, one chain 20 % off) is a fifth misplaced entry, not flagged: 2 of 5, 1 of 13.
Chains (>= 50 residues): 4 true, 2 false, 5 missed, 62 correct negatives. 9zkw and 9u9j are missed as 9jrg was in
development: their misplaced parts sit in density.

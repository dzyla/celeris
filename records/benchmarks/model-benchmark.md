# Atomic-model job types on 19 EMDB entries of seven kinds (maturity plan step 3)

Question: do FitModel, ModelFromSequence, RefineModel and ModelValidate meet the alpha bar of
the development plan (three or more public data sets of different kinds, scored against a deposited model,
not the program's own numbers; a likely wrong result carries a warning), and where do they fail? Script
`scripts/model_benchmark.py` (draw, data, projects, jobs, scoring, analysis) with `scripts/modelrefine_heldout.py`
(starts, Phenix runs, external scoring), `scripts/seqmodel_eval.py` and `scripts/validation_benchmark.py`; record
`records/data/model-benchmark-2026-11-21.json`.

## Protocol (fixed 2026-11-21, committed before the draw and before any scored run)

Nothing below is changed after results are seen. An entry or run that cannot be done stays listed with its reason;
a slot left empty by the draw stays empty. Only a pure input / output bug of the harness (a reader or writer that
loses or corrupts data) may be fixed during the runs; it is then recorded under "Run notes" and the affected runs are
repeated. A Celeris bug found by the runs is a result: the runs keep the frozen code, the bug is fixed separately on
the branch with a test and listed under "Bugs".

### Frozen code

- Celeris: the `celeris` package at this protocol's commit (branch model-benchmark, from main dee9db33), copied by
  `git archive` to the workstations before the draw, used unchanged for every run; jobs at their defaults (the
  settings versions of that commit: RefineModel 4).
- Phenix 2.1-6048 (the workstation install) for real_space_refine and every external score.

### Selection rule

- RCSB Search API on the day of the draw: `exptl.method` ELECTRON MICROSCOPY, `em_experiment.reconstruction_method`
  SINGLE PARTICLE, `resolution_combined` 2.0 - 4.5 A, deposited atoms 2,000 - 40,000, initial release 2026-05-01 to
  2026-08-31 (both included). The window ends before the held-out refinement test's (2026-09-01 on), and no entry in it
  was used to develop the model code (exclusions below in any case).
- Two resolution bins: fine 2.0 - 3.2 A (3.2 excluded), coarse 3.2 - 4.5 A (both included).
- Categories, drawn in this order, each slot from its pool and bin:

  | Category | Slots (pool, bin) | Pool (RCSB attributes, besides the above) |
  |---|---|---|
  | symmetric | C3 fine; high coarse; high fine | `em_single_particle_entity.point_symmetry` = C3; "high" = C3 - C14, D2 - D8, T, O |
  | protein-DNA | fine; coarse | >= 1 DNA and >= 1 protein entity |
  | protein-RNA | fine; coarse | >= 1 RNA, >= 1 protein, no DNA entity |
  | glycoprotein | O-link fine; coarse; fine | >= 1 branched (oligosaccharide) entity; "O-link": the deposited mmCIF has a covalent `_struct_conn` from Ser OG / Thr OG1 to C1 of a saccharide (`_chem_comp.type`; read for at most 300 candidates of the pool, then the slot is empty) |
  | modified residue + ligand | fine; coarse | a polymer entity with a `non_standard_monomer` feature (`rcsb_polymer_entity_feature_summary.type`; a code other than UNK in its sequence) and >= 1 non-polymer entity |
  | membrane | fine; coarse; fine; coarse | `pdbx_keywords` contains MEMBRANE PROTEIN; protein only |
  | soluble | fine; coarse; fine; coarse | protein only; `pdbx_keywords` without MEMBRANE PROTEIN; no branched entity |

  20 slots. A pool's ids are sorted, permuted by `numpy.random.default_rng(20261121 + 100 x category index + 10 x pool
  index + bin index)` and taken in that order.
- Passed over, with the reason recorded: an id named anywhere in the repository (docs, development notes, scripts, tests,
  celeris: every 4-character token starting with a digit, an over-count) or in the ids-only list of the 1,050
  clashscore entries (kept privately, as before); an EMDB map named in the repository; related (the held-out test's
  rule: deposition group, primary citation, or a 95 % cluster / UniProt accession with a shared author) to an entry of
  the earlier model records (first and held-out refinement benchmarks, side-chain held-out test, DensityModify vs Phenix,
  model from sequence, validation agreement) or to an earlier pick of this draw; the first benchmark's rule (exactly one
  EMDB map, one model, >= 5 atoms per residue, box <= 400 px); no half maps.
- Amendment before any download (2026-11-21): the first run of the draw stopped at the fifth category, the search
  refusing `entity_poly.nstd_monomer` ("search is not enabled"); the pool query now uses the feature summary above
  (the sequence check is unchanged) and the draw was run again from the start with the same seed (the first four
  categories' picks repeat).
- Second amendment before any download (2026-11-21): the O-link test as first written ("C1 of a non-standard
  residue") took 9Z4H for its covalent palmitoleoyl ester on a Wnt5a serine (PAM), not a sugar. The test now requires
  the partner to be a saccharide by its `_chem_comp.type`, as the category intends, and the draw was run again from the
  start with the same seed. Seen at the same time, not changed: the soluble rule (keywords) lets membrane transporters
  through whose keywords say TRANSPORT PROTEIN (21FJ, 9RHE); they are reported as membrane proteins under "The list".
- The map's point group is the deposition's (`point_symmetry`), stated to ImportMap as a user would; Celeris never
  detects it.

### Arms

Every entry gets one project with two ImportMap jobs: the deposited map with its half maps, point group and reported
resolution, and the same mirrored (`flip_hand`). Jobs run through the project queue at their defaults, each in its own
process, its GPU from the machine's ledger.

**A. RefineModel vs phenix.real_space_refine.** Starts (`modelrefine_heldout.py prep` / `afstart`, unchanged: first
conformer, no hydrogens, 5-letter CCD residues left out for both programs; the AlphaFold DB start as in
model-refine-heldout.md, coverage >= 50 % of the protein residues):

| Start | Map refined against | Note |
|---|---|---|
| `half1_af` | half map 1 | AlphaFold DB models placed per chain on the deposited CAs; primary |
| `half1_p1.0` | half map 1 | deposited model perturbed (1 A smooth + 0.15 A per atom, seed 1); primary when there is no AlphaFold DB start |
| `p1.0` | full map | the same start |

Celeris: the RefineModel job (`model` = the start file, `use_half` 1 for half-map starts, the entry's resolution;
every other setting at its default - morph auto, side-chain building on). Phenix: `phenix.real_space_refine <start>
<map> resolution=<d> nproc=8`, defaults, no restraint files made for ligands (a refusal is a Phenix failure with its
reason). Limits: 4 h per RefineModel job, 6 h per Phenix run. Scoring for both programs' models and for each half-map
start: `modelrefine_heldout.py score` (phenix.molprobity, phenix.map_correlations against full map and both halves,
cctbx Q-score, phenix.mtriage FSC against each half averaged over 1/(2d) - 1/d, C-alpha RMSD to the deposited model).

Per-entry verdict on the primary start: **pass** when free FSC (against half 2) >= Phenix's - 0.005, MolProbity score
<= Phenix's + 0.10, and Ramachandran outliers <= Phenix's + 0.5 percentage points. A RefineModel job that fails or
whose model cannot be scored is a fail. A run Phenix refuses is **excluded** from the denominator (listed, with
Celeris's numbers). The same rule is reported for every start (for `p1.0` with full-map CC_mask, tolerance 0.005), and
the paired medians with 95 % bootstrap intervals (entries resampled, 10,000, seed 20261117) as in the held-out test,
descriptive. **Rule A: pass on >= 2/3 of the entries in the denominator** (not decided if more than a third are
excluded). Warning bar: every half-map run whose free FSC falls more than 0.01 below its start's carries a warning in
its job summary.

**B. FitModel placement, both hands.** Global search, `check_hand` on, `sym` auto (the stated point group); the
start moved by a seeded uniform random rotation about its centroid and up to 10 A. Runs: the whole deposited model
(the `dep` start) with copies 1 into the map and into the mirrored map; each polymer entity with >= 50 modelled
residues (protein) or >= 20 nucleotides (DNA / RNA), the 4 largest, as its first chain alone, copies auto, into the
map. Correct: C-alpha (P) RMSD to the deposited model <= 2 A on residues matched by number (a whole placement onto a
symmetry-equivalent position counts; each placed copy assigned to a deposited chain of its entity, Hungarian). In the
mirrored map a correct run reports the hand flipped and puts the model back in the deposited frame. **Rule B: whole
placement correct and the hand called correctly in all 40 runs; >= 90 % of the deposited copies of the probed
entities placed correctly (pooled); no job with a wrong placement (> 2 A) without a warning in its summary.**

**C. ModelFromSequence.** `scripts/seqmodel_eval.py` (the library calls of the job: order joint, morph on, z_min 5,
gap_min 1, pLDDT 70) on the full map, the deposited protein entities as the FASTA (RCSB), structures found by
seqfind (AlphaFold DB, first hit), the stated point group. Counts (that script's rules): fragments placed correctly
(C-alpha RMSD <= 3 A to a deposited chain of the entity), placed, asked (placeable fragment copies). **Rule C: pooled
precision (correct / placed) >= 0.90**; recall and residues within 3 A reported. Entries without a structure found are
listed.

**D. ModelValidate vs Phenix and the wwPDB report.** `scripts/validation_benchmark.py` on the deposited models in the
deposited maps (EMDB primary contour, reported resolution; Phenix 2.1 commands as that script's, CaBLAM where the
install has it), its metrics and tolerances, plus all-atom clashscore against MolProbity's (tolerance 0.5). **Rule D:
CC_mask (0.02), Q-score (0.02, wwPDB), Ramachandran favoured (0.5 %), Ramachandran outliers (0.5 %), rotamer outliers
(0.5 %) and clashscore (0.5) each within tolerance on >= 90 % of the entries with both numbers.** Other metrics
reported.

**E. Symmetric maps through DensityModify.** For the symmetric entries: a DensityModify job on the ImportMap job, then
FitModel of each probe chain (as in B, copies auto) and a ModelFromSequence job (the FASTA, find on) on its map.
**Rule E: both jobs read the stated point group from the DensityModify map (their summary `sym`), and FitModel places
as many copies correctly as on the deposited map.**

### Reading

A job type moves to alpha when its rule holds (RefineModel: A; FitModel: B and E; ModelFromSequence: C and E;
ModelValidate: D) and the failures are listed. A rule that fails leaves the type experimental, with the failures as
the gap. No default is changed on these results without a rule fixed before further runs.

## The list

Drawn 2026-11-21 (third run of the draw, after the two amendments above; `records/data/model-benchmark-list-2026-11-21.json`
keeps the pools' sizes and every entry passed over with its reason). 19 entries: the O-link slot is empty - none of
the 129 glycoproteins of its pool (2.0 - 3.2 A) has a sugar on a Ser / Thr in its deposited model, so **O-linked
glycans are not tested**. 151 candidates were passed over (55 glycoproteins without an O-linked sugar, 24 traces under
5 atoms per residue, 40 boxes over 400 px, 19 related to an earlier entry or pick, 12 named in the repository or the
ids-only list, 2 without half maps, 1 with UNK as its only non-standard monomer).

| Category | PDB | Map | Res (A) | Bin | Point group | Atoms | Box | Released | Also | Title |
|---|---|---|---|---|---|---|---|---|---|---|
| symmetric | 9TCC | EMD-55790 | 3.11 | fine | C3 | 25863 | 256 | 2026-07-22 | ligands | African Horse Sickness Virus serotype 4 VP2 homotrimer |
| symmetric | 32ZB | EMD-59280 | 3.24 | coarse | C6 | 10656 | 336 | 2026-08-19 | ligands | native, mature HERV-K hexameric capsomer |
| symmetric | 37XD | EMD-78594 | 2.62 | fine | D5 | 15200 | 256 | 2026-08-19 | ligands | GTP cyclohydrolase I from Candida albicans |
| protein-DNA | 9WQ7 | EMD-66161 | 2.72 | fine | C1 | 33146 | 320 | 2026-06-24 | DNA, RNA, ligands | yeast Pol II-Elf1 complex with a cisplatin interstrand cross-link |
| protein-DNA | 9WDW | EMD-65908 | 3.36 | coarse | C1 | 31184 | 400 | 2026-08-26 | DNA, ligands | helicase DruE of the Druantia anti-phage system |
| protein-RNA | 24ND | EMD-69684 | 2.68 | fine | C1 | 25339 | 384 | 2026-05-27 | RNA, ligands | DRT4 homohexamer with dGTP, ssRNA (local refinement) |
| protein-RNA | 9YPF | EMD-73296 | 3.5 | coarse | C1 | 13114 | 300 | 2026-06-10 | RNA, ligands | S. aureus YhaM D193A hexamer, hairpin RNA substrate |
| glycoprotein | 9Q3X | EMD-72216 | 3.64 | coarse | C3 | 25890 | 400 | 2026-05-27 | N-glycans, ligands | HIV Env trimer with rhesus 1G3 and PGT121 Fabs |
| glycoprotein | 9U4O | EMD-63852 | 2.77 | fine | C1 | 6587 | 240 | 2026-06-17 | N-glycans, ligands | human ACE2 with the RacCS20637 RBD |
| modified residue + ligand | 9KOF | EMD-62474 | 3.07 | fine | C1 | 13225 | 288 | 2026-06-17 | M3L, ligands | human PRC2 with SAH and an H3K27me3 peptide |
| modified residue + ligand | 9PU5 | EMD-71869 | 3.5 | coarse | C2 | 14466 | 300 | 2026-05-27 | DAL, MEA, ETA (DAMGO), ligands | human MOR-Gi1 with DAMGO |
| membrane | 9Z22 | EMD-73760 | 2.58 | fine | C1 | 29372 | 384 | 2026-06-10 | ligands | human TRPM4 with EGTA and NC1 |
| membrane | 9VNA | EMD-65205 | 3.25 | coarse | C1 | 25044 | 320 | 2026-07-01 | ligands | TRP melastatin channel, desensitized state |
| membrane | 32QB | EMD-59066 | 2.85 | fine | C1 | 5248 | 300 | 2026-08-19 | ligands | S. cerevisiae Erv14-Qdr2 complex |
| membrane | 9RMK | EMD-54064 | 3.3 | coarse | C1 | 5679 | 282 | 2026-07-08 | ligands | O-oligosaccharyl transferase PglL from N. meningitidis |
| soluble (rule) | 21FJ | EMD-67627 | 3.18 | fine | C1 | 3863 | 192 | 2026-05-20 | - | DddT, closed substrate-free (a membrane transporter) |
| soluble | 9XA3 | EMD-66675 | 3.54 | coarse | C6 | 11679 | 400 | 2026-07-22 | - | phage T4 tail tube protruding part, post-contraction |
| soluble | 9Q0M | EMD-72099 | 3.1 | fine | D2 | 21868 | 256 | 2026-06-03 | ligands | PPAT-NUDT5 complex with AMP |
| soluble (rule) | 9RHE | EMD-53967 | 3.5 | coarse | C1 | 4550 | 248 | 2026-06-17 | - | NhaA, inward-facing apo (a membrane transporter) |

By kind: 6 membrane proteins (4 + 21FJ, 9RHE; 9PU5 is a GPCR complex in the modified-residue slot), 7 entries with a
point group of order >= 3 (C3 x 2, C6 x 2, D5, D2) plus one C2, 2 protein-DNA (one also with RNA), 2 protein-RNA, 2
N-glycosylated, 2 with modified residues, ligands in 15. The drawn resolutions are 2.58 - 3.64 A: nothing finer than
2.58 A came up, and nothing coarser than 3.64 A, so the ends of the 2 - 4.5 A range are not covered.


## Results

Run 2026-11-21 with the frozen code (the package at 0a2b14ef, which equals the protocol commit's; only scripts
changed in between). Per-run values, every job's warnings and the descriptive checks below are in
`records/data/model-benchmark-2026-11-21.json`.

### Verdict by the rules

| Arm | Rule | Result | Met |
|---|---|---|---|
| A. RefineModel vs Phenix | pass on >= 2/3 of the entries (primary start) | 15 of 18 (9Q3X excluded: Phenix refused both perturbed starts, "unable to determine the linking chiral atoms" of the glycans); 0 half-map runs worse than their start without a warning | yes |
| B. FitModel | 40 / 40 whole placements and hands; >= 90 % of probe copies; no wrong placement without a warning | whole 35 / 38 (wrong: 32ZB as deposited, 9XA3 both hands), hand 38 / 38; copies 75 / 98 (0.77); 4 jobs with a wrong placement and no warning | no |
| C. ModelFromSequence | pooled precision >= 0.90 | 89 / 100 = 0.89 (recall 89 / 115 = 0.77); 5 of 19 entries placed nothing | no |
| D. ModelValidate | 6 primary metrics within tolerance on >= 90 % | CC_mask 17 / 17, Q 19 / 19, Rama favoured 19 / 19, Rama outliers 19 / 19, rotamer outliers 18 / 19, clashscore 19 / 19 | yes |
| E. Symmetric maps via DensityModify | both jobs read the stated point group; FitModel copies kept | FitModel read C3 / C6 / D5 and placed as on the deposited map (3 / 3, 0 / 6, 10 / 10); ModelFromSequence read C6 / D5, and on 9TCC could not run (no structure found), so the rule cannot be met as written | no |

Reading (protocol): **RefineModel** (A) and **ModelValidate** (D) meet their rules; **FitModel** (B, E) and
**ModelFromSequence** (C, E) do not and stay experimental, with the failures below as the gap. 38 whole-model runs
= 19 entries x 2 hands (the protocol's 40 assumed 20 entries).

### A. RefineModel

- Paired over the 15 AlphaFold DB starts (half map 1, scored on half map 2): free FSC 0.615 vs 0.533, median
  difference +0.063 (95 % CI +0.022 to +0.103), Celeris higher on 15 of 15; MolProbity -0.49 (-0.91 to -0.09),
  clashscore -7.4; Ramachandran outliers no detectable difference (Celeris worse on 5, better on 3). Bonds and angles
  looser (0.0077 A / 1.21 deg vs 0.0038 A / 0.78 deg) and the work - free gap larger (+0.005), as in the held-out test.
  Perturbed starts against half map 1 (14 paired): free FSC +0.031 (+0.022 to +0.054); full map (14 paired): CC_mask
  +0.031 (+0.014 to +0.054), MolProbity -0.58.
- The three fails: **9Z22** and **9PU5** - their deposited half maps are of the other hand than the full map (the
  halves' mean correlates with the map at 0.22 / 0.18 as deposited, 0.56 / 0.49 mirrored along z; the other 17
  entries 0.15 - 0.94 as given, -0.02 - 0.26 mirrored), so every half-map run on them refined into noise: free FSC
  0.18 / 0.06 (9Z22) and 0.16 / 0.09 (9PU5) for Celeris / Phenix. Celeris's morph (auto) then moved multi-chain
  rigid bodies by 20 - 80 A (9Z22 `half1_af`: 2-domain bodies 58 / 46 A; C-alpha RMSD to the deposited model 8.1 ->
  55 A; 9PU5 `half1_p1.0` 1.0 -> 22 A), Ramachandran outliers 4.9 - 6.6 %; Phenix stayed near its start (8.1 A).
  Every such run carried warnings ("map-model correlation near the atoms 0.09 ... frame, hand?", the Ramachandran and
  clash warnings). The same entries against the full map (`p1.0`) pass (9Z22 C-alpha 0.36 A, MolProbity 0.98).
  **21FJ** (`half1_af`): free FSC 0.642 vs 0.631, MolProbity 1.53 vs 1.11 (rotamer outliers 1.8 vs 0.3 %,
  clashscore 6.1 vs 3.2).
- Nucleic acids, glycans, modified residues: the AlphaFold DB start holds protein only, so these are refined only from
  the perturbed starts, and Phenix refused most of those (9WQ7: cisplatin's Pt; 24ND: dGTP, 186 atoms "unknown
  nonbonded energy type"; 9KOF: "unknown charge" in the peptide; 9PU5: DAMGO's MEA / ETA; 9Q3X: glycan links). Celeris
  completed all of them: e.g. 9WQ7 `half1_p1.0` free FSC 0.366 -> 0.627, MolProbity 4.56 -> 1.24, C-alpha 1.03 ->
  0.37 A; 24ND 0.396 -> 0.622, 0.27 A; 9Q3X (N-glycans) 0.547 -> 0.686, 0.65 A; 9KOF (M3L) MolProbity 4.82 -> 1.86,
  0.79 A; residues without a library entry (CPT, DGT, MEA, ETA) were restrained to their input geometry and said so.
  Pt has no electron scattering factors in Celeris (modelled as carbon, warned). These are against the start, not
  against Phenix.

### B. FitModel

- Hands: every whole-model run called the hand correctly (38 / 38), including both 9XA3 runs.
- Wrong whole placements: **32ZB** (HERV-K capsomer, C6) in the map as deposited: cc 0.32, 94 A from the deposited
  position, warned ("correlates poorly", chains absent). The miss depends on the start orientation: of four starts at
  the default grid two were right (the deposited orientation 0.29 A, seed 2 0.55 A) and two wrong (the benchmark's,
  seed 3, both cc 0.32 at the same wrong pose and confidence "unique"); the mirrored run found it (0.01 A). **9XA3**
  (phage T4 tail-tube part, C6): both hands placed onto another copy in the tube (122 / 75 A off; CC_mask 0.75 vs the
  deposited model's 0.85 in the same map), warned ("6 placements ... fit about as well").
- Copies (copies auto, one probe chain per entity): 75 of 98 deposited copies placed correctly. Missed copies:
  32ZB 0 / 6 (19 placements, all wrong, warned), 9XA3 0 / 9 (warned), 9YPF 1 / 6 and 9WDW 1 / 2 (under-placed, no wrong
  placement), 32QB chain B (0 / 1, CC_mask 0.06 vs 0.88 deposited, warned), 9RHE chain A. Wrong placements without a
  warning (the rule's silent failures): **9Q3X** chain D (a fourth copy of a Fab chain, CC_mask 0.43 vs 0.58 for the
  three right ones), **21FJ** chain A (a second copy with CC_mask 0.767, equal to the deposited chain's: probably
  density the deposited model leaves out), **9RHE** chain A (56 A off, CC_mask 0.66 vs 0.86 deposited) and chain C (an
  extra copy).

### C. ModelFromSequence

- 14 entries placed something: 89 correct (<= 3 A), 11 wrong, 115 asked. Wrong: 9Q3X 3 (HIV Env with Fabs: no
  structure for 3 of 6 entities, residues within 3 A 0.07), 9VNA 4 (a 34-residue piece placed by the link search at
  5.6 A, z 4.7 - 4.9), 9RHE 2 (antibody Fv chains given mouse models of 74 - 86 % identity; NhaA placed off), 9Z22 1,
  32QB 1.
- No placement at all: 9TCC and 9XA3 (no AlphaFold DB or computed model), 9WDW (the only hit covered 2 % of the
  sequence, identity 0.21, and was taken), **9KOF and 9PU5: the job's bug** - a peptide under 10 residues in the FASTA
  (the H3K27me3 tail; DAMGO) stopped the whole job (fixed on the branch, see Bugs; with the fix, descriptive and not
  in the rule: 9KOF 8 / 8 placed correctly of 13 asked, 9PU5 4 of 6 correct of 10 asked - its 2 wrong would keep the
  pooled precision under 0.90).

### D. ModelValidate

Primary metrics agree with Phenix 2.1 and the wwPDB report on every entry but one (21FJ rotamer outliers 4.39 vs
3.41 %). map_model_cc refused 9U4O and 9PU5 (charged O1- atoms). Outside the rule: Rama-Z agrees within 0.5 on 11 /
19 (helix 9 / 19, sheet 7 / 16, loop 4 / 19), C-beta deviations 15 / 19, mtriage FSC 0.5 masked 15 / 18 (unmasked 9 /
18, with differences of tens of A where the curve does not cross 0.5), backbone atom inclusion 17 / 19. CaBLAM is not
in this Phenix install (not compared).

### E. Symmetric maps through DensityModify

The DensityModify maps of the three symmetric entries read their stated point group (C3, C6, D5) through
`voltools.map_symmetry`; FitModel used it and placed as on the deposited map; ModelFromSequence used it on 32ZB and
37XD (37XD 10 / 10 chains; 32ZB 2 of 6 chains vs 3 on the deposited map). 9TCC's ModelFromSequence job stopped for
lack of a structure, so the symmetric-map path of that job was not exercised on a C3 map.

### Tables

#### Per entry

| Entry | Category | Res (A) | PG | A: start | A: free FSC C / P | A: MolProbity C / P | A: Rama out % C / P | A | B: whole / mirror RMSD (A) | B: copies correct / deposited | C: correct / placed / asked | D: primary within tol |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 9TCC | symmetric | 3.11 | C3 | half1_p1.0 | 0.535 / 0.506 | 1.89 / 2.18 | 0.10 / 0.10 | pass | 0.07 / 0.08 | 3 / 3 | - / - / - | 6 / 6 |
| 32ZB | symmetric | 3.24 | C6 | half1_af | 0.435 / 0.388 | 1.77 / 1.75 | 0.00 / 0.00 | pass | 94.37 / 0.01 | 0 / 6 | 6 / 6 / 12 | 6 / 6 |
| 37XD | symmetric | 2.62 | D5 | half1_af | 0.431 / 0.409 | 1.20 / 2.22 | 0.00 / 0.00 | pass | 0.04 / 0.04 | 10 / 10 | 10 / 10 / 10 | 6 / 6 |
| 9WQ7 | protein-DNA | 2.72 | C1 | half1_af | 0.615 / 0.535 | 1.15 / 2.07 | 0.05 / 0.05 | pass | 0.01 / 0.01 | 4 / 4 | 16 / 16 / 17 | 6 / 6 |
| 9WDW | protein-DNA | 3.36 | C1 | half1_p1.0 | 0.716 / 0.681 | 1.17 / 2.10 | 0.00 / 0.03 | pass | 0.01 / 0.01 | 2 / 3 | - / - / - | 6 / 6 |
| 24ND | protein-RNA | 2.68 | C1 | half1_af | 0.597 / 0.585 | 1.11 / 2.02 | 0.20 / 0.20 | pass | 0.00 / 0.00 | 6 / 6 | 6 / 6 / 6 | 6 / 6 |
| 9YPF | protein-RNA | 3.5 | C1 | half1_af | 0.636 / 0.533 | 1.21 / 1.86 | 0.20 / 0.39 | pass | 0.01 / 0.01 | 2 / 7 | 9 / 9 / 9 | 6 / 6 |
| 9Q3X | glycoprotein | 3.64 | C3 | half1_p1.0 | - / - | - / - | - / - | excluded: Phenix: Unable to determine the linking chiral atoms for atom groups group 1 | 0.01 / 0.01 | 12 / 12 | 2 / 5 / 9 | 6 / 6 |
| 9U4O | glycoprotein | 2.77 | C1 | half1_af | 0.684 / 0.620 | 0.95 / 1.44 | 0.00 / 0.00 | pass | 0.03 / 0.03 | 2 / 2 | 1 / 1 / 1 | 5 / 5 |
| 9KOF | modified residue + ligand | 3.07 | C1 | half1_af | 0.479 / 0.358 | 1.79 / 2.03 | 0.06 / 0.00 | pass | 0.10 / 0.10 | 4 / 4 | - / - / - | 6 / 6 |
| 9PU5 | modified residue + ligand | 3.5 | C2 | half1_af | 0.163 / 0.086 | 1.93 / 1.78 | 0.28 / 0.00 | fail (molprobity) | 0.12 / 0.13 | 8 / 8 | - / - / - | 5 / 5 |
| 9Z22 | membrane | 2.58 | C1 | half1_af | 0.182 / 0.063 | 3.18 / 2.27 | 4.90 / 0.40 | fail (molprobity, rama) | 0.02 / 0.02 | 4 / 4 | 15 / 16 / 16 | 6 / 6 |
| 9VNA | membrane | 3.25 | C1 | half1_af | 0.688 / 0.359 | 1.49 / 2.85 | 0.41 / 1.51 | pass | 0.06 / 0.05 | 4 / 4 | 12 / 16 / 16 | 6 / 6 |
| 32QB | membrane | 2.85 | C1 | half1_af | 0.630 / 0.496 | 1.03 / 1.57 | 0.16 / 0.00 | pass | 0.02 / 0.01 | 1 / 2 | 2 / 3 / 5 | 6 / 6 |
| 9RMK | membrane | 3.3 | C1 | half1_af | 0.648 / 0.622 | 1.12 / 1.32 | 0.00 / 0.00 | pass | 0.01 / 0.01 | 2 / 2 | 2 / 2 / 2 | 6 / 6 |
| 21FJ | soluble | 3.18 | C1 | half1_af | 0.642 / 0.631 | 1.53 / 1.11 | 0.00 / 0.00 | fail (molprobity) | 0.07 / 0.08 | 1 / 1 | 0 / 0 / 1 | 5 / 6 |
| 9XA3 | soluble | 3.54 | C6 | half1_p1.0 | 0.511 / 0.483 | 1.93 / 2.02 | 0.07 / 0.00 | pass | 121.91 / 75.23 | 0 / 9 | - / - / - | 6 / 6 |
| 9Q0M | soluble | 3.1 | D2 | half1_af | 0.798 / 0.778 | 1.23 / 1.32 | 0.04 / 0.00 | pass | 0.34 / 0.32 | 8 / 8 | 8 / 8 / 8 | 6 / 6 |
| 9RHE | soluble | 3.5 | C1 | half1_af | 0.607 / 0.556 | 0.85 / 1.75 | 0.00 / 0.27 | pass | 0.06 / 0.05 | 2 / 3 | 0 / 2 / 3 | 6 / 6 |

#### A. RefineModel vs Phenix

Primary: 15 of 18 entries pass (rule: >= 2/3; met: True). By start: half1_af 12 / 15; half1_p1.0 13 / 14; p1.0 14 / 14. Runs worse than their start without a warning: 0.

| Run | Program | Reason |
|---|---|---|
| 9tcc_half1_af | Celeris | no start file |
| 9tcc_half1_af | Phenix | no start file |
| 9wq7_half1_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 3 |
| 9wq7_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 3 |
| 9wdw_half1_af | Celeris | no start file |
| 9wdw_half1_af | Phenix | no start file |
| 24nd_half1_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 186 |
| 24nd_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 186 |
| 9q3x_half1_af | Celeris | no start file |
| 9q3x_half1_af | Phenix | no start file |
| 9q3x_half1_p1.0 | Phenix | Unable to determine the linking chiral atoms for atom groups group 1 |
| 9q3x_p1.0 | Phenix | Unable to determine the linking chiral atoms for atom groups group 1 |
| 9kof_half1_p1.0 | Phenix | Unknown charge: "ATOM 3212 N ARG C 26 .*. N" |
| 9kof_p1.0 | Phenix | Unknown charge: "ATOM 3212 N ARG C 26 .*. N" |
| 9pu5_half1_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 2 |
| 9pu5_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 2 |
| 9xa3_half1_af | Celeris | no start file |
| 9xa3_half1_af | Phenix | no start file |

half1_af: paired medians (Celeris - Phenix), 95 % CI over entries

| Metric | Runs | Median Celeris | Median Phenix | Difference | 95 % CI | Celeris better / worse |
|---|---|---|---|---|---|---|
| Free FSC (half 2) | 15 | 0.615 | 0.533 | 0.063 | 0.022 to 0.103 | 15 / 0 |
| Free CC_mask (half 2) | 15 | 0.723 | 0.681 | 0.034 | 0.025 to 0.110 | 15 / 0 |
| Free Q (half 2) | 15 | 0.495 | 0.396 | 0.034 | 0.027 to 0.045 | 15 / 0 |
| FSC work - free | 15 | 0.020 | 0.012 | 0.005 | 0.001 to 0.011 | 1 / 14 |
| CC_mask (full map) | 15 | 0.832 | 0.716 | 0.087 | 0.048 to 0.118 | 13 / 2 |
| Q (full map) | 15 | 0.551 | 0.505 | 0.036 | 0.026 to 0.116 | 12 / 3 |
| MolProbity score | 15 | 1.21 | 1.78 | -0.49 | -0.91 to -0.09 | 11 / 4 |
| Clashscore | 15 | 3.19 | 12.22 | -7.38 | -9.99 to -4.32 | 14 / 1 |
| Rama outliers % | 15 | 0.05 | 0.00 | 0.00 | 0.00 to 0.04 | 3 / 5 |
| Rama favoured % | 15 | 98.21 | 97.66 | 0.52 | 0.01 to 1.02 | 12 / 2 |
| Rotamer outliers % | 15 | 1.32 | 1.53 | -0.37 | -1.33 to 0.90 | 8 / 6 |
| Rama-Z (whole) | 15 | -0.42 | 0.66 | -1.00 | -1.83 to -0.74 | - |
| RMS bonds (A) | 15 | 0.0077 | 0.0038 | 0.0039 | 0.0002 to 0.0049 | - |
| RMS angles (deg) | 15 | 1.21 | 0.78 | 0.46 | 0.39 to 0.56 | - |
| CA RMSD to deposited (A) | 15 | 1.28 | 1.68 | -0.09 | -1.29 to -0.06 | - |
| Wall time (s) | 15 | 69 | 241 | -209 | -325 to -136 | 15 / 0 |

half1_p1.0: paired medians (Celeris - Phenix), 95 % CI over entries

| Metric | Runs | Median Celeris | Median Phenix | Difference | 95 % CI | Celeris better / worse |
|---|---|---|---|---|---|---|
| Free FSC (half 2) | 14 | 0.644 | 0.565 | 0.031 | 0.022 to 0.054 | 14 / 0 |
| Free CC_mask (half 2) | 14 | 0.800 | 0.793 | 0.025 | 0.015 to 0.035 | 12 / 2 |
| Free Q (half 2) | 14 | 0.500 | 0.464 | 0.023 | 0.020 to 0.032 | 14 / 0 |
| FSC work - free | 14 | 0.023 | 0.016 | 0.005 | 0.000 to 0.012 | 3 / 11 |
| CC_mask (full map) | 14 | 0.818 | 0.740 | 0.082 | 0.045 to 0.112 | 13 / 1 |
| Q (full map) | 14 | 0.569 | 0.546 | 0.031 | 0.022 to 0.046 | 12 / 2 |
| MolProbity score | 14 | 1.29 | 2.06 | -0.50 | -0.84 to -0.29 | 13 / 1 |
| Clashscore | 14 | 4.64 | 8.54 | -5.46 | -8.17 to -2.30 | 13 / 1 |
| Rama outliers % | 14 | 0.06 | 0.07 | 0.00 | -0.04 to 0.00 | 5 / 3 |
| Rama favoured % | 14 | 97.92 | 95.56 | 1.62 | 1.12 to 2.57 | 13 / 1 |
| Rotamer outliers % | 14 | 1.31 | 2.02 | -0.70 | -0.83 to 0.16 | 9 / 4 |
| Rama-Z (whole) | 14 | -0.90 | -0.29 | -0.62 | -1.10 to 0.25 | - |
| RMS bonds (A) | 14 | 0.0091 | 0.0037 | 0.0053 | 0.0035 to 0.0083 | - |
| RMS angles (deg) | 14 | 1.24 | 0.88 | 0.36 | 0.32 to 0.51 | - |
| CA RMSD to deposited (A) | 14 | 0.47 | 0.57 | -0.11 | -0.14 to 0.01 | - |
| Wall time (s) | 14 | 63 | 259 | -200 | -319 to -119 | 14 / 0 |

p1.0: paired medians (Celeris - Phenix), 95 % CI over entries

| Metric | Runs | Median Celeris | Median Phenix | Difference | 95 % CI | Celeris better / worse |
|---|---|---|---|---|---|---|
| CC_mask (full map) | 14 | 0.855 | 0.828 | 0.031 | 0.014 to 0.054 | 14 / 0 |
| Q (full map) | 14 | 0.619 | 0.610 | 0.020 | 0.014 to 0.034 | 12 / 2 |
| MolProbity score | 14 | 1.19 | 1.82 | -0.58 | -0.74 to -0.39 | 14 / 0 |
| Clashscore | 14 | 2.67 | 7.39 | -4.87 | -6.51 to -2.73 | 14 / 0 |
| Rama outliers % | 14 | 0.00 | 0.07 | -0.02 | -0.12 to 0.00 | 7 / 3 |
| Rama favoured % | 14 | 98.15 | 96.56 | 1.77 | 1.20 to 2.32 | 14 / 0 |
| Rotamer outliers % | 14 | 0.98 | 1.59 | -0.94 | -1.32 to 0.17 | 10 / 4 |
| Rama-Z (whole) | 14 | -0.94 | -0.20 | -1.08 | -1.78 to -0.49 | - |
| RMS bonds (A) | 14 | 0.0087 | 0.0035 | 0.0054 | 0.0045 to 0.0061 | - |
| RMS angles (deg) | 14 | 1.25 | 0.80 | 0.45 | 0.36 to 0.53 | - |
| CA RMSD to deposited (A) | 14 | 0.36 | 0.47 | -0.07 | -0.12 to -0.05 | - |
| Wall time (s) | 14 | 57 | 257 | -229 | -369 to -128 | 14 / 0 |

#### B. FitModel

Whole model correct 35 / 38 runs, hand called correctly 38 / 38; probe copies correct 75 / 98 (0.765); jobs with a wrong placement and no warning: 4 (9q3x chain_D, 21fj chain_A, 9rhe chain_A, 9rhe chain_C). Rule met: False.

| Entry | Run | Probe (residues) | Placed | Correct | Deposited | Wrong | RMSD (A) | cc / other hand | Hand flipped | Confidence | Warnings |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 9TCC | whole | all (-) | 1 | True | - | - | 0.07 | 0.622 / 0.108 | False | unique | 0 |
| 9TCC | whole_mirror | all (-) | 1 | True | - | - | 0.08 | 0.622 / 0.108 | True | unique | 1 |
| 9TCC | chain_A | A (1046) | 3 | 3 | 3 | 0 | 0.07, 0.04, 0.09 | 0.604 / 0.128 | False | unique | 0 |
| 32ZB | whole | all (-) | 1 | False | - | - | 94.37 | 0.323 / 0.169 | False | unique | 4 |
| 32ZB | whole_mirror | all (-) | 1 | True | - | - | 0.01 | 0.741 / 0.168 | True | probable | 1 |
| 32ZB | chain_A | A (225) | 19 | 0 | 6 | 19 | 99.0, 51.51, 51.51, 51.53, 57.1, 99.0, 57.06, 57.04, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0, 99.0 | 0.421 / 0.224 | False | unique | 1 |
| 37XD | whole | all (-) | 1 | True | - | - | 0.04 | 0.713 / 0.204 | False | unique | 1 |
| 37XD | whole_mirror | all (-) | 1 | True | - | - | 0.04 | 0.713 / 0.204 | True | unique | 2 |
| 37XD | chain_A | A (189) | 10 | 10 | 10 | 0 | 0.16, 0.14, 0.12, 0.12, 0.15, 0.15, 0.14, 0.12, 0.11, 0.15 | 0.705 / 0.219 | False | unique | 1 |
| 9WQ7 | whole | all (-) | 1 | True | - | - | 0.01 | 0.793 / 0.104 | False | unique | 1 |
| 9WQ7 | whole_mirror | all (-) | 1 | True | - | - | 0.01 | 0.793 / 0.104 | True | unique | 2 |
| 9WQ7 | chain_A | A (1424) | 1 | 1 | 1 | 0 | 0.05 | 0.777 / 0.101 | False | unique | 0 |
| 9WQ7 | chain_B | B (1183) | 1 | 1 | 1 | 0 | 0.04 | 0.779 / 0.158 | False | unique | 0 |
| 9WQ7 | chain_C | C (265) | 1 | 1 | 1 | 0 | 0.1 | 0.788 / 0.206 | False | unique | 0 |
| 9WQ7 | chain_E | E (214) | 1 | 1 | 1 | 0 | 0.07 | 0.802 / 0.249 | False | unique | 0 |
| 9WDW | whole | all (-) | 1 | True | - | - | 0.01 | 0.950 / 0.116 | False | unique | 0 |
| 9WDW | whole_mirror | all (-) | 1 | True | - | - | 0.01 | 0.950 / 0.115 | True | unique | 1 |
| 9WDW | chain_A | A (1928) | 1 | 1 | 2 | 0 | 0.01 | 0.942 / 0.142 | False | unique | 1 |
| 9WDW | chain_C | C (31) | 1 | 1 | 1 | 0 | 0.11 | 0.860 / 0.149 | False | unique | 0 |
| 24ND | whole | all (-) | 1 | True | - | - | 0.0 | 0.757 / 0.089 | False | unique | 0 |
| 24ND | whole_mirror | all (-) | 1 | True | - | - | 0.0 | 0.757 / 0.089 | True | unique | 1 |
| 24ND | chain_A | A (509) | 6 | 6 | 6 | 0 | 0.21, 0.06, 0.19, 0.21, 0.34, 0.25 | 0.746 / 0.106 | False | unique | 0 |
| 9YPF | whole | all (-) | 1 | True | - | - | 0.01 | 0.811 / 0.194 | False | unique | 0 |
| 9YPF | whole_mirror | all (-) | 1 | True | - | - | 0.01 | 0.811 / 0.191 | True | unique | 1 |
| 9YPF | chain_A | A (313) | 1 | 1 | 6 | 0 | 0.1 | 0.791 / 0.235 | False | unique | 0 |
| 9YPF | chain_G | G (22) | 1 | 1 | 1 | 0 | 0.14 | 0.733 / 0.464 | False | ambiguous | 2 |
| 9Q3X | whole | all (-) | 1 | True | - | - | 0.01 | 0.723 / 0.092 | False | unique | 0 |
| 9Q3X | whole_mirror | all (-) | 1 | True | - | - | 0.01 | 0.723 / 0.092 | True | unique | 1 |
| 9Q3X | chain_A | A (452) | 3 | 3 | 3 | 0 | 0.28, 0.29, 0.03 | 0.708 / 0.226 | False | unique | 0 |
| 9Q3X | chain_d | d (131) | 3 | 3 | 3 | 0 | 0.19, 0.11, 0.27 | 0.630 / 0.341 | False | unique | 0 |
| 9Q3X | chain_B | B (129) | 3 | 3 | 3 | 0 | 0.08, 0.27, 0.23 | 0.628 / 0.188 | False | unique | 0 |
| 9Q3X | chain_D | D (109) | 4 | 3 | 3 | 1 | 0.24, 0.3, 0.19, 99.0 | 0.614 / 0.383 | False | unique | 0 |
| 9U4O | whole | all (-) | 1 | True | - | - | 0.03 | 0.855 / 0.182 | False | unique | 0 |
| 9U4O | whole_mirror | all (-) | 1 | True | - | - | 0.03 | 0.855 / 0.169 | True | unique | 1 |
| 9U4O | chain_A | A (595) | 1 | 1 | 1 | 0 | 0.04 | 0.860 / 0.194 | False | unique | 0 |
| 9U4O | chain_B | B (193) | 1 | 1 | 1 | 0 | 0.13 | 0.795 / 0.213 | False | unique | 0 |
| 9KOF | whole | all (-) | 1 | True | - | - | 0.1 | 0.653 / 0.127 | False | unique | 0 |
| 9KOF | whole_mirror | all (-) | 1 | True | - | - | 0.1 | 0.653 / 0.132 | True | unique | 1 |
| 9KOF | chain_A | A (431) | 1 | 1 | 1 | 0 | 0.12 | 0.625 / 0.220 | False | unique | 0 |
| 9KOF | chain_G | G (385) | 1 | 1 | 1 | 0 | 0.16 | 0.581 / 0.232 | False | unique | 0 |
| 9KOF | chain_H | H (381) | 1 | 1 | 1 | 0 | 0.17 | 0.620 / 0.263 | False | unique | 0 |
| 9KOF | chain_D | D (362) | 1 | 1 | 1 | 0 | 0.07 | 0.678 / 0.239 | False | unique | 0 |
| 9PU5 | whole | all (-) | 1 | True | - | - | 0.12 | 0.748 / 0.194 | False | unique | 0 |
| 9PU5 | whole_mirror | all (-) | 1 | True | - | - | 0.13 | 0.748 / 0.195 | True | unique | 1 |
| 9PU5 | chain_C | C (339) | 2 | 2 | 2 | 0 | 0.23, 0.17 | 0.679 / 0.298 | False | probable | 0 |
| 9PU5 | chain_F | F (282) | 2 | 2 | 2 | 0 | 0.16, 0.21 | 0.770 / 0.229 | False | unique | 0 |
| 9PU5 | chain_A | A (224) | 2 | 2 | 2 | 0 | 0.25, 0.33 | 0.492 / 0.247 | False | probable | 0 |
| 9PU5 | chain_E | E (59) | 2 | 2 | 2 | 0 | 0.68, 0.67 | 0.598 / 0.440 | False | ambiguous | 1 |
| 9Z22 | whole | all (-) | 1 | True | - | - | 0.02 | 0.855 / 0.182 | False | unique | 0 |
| 9Z22 | whole_mirror | all (-) | 1 | True | - | - | 0.02 | 0.855 / 0.182 | True | unique | 1 |
| 9Z22 | chain_A | A (974) | 4 | 4 | 4 | 0 | 0.06, 0.05, 0.06, 0.06 | 0.852 / 0.218 | False | unique | 0 |
| 9VNA | whole | all (-) | 1 | True | - | - | 0.06 | 0.698 / 0.080 | False | unique | 0 |
| 9VNA | whole_mirror | all (-) | 1 | True | - | - | 0.05 | 0.698 / 0.080 | True | unique | 1 |
| 9VNA | chain_A | A (764) | 4 | 4 | 4 | 0 | 0.04, 0.08, 0.08, 0.08 | 0.617 / 0.123 | False | unique | 0 |
| 32QB | whole | all (-) | 1 | True | - | - | 0.02 | 0.744 / 0.166 | False | unique | 0 |
| 32QB | whole_mirror | all (-) | 1 | True | - | - | 0.01 | 0.743 / 0.166 | True | unique | 1 |
| 32QB | chain_B | B (492) | 1 | 0 | 1 | 1 | 57.66 | 0.168 / 0.160 | False | ambiguous | 4 |
| 32QB | chain_A | A (136) | 1 | 1 | 1 | 0 | 0.07 | 0.744 / 0.236 | False | unique | 0 |
| 9RMK | whole | all (-) | 1 | True | - | - | 0.01 | 0.783 / 0.134 | False | unique | 0 |
| 9RMK | whole_mirror | all (-) | 1 | True | - | - | 0.01 | 0.783 / 0.159 | True | unique | 1 |
| 9RMK | chain_A | A (591) | 1 | 1 | 1 | 0 | 0.02 | 0.780 / 0.152 | False | unique | 0 |
| 9RMK | chain_F | F (127) | 1 | 1 | 1 | 0 | 0.08 | 0.782 / 0.286 | False | unique | 1 |
| 21FJ | whole | all (-) | 1 | True | - | - | 0.07 | 0.651 / 0.128 | False | ambiguous | 1 |
| 21FJ | whole_mirror | all (-) | 1 | True | - | - | 0.08 | 0.652 / 0.119 | True | ambiguous | 2 |
| 21FJ | chain_A | A (500) | 2 | 1 | 1 | 1 | 99.0, 0.07 | 0.652 / 0.117 | False | unique | 0 |
| 9XA3 | whole | all (-) | 1 | False | - | - | 121.91 | 0.652 / 0.147 | False | probable | 2 |
| 9XA3 | whole_mirror | all (-) | 1 | False | - | - | 75.23 | 0.702 / 0.145 | True | ambiguous | 2 |
| 9XA3 | chain_A | A (162) | 1 | 0 | 9 | 1 | 109.15 | 0.262 / 0.251 | False | ambiguous | 4 |
| 9Q0M | whole | all (-) | 1 | True | - | - | 0.34 | 0.773 / 0.063 | False | unique | 0 |
| 9Q0M | whole_mirror | all (-) | 1 | True | - | - | 0.32 | 0.773 / 0.062 | True | unique | 1 |
| 9Q0M | chain_A | A (490) | 4 | 4 | 4 | 0 | 0.34, 0.3, 0.32, 0.07 | 0.742 / 0.091 | False | unique | 0 |
| 9Q0M | chain_E | E (205) | 4 | 4 | 4 | 0 | 0.32, 0.24, 0.29, 0.13 | 0.705 / 0.139 | False | unique | 0 |
| 9RHE | whole | all (-) | 1 | True | - | - | 0.06 | 0.702 / 0.206 | False | ambiguous | 1 |
| 9RHE | whole_mirror | all (-) | 1 | True | - | - | 0.05 | 0.702 / 0.207 | True | ambiguous | 2 |
| 9RHE | chain_A | A (378) | 1 | 0 | 1 | 1 | 56.15 | 0.600 / 0.247 | False | unique | 0 |
| 9RHE | chain_B | B (118) | 3 | 1 | 1 | 2 | 0.18, 99.0, 99.0 | 0.598 / 0.344 | False | unique | 1 |
| 9RHE | chain_C | C (106) | 2 | 1 | 1 | 1 | 0.29, 99.0 | 0.631 / 0.361 | False | probable | 0 |

#### C. ModelFromSequence

Correct 89, placed 100, asked 115: precision 0.890, recall 0.774 (rule: precision >= 0.90; met: False).

| Entry | Structures found | Fragments | Asked | Placed | Correct | Wrong | Residues within 3 A | Chains placed | Error |
|---|---|---|---|---|---|---|---|---|---|
| 9TCC | - | - | - | - | - | - | - | - / - | ValueError: Model from sequence: no fragment to place (no structure found, or nothing confident) |
| 32ZB | AF-P62685-F1 | 2 | 12 | 6 | 6 | 0 | 0.444 | 3 / 6 |  |
| 37XD | AF-C4YRY1-F1 | 1 | 10 | 10 | 10 | 0 | 0.925 | 10 / 10 |  |
| 9WQ7 | AF-A6ZNZ5-F1; AF-A6ZVP6-F1; AF-A6ZQI9-F1; AF-A6ZX61-F1; AF-A6ZZ03-F1; AF-A6ZP66-F1; AF-A6ZUA7-F1; AF-A6ZP53-F1; AF-A6ZNK1-F1; AF-B3LSQ8-F1; AF-P36053-F1; AF-A6ZL96-F1; AF-P04050-F1 | 17 | 17 | 16 | 16 | 0 | 0.932 | 12 / 13 |  |
| 9WDW | - | - | - | - | - | - | - | - / - | ValueError: Model from sequence: no fragment to place (no structure found, or nothing confident) |
| 24ND | AF-A0A2T8X2X0-F1 | 1 | 6 | 6 | 6 | 0 | 0.939 | 6 / 6 |  |
| 9YPF | AF-Q2G2T1-F1 | 2 | 9 | 9 | 9 | 0 | 0.990 | 6 / 6 |  |
| 9Q3X | none; AF-P0DOX5-F1; AF-P0DOX7-F1; AF-P01825-F1; none; none | 4 | 9 | 5 | 2 | 3 | 0.071 | 2 / 18 |  |
| 9U4O | none; AF-Q9BYF1-F1 | 1 | 1 | 1 | 1 | 0 | 0.754 | 1 / 2 |  |
| 9KOF | - | - | - | - | - | - | - | - / - | ValueError: a protein sequence of at least 10 residues is needed to look for structures |
| 9PU5 | - | - | - | - | - | - | - | - / - | ValueError: a protein sequence of at least 10 residues is needed to look for structures |
| 9Z22 | AF-Q8TD43-F1 | 4 | 16 | 16 | 15 | 1 | 0.887 | 4 / 4 |  |
| 9VNA | AF-Q8R4D5-F1 | 4 | 16 | 16 | 12 | 4 | 0.823 | 4 / 4 |  |
| 32QB | AF-P53173-F1; AF-P40474-F1 | 5 | 5 | 3 | 2 | 1 | 0.739 | 1 / 2 |  |
| 9RMK | AF-P0DOX2-F1; AF-Q5FA54-F1 | 2 | 2 | 2 | 2 | 0 | 0.879 | 2 / 2 |  |
| 21FJ | AF-Q2FV06-F1 | 1 | 1 | 0 | 0 | 0 | 0.000 | 0 / 1 |  |
| 9XA3 | - | - | - | - | - | - | - | - / - | ValueError: Model from sequence: no fragment to place (no structure found, or nothing confident) |
| 9Q0M | AF-Q9UKK9-F1; AF-Q06203-F1 | 2 | 8 | 8 | 8 | 0 | 0.909 | 8 / 8 |  |
| 9RHE | AF-P13738-F1; AF-P06330-F1; AF-P01639-F1 | 3 | 3 | 2 | 0 | 2 | 0.000 | 0 / 3 |  |

#### D. ModelValidate vs Phenix 2.1 / wwPDB

Rule (primary metrics each within tolerance on >= 90 % of entries): met True.

| Metric | Reference | n | Within tol | Share | Tol | Mean diff | SD diff | Max abs diff |
|---|---|---|---|---|---|---|---|---|
| CC_mask (primary) | phenix.map_model_cc | 17 | 17 | 1.00 | 0.02 | -0.000 | 0.000 | 0.002 |
| CC_volume | phenix.map_model_cc | 17 | 17 | 1.00 | 0.02 | -0.000 | 0.001 | 0.003 |
| CC_peaks | phenix.map_model_cc | 17 | 17 | 1.00 | 0.02 | -0.001 | 0.001 | 0.003 |
| CC_box | phenix.map_model_cc | 17 | 17 | 1.00 | 0.02 | -0.001 | 0.001 | 0.002 |
| mean Q-score (primary) | wwPDB report (MapQ) | 19 | 19 | 1.00 | 0.02 | 0.009 | 0.002 | 0.012 |
| atom inclusion, all atoms | wwPDB report | 19 | 19 | 1.00 | 0.02 | -0.004 | 0.003 | 0.009 |
| atom inclusion, backbone | wwPDB report | 19 | 17 | 0.89 | 0.02 | 0.007 | 0.021 | 0.083 |
| atom inclusion, backbone (models without H) | wwPDB report | 18 | 17 | 0.94 | 0.02 | 0.005 | 0.020 | 0.083 |
| EMRinger score | phenix.emringer | 19 | 19 | 1.00 | 0.05 | 0.000 | 0.000 | 0.000 |
| Ramachandran favoured (primary) | phenix.molprobity | 19 | 19 | 1.00 | 0.5 | -0.017 | 0.086 | 0.200 |
| Ramachandran outliers (primary) | phenix.molprobity | 19 | 19 | 1.00 | 0.5 | 0.049 | 0.094 | 0.370 |
| Ramachandran outliers (wwPDB) | wwPDB report (MolProbity) | 19 | 19 | 1.00 | 0.5 | 0.049 | 0.094 | 0.370 |
| Rama-Z, whole model | phenix.rama_z | 19 | 11 | 0.58 | 0.5 | 0.076 | 0.490 | 0.850 |
| Rama-Z, helix | phenix.rama_z | 19 | 9 | 0.47 | 0.5 | -0.476 | 0.710 | 1.990 |
| Rama-Z, sheet | phenix.rama_z | 16 | 7 | 0.44 | 0.5 | -0.063 | 0.711 | 1.290 |
| Rama-Z, loop | phenix.rama_z | 19 | 4 | 0.21 | 0.5 | 0.868 | 0.706 | 2.040 |
| rotamer outliers (primary) | phenix.molprobity | 19 | 18 | 0.95 | 0.5 | 0.114 | 0.246 | 0.980 |
| rotamer outliers (wwPDB) | wwPDB report (MolProbity) | 19 | 18 | 0.95 | 0.5 | 0.123 | 0.241 | 0.980 |
| C-beta deviations (count) | phenix.molprobity | 19 | 15 | 0.79 | 0.5 | 0.000 | 0.745 | 2.000 |
| map-model FSC 0.5, masked | phenix.mtriage | 18 | 15 | 0.83 | 0.2 | -4.718 | 13.570 | 42.980 |
| map-model FSC 0.5, unmasked | phenix.mtriage | 18 | 9 | 0.50 | 0.2 | 77.294 | 117.744 | 419.830 |
| clashscore: ours heavy-atom vs MolProbity all-atom | phenix.molprobity (all-atom) | 19 | - | - | - | -3.433 | 4.015 | 11.850 |
| bond rmsd: ours backbone + C-beta vs all bonds | phenix.molprobity | 19 | - | - | - | -0.000 | 0.001 | 0.004 |
| angle rmsd: ours backbone + C-beta vs all angles | phenix.molprobity | 19 | - | - | - | 0.013 | 0.128 | 0.400 |
| clashscore (MolProbity's definition) (primary) | phenix.molprobity | 19 | 19 | 1.00 | 0.5 | -0.027 | 0.054 | 0.180 |

#### E. Symmetric maps through DensityModify

Rule met: False.

| Entry | Stated | DM map's point group | FitModel on DM: sym, correct / deposited (on the map) | ModelFromSequence on DM: sym, chains placed (on the map) |
|---|---|---|---|---|
| 9TCC | C3 | C3 | A: C3, 3 / 3 (3) | None, - / - (-) |
| 32ZB | C6 | C6 | A: C6, 0 / 6 (0) | C6, 2 / 6 (3) |
| 37XD | D5 | D5 | A: D5, 10 / 10 (10) | D5, 10 / 10 (10) |


## Run notes

- **Environment.** Jobs on the first workstation (4 GPUs: three RTX PRO 4000 Blackwell, one RTX PRO 6000 Max-Q;
  torch 2.12 + CUDA 13.0, a virtual environment with the package's dependencies), one queue per GPU, entries balanced
  by atom count; Phenix real_space_refine on the second workstation (32 threads, 3 runs of nproc 8 at once). Scoring
  ran on both workstations with the same Phenix 2.1-6048 install (copied to the first; the dispatchers are
  relocatable, only the `phenix_bin` links and `phenix_env.sh` were re-pointed). Wall times are therefore not a
  controlled comparison.
- **Harness check before the scored runs.** The whole chain (starts, ImportMap, RefineModel, FitModel in both hands,
  copies, seqmodel_eval, DensityModify, ModelFromSequence, Phenix, scoring) was run once on 43WQ / EMD-82349 (an
  earlier Exemplar evaluation entry, not in the list). Changes to the harness after it, before any listed entry ran:
  `--gpus` (an entry's jobs on one GPU); arm E reads the point group a ModelFromSequence job used from its log or its
  map input, because the job's summary names none (see Bugs).
- **Harness bug, fixed and re-run.** `model_benchmark._trace` read residue numbers as integers; 9Q3X has insertion
  codes (321A), so its FitModel arm stopped before its first job. Residue numbers are now compared as strings; the
  arm was run again for 9Q3X (no other entry has insertion codes in its probes; their scores are unchanged).
- **Starts.** The AlphaFold DB start exists for 15 of 19 entries (none for 9TCC, 9WDW, 9Q3X, 9XA3: no single-accession
  model covering 50 %); their primary start is `half1_p1.0`. As in the held-out test the AlphaFold DB start holds only
  protein, so for the DNA / RNA entries the nucleic acids are refined only from the perturbed starts.
- **Shared GPUs.** Other jobs held all four GPUs of the first workstation from about 11:50; the queue waited
  for its ledger slots as it should. 9RHE's last FitModel probe (chain C) and its ModelFromSequence run were then run
  on the second workstation's GPU (RTX 5090) with the same frozen code, in a project of their own there.
- **Arm C used the frozen `seqmodel_eval.py`** (with `--sym`). The repository's copy now skips peptides under 10
  residues as the fixed job does; the two post-fix runs are descriptive only (record `descriptive`).
- **Mirrored half maps (data).** EMD-73760 (9Z22) and EMD-71869 (9PU5) were deposited with half maps of the other hand
  than the full map (measured after the runs, when their half-map refinements failed for both programs; record
  `descriptive.half_maps_vs_map_cc`). Their half-map runs stay in the counts as the protocol says.
- **Seen during the runs, recorded here, nothing changed:** 9WDW's only sequence-search hit covers 2 % of the
  helicase (identity 0.21), taken as the best hit, after which nothing could be placed; 9TCC (AHSV VP2) and 9XA3 have
  no structure in the AlphaFold DB or the computed-model search.

## Bugs

Celeris (fixed on the branch after the runs, each with a test that fails without it; the runs used the frozen code):

| Commit | Job type | What |
|---|---|---|
| 18020a6e | ModelFromSequence | a peptide under 10 residues in the FASTA (9KOF, 9PU5) made `seqfind.find_structures` raise and stopped the job; it now stays without a structure (warned) and the rest is placed |
| 15e434bf | ModelFromSequence | the summary named no point group, and a stated one the map fails (`point_group_check`) dropped to C1 with only a log line; now `sym` / `sym_stated` in the summary and a warning |
| bbc03ca3 | FitModel | with copies auto, the one-of-several warning told the user to set copies auto (9WDW); it now names the number |
| 6549b855 | ImportMap | no check that the half maps belong to the map; it now measures the halves' mean against the map as given and mirrored and warns when mirrored is better by > 0.15 (exactly 9Z22 and 9PU5 of the 19) |

Harness (scripts only): residue numbers with insertion codes (`_trace`, re-run 9Q3X's FitModel arm);
`validation_benchmark.py phenix --mmcc-force` (Phenix 2.x runs `map_model_cc` only with --force) and absolute data
paths; `seqmodel_eval.py --sym`, and the peptide skip after the fix.

Found, not fixed (each needs its own rule before a change):

- RefineModel's morph accepts rigid moves of multi-chain bodies by tens of A when the map does not hold the model
  (mirrored halves here); a limit on a body's move, or on chain breaks it opens, would have stopped it. Warned, not
  prevented.
- FitModel's global search depends on the start orientation (32ZB: 2 of 4 starts wrong at the default grid, confidence
  "unique" on the wrong pose); copies auto under-places (9YPF 1 of 6, 9WDW 1 of 2) and over-places without a warning
  (9Q3X, 21FJ, 9RHE).
- seqfind takes a hit covering 2 % of the sequence (9WDW) as the component's structure.
- A RefineModel job with a 9PU5 / 9Z22-like map should say the half maps are suspect itself; the ImportMap warning
  now does it at import.

## What is left

- O-linked glycans (no O-glycosylated entry in the pool), resolutions below 2.58 A and above 3.64 A, and DNA / RNA /
  modified residues against Phenix (refused by Phenix here) are not covered.
- FitModel: the start dependence and the silent extra / missing copies (rule B); ModelFromSequence: the lookup's
  coverage floor and wrong placements of small or weak pieces (rule C) - then this benchmark's draw again on a new
  release window.
- The maturity table (uimeta.MATURITY, branch maturity-levels) is not changed here: RefineModel and ModelValidate meet
  their pre-registered rules, FitModel and ModelFromSequence do not.

## Repeat at bd66951354 (its json was replaced by the repeat at 1cfcef747, next section)

The paper cites the repeat at 1cfcef747 below, not this one or the 2026-11-21 run above. Same protocol, list, starts, scorer and Phenix 2.1-6048 models and scores (reused); only the Celeris commit
changed (bd66951354, analysis 2026-12-22). RefineModel at its job defaults, which at this commit fit per-atom B factors
(`adp_atom` 30); the 2026-11-21 run and the matched-geometry record e4-matched-geometry-rc2 fitted one B factor per
residue, so per-entry Celeris values differ between the three (21FJ `half1_af` free FSC 0.642 / 0.662 / 0.645; Phenix
0.631 in all three). Values below are read from the json (`refine`, `fit`, `sequence`, `validate`, `symmetric`).

| Arm | Result | Met |
|---|---|---|
| A. RefineModel vs Phenix | 16 of 18 (9Q3X excluded); by start half1_af 13 / 15, half1_p1.0 13 / 14, p1.0 14 / 14; fails 9Z22 (MolProbity, Ramachandran; mirrored half maps) and 21FJ (MolProbity); no half-map run worse than its start without a warning | yes |
| B. FitModel | whole 35 / 38, hand 38 / 38; copies 75 / 98 (0.77); 2 jobs with a wrong copy and no warning (9RHE chains A, C) | no |
| C. ModelFromSequence | precision 103 / 113 (0.91); recall 103 / 141 (0.73) | yes |
| D. ModelValidate | CC_mask 17 / 17, Q 19 / 19, Rama favoured 19 / 19, Rama outliers 19 / 19, rotamer outliers 18 / 19, clashscore 19 / 19 | yes |
| E. Symmetric maps via DensityModify | point group read on all three; ModelFromSequence did not run on 9TCC | no |

A, paired over the 15 AlphaFold DB starts (`refine.paired.half1_af`; medians, 95 % bootstrap interval, higher / lower):
free FSC 0.6438 vs 0.5327, +0.0919 (+0.0469 to +0.1572), 15 / 0; free CC_mask +0.0758 (+0.0502 to +0.1426), 15 / 0;
free Q +0.0269 (+0.0154 to +0.0379), 15 / 0; MolProbity 1.13 vs 1.78, -0.61 (-1.06 to -0.28); clashscore 3.43 vs 12.22,
-7.52 (-11.24 to -3.35); Ramachandran outliers 0.0 vs 0.0 (3 / 4); bonds 0.0038 vs 0.0038 A, 0.0000 (-0.0057 to +0.0011);
angles 0.79 vs 0.78 deg, +0.09 (-0.04 to +0.15); work - free 0.0393 vs 0.0119, +0.0212 (+0.0115 to +0.0416), 0 / 15.
Perturbed starts against half map 1 (14): free FSC +0.0542 (+0.0482 to +0.0660), 14 / 0. Full map from the perturbed
start (14): CC_mask +0.0659 (+0.0351 to +0.0858), 14 / 0.

Per entry (`refine.runs`): 9Z22 `half1_af` free FSC 0.2093 vs 0.0626, C-alpha RMSD to the deposited model 56.6 vs 8.1 A,
Ramachandran outliers 7.84 %, MolProbity 3.60 vs 2.27; 9PU5 `half1_af` 0.2928 vs 0.0864, 10.4 vs 2.4 A; 21FJ `half1_af`
0.6625 vs 0.6314, MolProbity 1.38 vs 1.11, rotamer outliers 1.2 vs 0.3 %, clashscore 5.83 vs 3.22. Against the start
(Phenix refused these runs): 9WQ7 `half1_p1.0` free FSC 0.3666 -> 0.6461, MolProbity 4.56 -> 1.12; 9Q3X `half1_p1.0`
0.5469 -> 0.7215.

## Repeat at 1cfcef747: the values the manuscript cites (records/data/model-benchmark-044.json)

The paper's Supplementary Note 20 (text, rules table and figure sn20_models) cites this repeat. Same protocol, list,
starts, scorer and Phenix 2.1-6048 models and scores (reused); Celeris 1cfcef747 (0.4.4), cluster job 96757 - 96763
(campaign row 67, driver <paper campaign>/bundles/amc/TBC-maps/row67.sh), analysis 2026-12-24. RefineModel at its job
defaults, which at this commit fit per-atom B factors (`adp_atom` 30) with the map's shells weighted by the start
model's FSC (`adp_shells` fsc) and bonded / nearby atoms' B pulled together (`adp_neighbour` 30); record
refinemodel-adp-shells measures what the weighting does to the free FSC and to the work - free gap.

| Arm | Result | Met |
|---|---|---|
| A. RefineModel vs Phenix | 16 of 18 (9Q3X excluded); by start half1_af 13 / 15, half1_p1.0 13 / 14, p1.0 13 / 14; fails 9Z22 (MolProbity, Ramachandran; mirrored half maps) and 21FJ (MolProbity); 9Z22 p1.0 fails the map check (CC_mask 0.876 vs 0.897); no half-map run worse than its start without a warning | yes |
| B. FitModel | whole 35 / 38, hand 38 / 38; copies 75 / 98 (0.77); 2 jobs with a wrong copy and no warning (9RHE chains A, C) | no |
| C. ModelFromSequence | precision 103 / 113 (0.91); recall 103 / 141 (0.73) | yes |
| D. ModelValidate | CC_mask 17 / 17, Q 19 / 19, Rama favoured 19 / 19, Rama outliers 19 / 19, rotamer outliers 19 / 19 (largest difference 21FJ 3.90 vs 3.41 %, tolerance 0.5), clashscore 19 / 19; outside the rule Rama-Z 11 / 19, C-beta 19 / 19, masked FSC 0.5 15 / 18, unmasked 10 / 18 | yes |
| E. Symmetric maps via DensityModify | point group read on all three; ModelFromSequence did not run on 9TCC | no |

A, paired over the 15 AlphaFold DB starts (`refine.paired.half1_af`; medians, 95 % bootstrap interval, higher / lower):
free FSC 0.6401 vs 0.5327, +0.1051 (+0.0580 to +0.1938), 15 / 0; free CC_mask 0.7335 vs 0.6811, +0.0484 (+0.0373 to
+0.1265), 15 / 0; free Q +0.0206 (+0.0155 to +0.0355), 14 / 1; full-map CC_mask +0.0538 (+0.0408 to +0.1274), 12 / 3;
MolProbity 1.00 vs 1.78, -0.66 (-0.99 to -0.39); clashscore 2.22 vs 12.22, -8.51 (-12.87 to -3.93); bonds 0.0038 vs
0.0038 A; angles 0.79 vs 0.78 deg; work - free 0.0663 vs 0.0119, +0.0412 (+0.0326 to +0.0663), larger on 15 / 15; wall
time 129 vs 241 s (shared nodes). Perturbed starts against half map 1 (14): free FSC +0.0611 (+0.0490 to +0.1138), 14 / 0.
Full map from the perturbed start (14): CC_mask +0.0435 (+0.0196 to +0.0655), 13 / 1.

Per entry (`refine.runs`): 9Z22 `half1_af` free FSC 0.2708 vs 0.0626, C-alpha RMSD to the deposited model 56.6 vs 8.1 A,
Ramachandran outliers 7.22 %, MolProbity 3.48 vs 2.27; 9PU5 `half1_af` 0.3736 vs 0.0864, 10.3 vs 2.4 A; 21FJ `half1_af`
0.6773 vs 0.6314, MolProbity 1.45 vs 1.11, rotamer outliers 1.5 vs 0.3 %, clashscore 5.83 vs 3.22. Against the start
(Phenix refused these runs): 9WQ7 `half1_p1.0` free FSC 0.3666 -> 0.6490, MolProbity 4.56 -> 1.01; 9Q3X `half1_p1.0`
0.5469 -> 0.7425.

9VNA `half1_af` (passed: free FSC 0.6119 vs 0.3586, MolProbity 2.46 vs 2.85, clashscore 15.06 vs 44.65; start 0.1496):
the job's minimisation could not move the atoms at any of its three levels. Its run log (job 003 of the entry's
project) reads, at each level:

    [refine] warning: at 6.50 A the atoms could not be moved (non-finite trial; restored checkpoint), so this level kept its starting model; run the job again
    [refine] warning: at 4.55 A the atoms could not be moved (non-finite trial; restored checkpoint), so this level kept its starting model; run the job again
    [refine] warning: at 3.25 A the atoms could not be moved (non-finite trial; restored checkpoint), so this level kept its starting model; run the job again

The model is therefore the morph stage's (local correlation at 8 A 0.395 -> 0.614 in the morph). Map weight 0.75 at the
last level (about 20 in the other runs). The json's `ours_warnings` lists the job summary's warnings, which do not
include these run-log warnings. How often the stall occurs on repeated runs: AMC 96926 (rm67_stall.sh), pending.

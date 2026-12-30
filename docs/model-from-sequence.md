# Model from sequence: placement orders and validation

Development measurements behind *Model from sequence* (the method: docs/wiki/modelfromsequence.md) on six EMDB entries,
with the job's settings when these runs were made. The tests of ModelFromSequence in the Celeris 0.4.4 manuscript are
on other entries. On the 19 EMDB entries of the model benchmark ([model-benchmark](../records/benchmarks/model-benchmark.md);
Supplementary Note 20), 103 of the 113 fragments placed on 15 entries lay within 3 Å of a deposited chain of their
entity (precision 0.91, against the 0.90 required by the rule fixed before the runs), and 103 of the 141 requested
fragment copies were placed correctly (recall 0.73). From AlphaFold DB predictions of 15 of those entries, the median
fraction of deposited residues with a Cα within 3 Å was 0.907 for ModelFromSequence followed by RefineModel and 0.795
for Phenix's `process_predicted_model` and `dock_and_rebuild`, a median paired difference of +0.020 (95 % interval
0.000 to +0.838): no difference was detected; Phenix wrote no model on 5 entries and ModelFromSequence placed none on 2
(Supplementary Note 5).

Each run below takes a deposited EMDB map and its PDB model.
The deposited entities' sequences are the FASTA (one component per entity, copies = its chains in the model). The
structure for each sequence is the best AlphaFold DB hit of the job's structure lookup (no account, no BLAST). Fragments
use the defaults: pLDDT >= 70, PAE cutoff 5 Å, modularity resolution 0.5, domains of at least 25 residues. They are
placed with the default thresholds (z 5, gap 1, link z 3; fragments under 50 residues only next to a placed neighbour).
Searches run at 1.5 x the map's resolution (5 - 8 Å). The hand is searched, and every run chose the map as deposited.

Measures, against the deposited model:

- **correct**: fragment placements whose C-alphas lie within 3 Å RMSD of the same residues of a deposited chain of
  that entity. Each deposited chain is used once per fragment (Hungarian). The total counts the placeable fragment
  copies: those whose residues the deposited model has (at least 50 %).
- **wrong**: placements that match no deposited chain within 3 Å.
- **res < 3 Å**: the share of the deposited model's C-alphas that have the model's C-alpha of the same sequence position
  (any chain of that entity) within 3 Å.
- **chains**: deposited chains with at least half of their C-alphas within 3 Å.
- **CC_mask, Q**: the model's mask correlation and mean Q-score in the map at the map's resolution.
- **whole rigid**: each component's whole prediction (residues with pLDDT >= 70) fitted as one rigid body with
  FitModel, with copies = its chains.

The runs were made on RTX PRO 4000 and RTX PRO 6000 Blackwell GPUs; they shared GPUs, so the times are upper bounds.
The two TFIIH placements counted wrong after the joint step lie at 3.01 and 3.86 Å RMSD (MAT1 / p62 domains next to
their places) ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-orders.md)).

## Orders compared

The table is in the [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-orders.md). Its TFIIH joint row is a rerun's (the first
run: 19 of 21 correct, res < 3 Å 0.802, 141 s); the [record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-assign-refine.md) of the
archived run outputs gives both runs.

| entry (map, resolution) | fragments | order | correct | wrong | res < 3 Å | chains | CC_mask | Q | s |
|---|---|---|---|---|---|---|---|---|---|
| TFIIH core 6NMI (EMD-0452, 3.7 Å), 8 entities | 23 | sequential | 14 / 21 | 1 | 0.649 | 6 / 8 | 0.608 | 0.309 | 102 |
| | | pursuit | 17 / 21 | 1 | 0.783 | 6 / 8 | 0.631 | 0.325 | 124 |
| | | joint | 18 / 21 | 2 | 0.801 | 6 / 8 | 0.643 | 0.337 | 171 |
| | | joint + morph | | | 0.806 | 6 / 8 | 0.650 | 0.341 | +8 |
| | | whole rigid | | | 0.689 | 6 / 8 | 0.475 | 0.238 | 19 |
| E. coli RNA polymerase 6ALH (EMD-8586, 4.4 Å), 4 entities, 5 chains | 11 | sequential | 10 / 12 | 0 | 0.849 | 4 / 5 | 0.657 | 0.266 | 108 |
| | | pursuit | 11 / 12 | 0 | 0.906 | 5 / 5 | 0.649 | 0.258 | 116 |
| | | joint | 12 / 12 | 0 | 0.938 | 5 / 5 | 0.674 | 0.273 | 131 |
| | | joint + morph | | | 0.946 | 5 / 5 | 0.689 | 0.282 | +10 |
| | | whole rigid | | | 0.879 | 5 / 5 | 0.624 | 0.246 | 25 |
| γ-secretase 5A63 (EMD-3061, 3.4 Å), membrane, 4 entities | 5 | sequential | 4 / 5 | 0 | 0.890 | 4 / 4 | 0.668 | 0.380 | 72 |
| | | pursuit | 4 / 5 | 0 | 0.890 | 4 / 4 | 0.668 | 0.380 | 71 |
| | | joint | 5 / 5 | 0 | 0.920 | 4 / 4 | 0.671 | 0.380 | 84 |
| | | joint + morph | | | 0.922 | 4 / 4 | 0.676 | 0.386 | +9 |
| | | whole rigid | | | 0.774 | 3 / 4 | 0.474 | 0.306 | 17 |
| Arp2/3 complex with NPFs 6UHC (EMD-20770, 3.9 Å), 8 entities, 9 chains | 9 | sequential | 6 / 7 | 1 | 0.877 | 7 / 9 | 0.622 | 0.291 | 65 |
| | | pursuit | 6 / 7 | 1 | 0.877 | 7 / 9 | 0.626 | 0.294 | 63 |
| | | joint | 6 / 7 | 1 | 0.872 | 7 / 9 | 0.642 | 0.306 | 75 |
| | | joint + morph | | | 0.929 | 7 / 9 | 0.670 | 0.327 | +11 |
| | | whole rigid | | | 0.887 | 7 / 9 | 0.528 | 0.261 | 21 |
| TRPV1 3J5P (EMD-5778, 3.3 Å), membrane homo-tetramer | 3 | sequential | 6 / 12 | 4 | 0.803 | 4 / 4 | 0.494 | 0.242 | 72 |
| | | pursuit | 6 / 12 | 4 | 0.801 | 4 / 4 | 0.493 | 0.241 | 69 |
| | | joint | 8 / 12 | 4 | 0.873 | 4 / 4 | 0.504 | 0.251 | 117 |
| | | joint + morph | | | 0.865 | 4 / 4 | 0.518 | 0.254 | +14 |
| | | whole rigid | | | 0.810 | 4 / 4 | 0.541 | 0.204 | 5 |
| β-galactosidase 3J7H (EMD-5995, 3.2 Å), homo-tetramer | 1 | sequential | 4 / 4 | 0 | 0.989 | 4 / 4 | 0.746 | 0.468 | 29 |
| | | pursuit | 4 / 4 | 0 | 0.989 | 4 / 4 | 0.746 | 0.468 | 27 |
| | | joint | 4 / 4 | 0 | 0.989 | 4 / 4 | 0.750 | 0.472 | 34 |
| | | joint + morph | | | 0.989 | 4 / 4 | 0.755 | 0.476 | +5 |
| | | whole rigid | | | 0.996 | 4 / 4 | 0.732 | 0.470 | 4 |

On the two complexes with many fragments, best-first placement (pursuit) places more fragments correctly than the
fixed largest-first order: TFIIH 17 vs 14 of 21, RNA polymerase 11 vs 10 of 12. A fixed order places a fragment wherever
its best remaining candidate lies, even when a later and more significant fragment belongs there. The joint step
places small domains next to their placed sequence neighbours: TFIIH +1 (two p62 pieces of 38 and 25 residues by link searches), RNA polymerase +1, γ-secretase +1 (a
37-residue nicastrin piece), TRPV1 +2 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-assign-refine.md)). Its joint refinement and the morph raise CC_mask on every entry. Where every
chain is a single rigid domain (β-galactosidase, the Arp2/3 subunits), the three orders place the same fragments.
Fragments are then whole chains, and the whole prediction fitted rigidly is as good.

## Sequence-aware assignment (order assign, EXPERIMENTAL)

Order assign (docs/wiki/modelfromsequence.md, "Order assign") scores every candidate placement
by its search z plus a registration z (does the side-chain density follow the fragment's sequence residue by residue,
measured against the same candidate with its residue sizes permuted within burial quartiles), and chooses one set of
placements for all fragments by an integer programme: no overlaps, at most `copies` per fragment, consecutive placed
fragments of one chain within reach of the residues between them (3.8 Å per residue + 10 Å), copies of a chain paired
by a matching, weights S - `z_min`, and a confidence test (the drop of the optimum when a pick is forbidden) that undoes
swaps and leaves sites two fragments contest within `gap_min` empty. It is experimental: on the benchmarks below it
places no more fragments right than order joint, which stays the default ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-assign-refine.md)).

Both orders
ran from the same searches, kept on disk between the two runs. Columns as in the table above; *within 6 Å* and
*elsewhere* (more than 10 Å from the fragment's place) count every placement, CC_mask / Q for the rigid and the morphed
model, FSC = masked map-model FSC 0.5 (Å). Each search keeps 24 candidates per fragment for assign and 12 for joint.
This comparison is a separate run from the table above: joint's TFIIH count is 19 of 21 here and 18 of 21 there because
one placement lies at about 3.0 Å C-alpha RMSD, on either side of the 3 Å cut in the two runs.

| entry | order | correct (3 Å) | within 6 Å | elsewhere | res < 3 Å | chains | CC_mask | Q | CC_mask morphed | Q morphed | FSC 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| TFIIH 6NMI (3.7 Å) | joint | 19 / 21 | 20 | 0 | 0.802 | 6 / 8 | 0.640 | 0.337 | 0.647 | 0.341 | 4.15 |
|  | assign | 18 / 21 | 20 | 0 | 0.802 | 6 / 8 | 0.640 | 0.337 | 0.647 | 0.341 | 4.15 |
| RNA polymerase 6ALH (4.4 Å) | joint | 12 / 12 | 12 | 0 | 0.938 | 5 / 5 | 0.658 | 0.273 | 0.675 | 0.282 | 4.62 |
|  | assign | 12 / 12 | 12 | 0 | 0.938 | 5 / 5 | 0.658 | 0.273 | 0.675 | 0.282 | 4.62 |
| γ-secretase 5A63 (3.4 Å) | joint | 5 / 5 | 5 | 0 | 0.920 | 4 / 4 | 0.676 | 0.380 | 0.682 | 0.387 | 3.82 |
|  | assign | 5 / 5 | 5 | 0 | 0.920 | 4 / 4 | 0.676 | 0.380 | 0.682 | 0.387 | 3.82 |
| Arp2/3 6UHC (3.9 Å) | joint | 6 / 7 | 7 | 0 | 0.874 | 7 / 9 | 0.616 | 0.305 | 0.641 | 0.325 | 4.25 |
|  | assign | 6 / 7 | 7 | 0 | 0.874 | 7 / 9 | 0.616 | 0.305 | 0.641 | 0.325 | 4.25 |
| TRPV1 3J5P (3.3 Å) | joint | 8 / 12 | 12 | 0 | 0.873 | 4 / 4 | 0.451 | 0.251 | 0.464 | 0.254 | 7.24 |
|  | assign | 8 / 12 | 12 | 0 | 0.873 | 4 / 4 | 0.451 | 0.251 | 0.464 | 0.254 | 7.24 |
| β-galactosidase 3J7H (3.2 Å) | joint | 4 / 4 | 4 | 0 | 0.989 | 4 / 4 | 0.723 | 0.472 | 0.727 | 0.475 | 3.55 |
|  | assign | 4 / 4 | 4 | 0 | 0.989 | 4 / 4 | 0.723 | 0.472 | 0.727 | 0.475 | 3.55 |

On five entries the two orders place the same fragments at the same places; on TFIIH one placement lies 3.0 Å from
the deposited chain in assign and just under in joint (within 6 Å: 20 both). The assignment took 11 - 51 s per entry
(registration of 4 - 32 candidates, the integer programme every time, no greedy fallback)
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-assign-refine.md)).

## Refinement after joint + morph (RefineModel at the defaults of these runs)

Values from the archived run outputs ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-assign-refine.md)).

| entry | res < 3 Å | chains | CC_mask | Q | refinement s |
|---|---|---|---|---|---|
| TFIIH 6NMI | 0.809 | 6 / 8 | 0.776 | 0.416 | 125 |
| RNA polymerase 6ALH | 0.951 | 5 / 5 | 0.802 | 0.347 | 188 |
| γ-secretase 5A63 | 0.925 | 4 / 4 | 0.795 | 0.462 | 59 |
| Arp2/3 6UHC | 0.932 | 7 / 9 | 0.840 | 0.413 | 90 |
| β-galactosidase 3J7H | 0.989 | 4 / 4 | 0.853 | 0.519 | 81 |

The job itself, end to end on a new project (γ-secretase: FASTA into the sample, Find structures for each component,
the job with refine on, then the queued RefineModel job): placement and report 126 s, 5 of 5 fragments, 79 % of the
sequence. The refinement then took CC_mask 0.68 -> 0.80 and Q 0.39 -> 0.46 in 65 s, with Ramachandran outliers 0.08 ->
0.00 %
([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-assign-refine.md)).

## What fails

The values below are in the
[record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-assign-refine.md).

- **Small domains with no placed neighbour.** TFIIH p62/4 (26 residues) is never searched on its own. The Arp2/3 NPF
  fragments (N-WASP, 129 and 72 residues, best z 0.6 and 1.5) are not in the map, because N-WASP is mostly disordered
  in 6UHC; they are listed as not placed.
- **Predictions whose rigid parts are not rigid in the complex.** TRPV1's second fragment (203 residues: S1-S4 with
  parts of the pore) fits each of the 4 copies at z 18 but 5.4 Å RMSD from the deposited chain. The domain-swapped
  tetramer arranges these helices differently from the monomer prediction, whose PAE marks them as one domain. The
  morph does not close the gap at 8 Å, and the whole prediction fitted rigidly has the higher CC_mask (0.541 vs 0.518).
- **Low local resolution.** TFIIH's MAT1 / p62 periphery (best z 1.8 - 2.5) is not placed. This is the part of the 6NMI
  map with the weakest density.
- **The search resolution.** At FitModel's 8 Å a helical membrane subunit (APH-1A, 204 residues, 7 helices) had no
  search peak at its place in the 3.4 Å γ-secretase map: z ~0 everywhere. At 5 Å its placement scored z 34.7 and the
  next one 5.3 ([record](https://github.com/dzyla/celeris/blob/main/records/benchmarks/modelfromsequence-orders.md)). The searches therefore run at 1.5 x the map's resolution.
- **Over-split domains.** With modularity resolution 1, APH-1A split into 4 domains and nicastrin into 3 or more. A
  26-residue piece of APH-1A was then placed 50 Å from its place at z 6.2, gap 3.8. Resolution 0.5 and the 50-residue
  limit for free placement remove these cases.
- **Components without a model.** A component is built only from a structure the lookup finds. Sequences with no
  identical or similar entry in the AlphaFold DB, the RCSB computed models or (with an e-mail address) BLAST are listed
  as not built.

## Reproducing

The runs use `scripts/seqmodel_eval.py` (one run per map, model and order) and
`scripts/seqmodel_table.py` (the tables); usage is in each script's docstring.

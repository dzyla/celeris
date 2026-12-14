# Structor and ModelAngelo at matched coverage (precision against coverage)

Post-hoc analysis of the sealed-test outputs (`records/benchmarks/structor-sealed-test.md`), plan committed before
computation (the hash of the commit that adds this section is given with the results).

Question: the sealed test reported a higher C-alpha recall within 3 Å for Structor with sequence than for ModelAngelo
with sequence (0.810 against 0.677) and a lower precision within 3 Å (0.597 against 0.929). ModelAngelo's sequence
mode removes residues it cannot assign, which trades coverage for precision, so the two single numbers are not at the
same operating point. At the same coverage, which builder is more precise?

## Plan (committed before any value below was computed)

Nothing in this section is changed after the results are seen. A deviation found necessary while computing is listed
under "Deviations" with its reason, and the planned analysis is reported as well.

### What was known when the plan was written

- Every value of the sealed-test record and its data file `records/data/structor-sealed-test.json`, including the
  per-map recall, precision and model sizes (for example that the 37,771 residues of Structor's model of EMD-67098
  are 41 % of its 91,991 model residues over the 40 maps, with precision 0.106 on that map).
- That the stored outputs exist for all 40 maps and arms used here, and that the frozen scorer, run on the stored
  models and the stored per-map cache, reproduces the record's per-band counts exactly (checked on EMD-48794,
  EMD-51397, EMD-67098 and EMD-80335 for Structor with sequence, and on the three of them with a ModelAngelo model for
  ModelAngelo with sequence). No count of a model with residues removed was computed before this plan.
- The per-residue fields the output files carry (below), from their value ranges on those four maps only.

### Inputs (the sealed run's stored files; nothing is rebuilt)

- Maps: the 40 test maps of the record, in the record's order (the benchmark list's sets A then B), every map in
  every denominator. On EMD-80335 ModelAngelo's sequence model is empty: its point there is coverage 0 with no model
  residues, as in the record.
- Structor, with sequence: the written model `<EMDB>.cif` (grid frame), the model the record scored.
- ModelAngelo 1.0.13, with sequence: its written model (`seq.cif`), moved into the grid frame by the shift the record
  stored for it, the model the record scored.
- The deposited model per map: the record's cache file (deposited C-alphas in the grid frame, local resolution at each
  C-alpha, entity sequences, deposited protein heavy atoms).
- The scorer: the sealed test's frozen scoring harness (the development code that record used; not part of this
  repository), unchanged.

### Per-residue confidence

- **Structor**: the second-stage keep score of each residue (`keep_score` in `celeris.structor`, the score the keep
  cut 0.04 is applied to), which the build writes as B = 100 x keep score into the trace model `<EMDB>.trace.cif`.
  The trace model and the written model hold the same residues in the same order (refinement moves atoms, it does
  not add, remove or reorder residues). Each residue of the written model takes the score of the trace residue with
  the same index; this is checked per map (equal residue counts, median C-alpha distance of the index pairs below
  1.5 Å). A map failing the check is listed, and there residues are paired with the nearest trace C-alpha instead.
- **ModelAngelo**: its public documentation (README of the 1.0.13 release) does not describe a per-residue
  confidence, the B-factor column of its outputs, or its pruning. We use only what its output files carry, read as
  data (no program source was read):
  - primary: the B-factor column of the C-alpha in the scored model `seq.cif` (values 0 - 100; 49 - 91 % of residues
    at exactly 100 on the maps looked at);
  - secondary: the B-factor column of the same residues in `entropy_scores/seq.cif` (same residues and coordinates,
    graded values);
  - secondary, extending ModelAngelo's curve past its own coverage: its model before its post-processing,
    `seq_raw.cif`, ranked by that file's B-factor column, moved into the grid frame by the same stored shift (for
    EMD-80335, which has no stored sequence-model shift, the shift of its sequence-free model of the same map; the
    two candidate shifts are identical for maps with zero header start indices, which all 40 are).
  - In every case a higher value is taken as more confident. This is an assumption (the files do not say); if it
    were wrong, the curve would show precision rising as residues are added.
- If a builder's field has ties, residues with equal values enter together (the curve steps; no order is made up
  inside a tie). If ModelAngelo's field gives no usable ranking (a single value), its curve is the single point of
  its full model, and Structor's curve is compared against that point.

### Curves

For each builder and confidence field, cut-offs are the values at which a fixed share of the pooled model residues
(over the 40 maps) is dropped: 0, 2, 4, ..., 98 % (keep residues with confidence >= cut-off; repeated cut-offs from
ties are merged), plus the full model. At each cut-off and on each map the kept residues are scored again from
scratch with the frozen scorer: one-to-one matching within 3 Å (most pairs, then least total distance) recomputed on
the kept residues, links by `relink` on the kept residues' own atoms, register by `chain_register`.

- **Coverage (primary axis)**: `rec_3` = deposited residues matched within 3 Å / deposited residues (the record's
  recall within 3 Å, the backbone coverage of the review).
- **Precision**: `prec_3` = matched model residues / model residues kept, each model residue in the local-resolution
  band of its nearest deposited C-alpha (the record's definition).
- Secondary coverage axis: `seq_cov_any` (the record's headline sequence coverage, any copy).
- Secondary precision: `prec_in` (the harness's definition: the same share among kept model residues within 5 Å of a
  deposited protein heavy atom), which leaves out residues built where the deposited model has no atoms.
- Pooled: sums of numerators and denominators over maps, as in the record.

### Numbers

- **Primary**: Structor's pooled precision `prec_3` at ModelAngelo's own pooled coverage (its full scored model,
  `rec_3` 0.677), minus ModelAngelo's precision (0.929). Structor's precision at a coverage between two cut-offs is
  interpolated linearly in coverage between them.
- **Reverse**: Structor's pooled coverage at ModelAngelo's precision: the highest coverage at which Structor's curve
  reaches ModelAngelo's precision (interpolated), minus ModelAngelo's coverage. If Structor's curve does not reach it,
  we say so and give the highest precision it reaches and the coverage there.
- Both also with the secondary axis / precision (`seq_cov_any`; `prec_in`).
- **Resolution bands**: the record's local-resolution bands (< 3, 3-3.5, 3.5-4, 4-5, > 5 Å, and >= 3.5 Å), the
  primary number per band (coverage and precision both counted within the band, as in the record's band tables).
- **Per map** (secondary): on each map, Structor's precision at the cut-off where its coverage equals ModelAngelo's
  coverage on that map (interpolated on that map's own curve), minus ModelAngelo's precision there; the mean over maps.
  Maps where ModelAngelo's coverage is 0 are left out (precision undefined; counted). Where ModelAngelo's coverage is
  above Structor's full-model coverage, Structor's full model is used (counted).
- **Influence**: the primary difference with each map left out in turn (smallest and largest value, and which map).

### Intervals

95 % percentile bootstrap over maps, 2,000 draws, seed 0, drawn as in the record (`numpy.random.default_rng(0)`,
`integers(0, 40, size=(2000, 40))` over the maps in the record's order), so each draw resamples the same maps as the
record's draws. Paired: in each draw both builders' pooled curves, ModelAngelo's point and the interpolation are
computed from the same resampled maps, and the difference is taken in that draw. For the reverse number, the share of
draws in which Structor reaches ModelAngelo's precision is given, and the interval is over those draws.

### Figure

Precision (`prec_3`) against coverage (`rec_3`), pooled over the 40 maps: one line per builder (Structor by keep
score; ModelAngelo by the primary field, its full-model point marked, and the raw-model curve as a secondary line),
95 % bootstrap bands (pointwise percentile bands at each cut-off), the matched-coverage point marked; small multiples
for < 3 Å, 3-3.5 Å and >= 3.5 Å if they add information. Axes start at 0 unless all values lie far from it, in which
case the axis range is stated in the caption.

## Results

Plan commit: `bd56511bf0a2346aebcb34265318678235af2f7b` (the commit that added the plan above, before any
thresholded model was scored). Data: `records/data/structor-precision-coverage.json` (curves, numbers, intervals,
checks, arguments) and `records/data/structor-precision-coverage-counts.json` (per map, field and cut-off, the
numerator / denominator counts per band, from which the first file is computed). Script:
`scripts/structor_precision_coverage.py` (`score` on the stored models, `analyse` for the numbers and the figure).

### Checks

- On all 40 maps the full models, scored again, reproduce the record's per-band recall and precision counts exactly,
  for Structor and for ModelAngelo (39 maps; its model of EMD-80335 is empty).
- Structor's trace and written models have the same residue count on every map, and every map was paired by index
  (median C-alpha distance of the pairs below 1.5 Å on all 40); the planned nearest-neighbour fallback was not used.
- ModelAngelo's `entropy_scores/seq.cif` holds the same residues and coordinates as `seq.cif` on all 39 maps; its two
  stored shifts (sequence and sequence-free models) agree on all 40 maps.
- Cut-offs: 50 for Structor and for ModelAngelo's entropy-file field; 8 for the B column of ModelAngelo's written
  model (80 % of its residues pooled have B = 100, so its curve ends at coverage 0.593); 19 for its model before
  post-processing (ties at 100 there too; its curve ends at coverage 0.626).

### Primary

At ModelAngelo's own pooled coverage (recall within 3 Å 0.677, the record's value), Structor's residues ranked by
keep score had a pooled precision of 0.636 (95 % interval 0.376 - 0.996) against ModelAngelo's 0.929; the paired
difference was -0.293 (-0.474 to +0.009). The interval includes zero, narrowly; Structor was not more precise at
matched coverage. Reverse: Structor's pooled curve reached ModelAngelo's precision (0.929) only at coverage 0.106,
0.571 below ModelAngelo's (-0.697 to +0.069; reached in 99.95 % of draws). The highest pooled precision on
Structor's curve was 0.973 (coverage 0.032).

### Where the difference comes from

- **Per map** (39 maps; EMD-80335 left out, ModelAngelo coverage 0): Structor's precision at ModelAngelo's coverage on
  the same map minus ModelAngelo's precision: mean -0.015 (-0.045 to +0.005). Structor was higher on 29 maps, lower on
  9, equal on 1; 37 of the 39 differences lie within ±0.03 (largest +0.026). The two others are EMD-67098 (-0.475) and
  EMD-56390 (-0.249). On EMD-62170 and EMD-56390 ModelAngelo's coverage was above Structor's full-model coverage, and
  Structor's full model was used.
- **Leave one map out**: the pooled difference ranges from -0.313 (EMD-52475 left out) to +0.004 (EMD-67098 left
  out); with EMD-56390 left out it is -0.300. EMD-67098 (4.02 Å) holds 37,771 of Structor's 91,991 model residues,
  and on it Structor (like ModelAngelo without sequence) built a chain into much more of the map than the deposited
  model covers.
- **Residues near the deposited model** (`prec_in`, model residues within 5 Å of a deposited protein heavy atom): at
  ModelAngelo's coverage Structor's precision was 0.987 (0.969 - 0.997) against 0.991; difference -0.005 (-0.021 to
  +0.006). Structor reached ModelAngelo's 0.991 at coverage 0.576 (difference -0.102, -0.457 to +0.095). Full models:
  Structor 0.965 at coverage 0.810, ModelAngelo 0.991 at 0.677.
- **Sequence coverage axis** (`seq_cov_any`): ModelAngelo's full model is at 0.661 and Structor's full model at 0.661
  (0.6608), just below it, so the comparison is between the two full models: precision 0.597 against 0.929,
  -0.333 (-0.496 to -0.008), as in the record.

### ModelAngelo's own curves (secondary)

- B column of its written model: precision rises from 0.929 at coverage 0.677 to 0.944 at 0.593, where the tie at
  B = 100 ends the curve.
- B column of `entropy_scores/seq.cif` (same residues): a well-ordered ranking under the assumption "higher = more
  confident"; precision 0.949 at coverage 0.609, 0.989 at 0.375, 1.000 at 0.015.
- Model before post-processing (`seq_raw.cif`), ranked by its B column: full model coverage 0.879, precision 0.586
  (Structor's full model: 0.810, 0.597); at coverage 0.68 - 0.70 its precision (0.632 - 0.627) is within 0.006 of
  Structor's curve (0.637 - 0.628 at 0.675 - 0.700). ModelAngelo's written model lies far above this curve: its
  post-processing removes residues that a ranking by the raw model's B column does not single out.

### Per local-resolution band

Pooled over the 40 maps; coverage and precision counted within the band; value (95 % interval).

| Band | ModelAngelo coverage | ModelAngelo precision | Structor precision at that coverage | Difference | Structor coverage at ModelAngelo's precision |
|---|---|---|---|---|---|
| < 3 Å | 0.938 | 0.991 | 0.990 (0.973 - 0.999) | -0.001 (-0.007 to +0.003) | 0.929 (difference -0.009, -0.032 to +0.026) |
| 3-3.5 Å | 0.654 | 0.947 | 0.826 (0.560 - 0.998) | -0.121 (-0.317 to +0.023) | 0.139 (difference -0.516, -0.646 to +0.202) |
| 3.5-4 Å | 0.551 | 0.751 | 0.279 (0.184 - 0.992) | -0.472 (-0.525 to +0.072) | not reached (highest 0.494; reached in 36 % of draws) |
| 4-5 Å | 0.293 | 0.701 | 0.195 (0.076 - 0.985) | -0.506 (-0.525 to +0.026) | not reached (highest 0.252; 36 % of draws) |
| > 5 Å | 0.087 | 0.982 | 0.984 (0.851 - 0.992) | +0.002 (-0.101 to +0.009) | 0.092 (difference +0.005, -0.059 to +0.045) |
| ≥ 3.5 Å | 0.344 | 0.751 | 0.264 (0.154 - 0.989) | -0.487 (-0.523 to +0.058) | not reached (highest 0.500; 36 % of draws) |
| all | 0.677 | 0.929 | 0.636 (0.376 - 0.996) | -0.293 (-0.474 to +0.009) | 0.106 (difference -0.571, -0.697 to +0.069) |

The bands from 3.5 Å hold EMD-67098 (4.02 Å); their intervals span almost the whole range because a draw with or
without that map changes the pooled value.

### Figure

The manuscript figure is drawn by
`analyse --figure` with the light plot theme: (a-d) precision against coverage pooled over the 40 maps, all residues
and by local resolution, with pointwise 95 % bootstrap bands for Structor and for ModelAngelo's written-model
curve; (e) the same with precision counted among residues within 5 Å of the deposited model; (f) the per-map
differences against map resolution. Axes of a-e run from 0 to 1.

### Reading

At ModelAngelo's coverage, Structor's keep score does not bring its pooled precision to ModelAngelo's: the
pre-specified primary difference is -0.293 (-0.474 to +0.009). The difference is concentrated on two maps at 4.0 -
4.1 Å on which Structor built into density that the deposited model does not cover; on the other 37 maps the two
builders' precisions at the same coverage agree within 0.03, and among residues within 5 Å of the deposited model no
difference was detected. ModelAngelo's higher pooled precision comes from its post-processing: its model before that
step has a precision-coverage curve close to Structor's. Limitation: precision against a deposited model counts
residues in density that the depositors did not model as errors, whether or not that density is protein; whether
Structor's residues on EMD-67098 and EMD-56390 trace real chains was not assessed here.

## Deviations

- The figure adds two panels to the planned ones: (e) the pre-declared secondary precision (`prec_in`) and (f) the
  pre-declared per-map differences. No number was added or changed after the results were seen.

## Addendum: what the unmatched residues are (post-hoc check, 2026-12-14)

Asked after the results above: are the residues that match no deposited C-alpha on EMD-67098 and EMD-56390 (the two
maps that carry the pooled gap) protein that the deposited model leaves out, or false builds? This check was not part
of the committed plan; the plan's numbers above stand as reported. The classification rules below were written into
the script before it was run; nothing was changed after its output was seen.

Script `scripts/structor_unmatched_density.py` (`classify` on the deposited maps, the deposited models and the stored
models of the sealed test; `analyse`); data `records/data/structor-precision-coverage-classes.json` (per map and
builder) and `records/data/structor-precision-coverage-addendum.json` (summary, sensitivity rows); figure
`records/figures/structor-precision-coverage-addendum.png` / `.pdf`.

### Method

- Both builders' written models with sequence, on all 40 maps (so the check treats both alike). A model residue is
  unmatched when the sealed test's one-to-one matching within 3 Å leaves it without a deposited C-alpha.
- Map value per residue: the deposited map (as distributed), trilinear at its N, CA and C (CA alone where N or C is
  missing), mean, in standard deviations of the whole map. The deposited model's residues on the same map give the
  reference distribution. For the two maps, also the share of N / CA / C above the author contour level of the EMDB
  entry (EMD-67098 0.2, EMD-56390 0.06).
- Classes of unmatched residues:
  - **at modelled chains**: C-alpha within 5 Å of a deposited C-alpha (duplicates, overlaps, residues displaced from
    a modelled chain);
  - **supported**: further than 5 Å, map value at least the 10th percentile of the deposited residues' on that map;
  - **low density**: further than 5 Å and below that value.
- Copies: for each model chain with "supported" residues and at least 20 residues given sequence positions by the
  scorer's register, the C-alpha RMSD after superposition onto each deposited chain of the same entity by those
  positions; RMSD < 3 Å counts the chain's supported residues as a copy of a deposited chain.
- Sensitivity: Structor's precision at ModelAngelo's coverage (the primary number's computation, the record's
  bootstrap) with "supported" residues counted as right, (A) for Structor on the two maps only, (B) for both builders on
  all 40 maps.

### Entries

- EMD-67098 / 9XPH, "the structure of baseplate central region of phage phiKZ" (from an atlas of the intact phage),
  C1: 13 chains of 4 entities, 4,471 residues, matching the sample's stated copies (3 + 6 + 3 + 1). The map box holds
  much more than this region: Structor built 37,771 residues, ModelAngelo without sequence 37,378.
- EMD-56390 / 9TX7, "mature MPMV capsid hexamer 3-fold interface from capsid-like particles", C3: 6 chains of one
  entity, 1,332 residues. The map is a region of a capsid lattice.

### Counts

Unmatched residues by class (Structor / ModelAngelo, written models with sequence):

| Map | Model residues | Matched | At modelled chains | Supported | Low density |
|---|---|---|---|---|---|
| EMD-67098 Structor | 37,771 | 4,014 | 129 | 27,589 | 6,039 |
| EMD-67098 ModelAngelo | 6,013 | 3,567 | 22 | 2,164 | 260 |
| EMD-56390 Structor | 2,273 | 668 | 48 | 995 | 562 |
| EMD-56390 ModelAngelo | 1,288 | 699 | 21 | 463 | 105 |
| other 38 maps, Structor | 51,947 | 50,220 | 1,143 | 457 | 127 |
| other 38 maps, ModelAngelo | 42,055 | 41,611 | 259 | 171 | 14 |
| all 40 maps, Structor | 91,991 | 54,902 | 1,320 | 29,041 | 6,728 |
| all 40 maps, ModelAngelo | 49,356 | 45,877 | 302 | 2,798 | 379 |

(EMD-80335: ModelAngelo's model is empty. On the other 38 maps, 337 of Structor's 457 supported residues are on
EMD-63245.)

EMD-67098 (threshold 4.09 standard deviations; 98.9 % of the deposited N / CA / C lie above the author contour):

- Structor's supported residues: median map value 5.37 (matched residues 5.29), 99.98 % of their atoms above the
  author contour, median 42.7 Å from the nearest deposited C-alpha, in 1,299 runs (median length 12, longest 229).
  Above the threshold (which bounds this class by construction) their map values follow the distribution of the
  deposited and matched residues (figure; dotted line: the threshold).
- Low-density residues: median 3.54, 80.2 % of atoms still above the author contour, median 69.8 Å from the deposited
  model, in 581 runs (median length 4).
- 649 of the 27,589 supported residues carry a sequence position from the four given entities, and 32 lie in chains
  that superpose onto a deposited chain: the built density is mostly not further copies of the deposited proteins but
  other parts of the phage that the entry neither models nor names in its sequences.

EMD-56390 (threshold 7.47; 99.3 % of deposited atoms above the author contour):

- Structor's supported residues: median 9.46 (matched 11.13), 99.97 % above the contour, median 19.9 Å from the
  deposited model, 159 runs (median length 4, longest 22); 320 carry a sequence position, and 69 lie in chains that
  superpose onto a deposited chain (RMSD < 3 Å), consistent with neighbouring capsid subunits of the lattice that the
  deposited hexamer interface leaves out. ModelAngelo's supported residues on this map: 463, of which 294 in chains
  that superpose onto a deposited chain.
- Low-density residues: median 6.48, 95.9 % above the contour, median 34.0 Å away.

### Sensitivity (not the headline; the plan's primary number above stands)

Structor's pooled precision at ModelAngelo's coverage (0.677); value (95 % interval); difference Structor minus
ModelAngelo:

| Counting | Structor | ModelAngelo | Difference |
|---|---|---|---|
| As registered (deposited model only) | 0.636 (0.376 - 0.996) | 0.929 | -0.293 (-0.474 to +0.009) |
| (A) Structor's supported residues on EMD-67098 and EMD-56390 counted as right | 0.962 (0.938 - 0.997) | 0.929 | +0.033 (+0.002 to +0.094) |
| (B) supported residues counted as right for both builders, all 40 maps | 0.965 (0.940 - 0.998) | 0.986 | -0.021 (-0.039 to +0.007) |

(B) is the even-handed row: ModelAngelo also builds into the same unmodelled density (2,164 supported residues on
EMD-67098). Under (B) Structor reaches ModelAngelo's precision (0.986) at coverage 0.522 (difference -0.156, -0.245 to
+0.084).

### Reading

On both maps most of Structor's unmatched residues (82 % on EMD-67098, 62 % on EMD-56390) lie in density as strong as
that of the deposited model and far from it: protein that the deposited models leave out (other phage components on
EMD-67098; neighbouring lattice subunits on EMD-56390), not noise. Few are duplicates of modelled chains (0.4 % and
3 %). The rest (18 % and 35 %) are in weaker density, most of it still above the author contour, and cannot be told
apart from false builds by this test. Counting the supported residues as right for both builders, Structor's precision
at ModelAngelo's coverage is 0.965 against 0.986 (-0.021, -0.039 to +0.007): no difference detected, where the
registered comparison against the deposited model alone gave -0.293. Limitation: map value and distance show that the
density is there and is not modelled; they do not show that each built chain is traced correctly in it.

# Structor with sequences: unplaced chains past the stated composition

Question: the sealed test (`structor-sealed-test.md`) reported a precision within 3 Å of 0.597 for Structor with
sequence against 0.929 for ModelAngelo with sequence, at recall 0.810 against 0.677. Where do Structor's unmatched
residues come from, and can a rule remove the false ones without losing the recall?

This is a post-hoc study. The diagnosis below uses the sealed test's stored outputs, and the rule was chosen after
those results were known (the precision-coverage addendum had already shown that two maps carry the gap). No setting of
the rule was fitted: it has no free parameter. The rule was then checked on the 25 validation maps (unchanged models)
and on validation maps with a component left out of the sequences, and the 40 test maps were run once with it and once
with every chain kept.

Script `scripts/structor_unplaced_eval.py`; data `records/data/structor-unplaced-composition.json` (per map, per band
and rule: the recall and precision counts; bootstrap intervals over maps, 2,000 draws, seed 0). Matching, bands and
denominators are those of the sealed test (C-alpha within 3 Å, one to one; local-resolution bands of the nearest
deposited C-alpha).

## Where the unmatched residues are (sealed test, stored models)

A model residue is *placed* when its chain holds a residue registered to a sequence position, and *unplaced* otherwise
(poly-Ala chains). Pooled over the 40 maps:

| Residues | Precision | Recall |
|---|---|---|
| whole model (the sealed test's numbers) | 0.597 | 0.810 |
| placed chains only | 0.959 | 0.690 |
| unplaced chains only | 0.189 | 0.120 |
| ModelAngelo with sequence | 0.929 | 0.677 |

- Of the 37,089 unmatched residues, 34,217 are in unplaced chains more than 5 Å from any deposited C-alpha (density the
  deposited model leaves out: other components of a phage baseplate on EMD-67098, neighbouring capsid subunits on
  EMD-56390; the addendum of `structor-precision-coverage.md` shows that this density is as strong as the deposited
  model's). 1,310 lie within 5 Å of a deposited C-alpha (displaced residues: 481 placed, 829 unplaced), 1,552 placed
  residues lie further away, and 10 duplicate a matched model residue (classes from the script's `unmatched` field).
- The unmatched residues are mostly not in placed chains: placed chains alone are at precision 0.959 (ModelAngelo
  0.929). Most false residues come from what is kept: every traced chain is written, placed or not.
- Removing all unplaced chains would cost recall (0.810 to 0.690): on low-resolution maps most of a correct trace is
  unplaced (EMD-71771: recall 0.539 to 0.055).
- Keeping only unplaced chains close to the placed model does not separate the two: within 6 / 10 / 15 Å of a placed
  C-alpha, precision 0.757 / 0.688 / 0.655 at recall 0.749 / 0.775 / 0.787.

## The rule (`unplaced` composition, opt-in)

Status (2026-12-22): an opt-in setting, not the default (`unplaced` keep is). The rule was found after the sealed
test's results; it becomes a default only after a check on maps not used to find it. That check (below) failed on 53
held-out maps: pooled precision +0.037 at recall -0.002, but two maps lost more than 0.02 of recall.


With sequences, the stated composition bounds the model. Residues placed in a sequence always stay. The unplaced
chains nearest the placed model (least C-alpha distance) are then kept while the model holds no more residues than the
components: the sum over entities of sequence length x copies, where copies are the stated copies, or the copies that
the placed residues fill (their count / the sequence length, rounded up) when that is more. The rest go to the pruned
candidates, and the job warns with their number. `keep` writes every chain (the previous behaviour), `drop` only the
placed chains. With a start model every piece is kept.

The copies clause was first written as "the number of copies that hold any placed residue". The single run on the
test maps showed that this defeats the rule on a box cut from a lattice: on EMD-56390 (6 stated copies) the register
spreads its placed residues over 11 copies, which lifts the bound past the whole trace. The clause was changed to the
copies the placed residues fill. The test numbers of the changed rule below are therefore replayed on that run's
outputs, not a second run. The replay follows the job's rule with the run's rows (which residues are placed, in which
entity) and the deposited chains as the stated copies; it does not break ties of distance by score as the job does.
On the stored models of the sealed test there are no rows: placed residues are those of chains not all ALA, and only
the deposited copies count.

## Validation maps (development)

- 25 validation maps, Structor at its defaults with the deposited copies stated: the rule changes no model (pooled
  precision 0.480 and recall 0.766 before and after; one map, EMD-39215, has a 30,303-residue trace of a map whose
  deposited model holds a part of it, and its placed residues fill the copies, so nothing is removed).
- The same maps with one entity left out of the sequences (6 maps with several entities; the deposited residues of the
  left-out entity are removed from the truth), keep runs, rule replayed:

| Map (entity left out) | Keep: residues, precision, recall | Composition: residues, precision, recall |
|---|---|---|
| EMD-36569 (1) | 2,203, 0.172, 0.758 | 499, 0.625, 0.625 |
| EMD-39391 (2) | 1,311, 0.667, 0.992 | 879, 0.995, 0.992 |
| EMD-40201 (4) | 2,760, 0.966, 0.993 | 2,760, 0.966, 0.993 |
| EMD-40630 (2) | 738, 0.306, 0.996 | 246, 0.919, 0.996 |
| EMD-41422 (3) | 2,373, 0.272, 0.932 | 693, 0.925, 0.925 |
| EMD-43736 (3) | 1,254, 0.561, 0.338 | 1,254, 0.561, 0.338 |
| pooled | 0.516, 0.777 | 0.857, 0.767 |

On three maps the rule removes the left-out component's chains at no recall cost (EMD-41422: -0.007); on EMD-36569 the
register put part of the remaining sequence into the left-out component's density, those placed chains stay, and the
bound leaves out correct unplaced chains: precision 0.172 to 0.625, recall 0.758 to 0.625. The job's warning names the number of residues
left out and the two remedies (add the missing component, or `unplaced` keep).

## Test maps

Pooled over the 40 maps; value [95 % interval]; ModelAngelo with sequence 0.929 [0.841, 0.993] precision and 0.677
[0.540, 0.802] recall (the sealed test's comparator outputs, rescored by the script).

| Models | Precision | Recall | Precision minus ModelAngelo | Recall minus ModelAngelo |
|---|---|---|---|---|
| stored models of the sealed test (frozen code, every chain kept) | 0.597 [0.342, 0.975] | 0.810 [0.709, 0.895] | -0.333 [-0.504, -0.018] | +0.133 [+0.084, +0.189] |
| the same, rule replayed (deposited copies) | 0.941 [0.899, 0.975] | 0.808 [0.708, 0.892] | +0.011 [-0.031, +0.066] | +0.131 [+0.082, +0.188] |
| run of 2026-12-22, `unplaced` keep (this code; trace stage, no refinement) | 0.599 [0.343, 0.977] | 0.810 [0.709, 0.895] | -0.331 [-0.504, -0.016] | +0.133 [+0.084, +0.189] |
| the same run, the shipped rule replayed | 0.933 [0.876, 0.977] | 0.808 [0.707, 0.893] | +0.004 [-0.027, +0.040] | +0.131 [+0.082, +0.189] |
| run of 2026-12-22, `unplaced` composition with the first copies clause (as run) | 0.827 [0.653, 0.977] | 0.810 [0.709, 0.894] | -0.102 [-0.188, -0.016] | +0.133 [+0.084, +0.189] |

Shipped rule minus keep on the run of 2026-12-22: precision +0.334 [0.000, +0.541], recall -0.002 [-0.005, 0.000]
(the intervals reach 0 because only two maps change). The keep run reproduces the sealed test's numbers without the
refinement (0.599 / 0.810 against 0.597 / 0.810).

Two maps carry the change: EMD-67098 (13 deposited chains of 4 entities, 4,471 residues, in a box with much more of
the phage) and EMD-56390 (a capsid lattice region, 1,332 residues). On the keep run of 2026-12-22 with the shipped rule
replayed: EMD-67098 37,680 residues at precision 0.106 to 5,577 at 0.699, recall 0.959 to 0.934; EMD-56390 2,229 at
0.306 to 1,332 at 0.496, recall 0.835 to 0.810. The other 38 maps are unchanged.

## Reading

- Structor's low precision on the sealed test came from writing every traced chain, placed in a sequence or not, in
  boxes that hold more than the stated components. Its placed chains were as precise as ModelAngelo's model.
- Bounding the model by the stated composition brings the precision to ModelAngelo's (+0.004, interval -0.027 to
  +0.040 on the run of this code; 0.599 -> 0.933 against keep) at the same recall advantage (+0.131). The change
  concerns two of the 40 maps.
- Costs: recall falls where placed chains sit in unstated density (EMD-56390, -0.025; EMD-36569 with a component
  left out, -0.133). No change on the validation maps with complete sequences.
- Not addressed: sequence coverage and accuracy at 3.5 Å and coarser (sealed test: coverage 0.292 against 0.325), which
  depend on the register and the residue-type network.

## Hold-out check (protocol fixed 2026-12-22, before any run)

Question: does the composition rule, unchanged, raise the precision without losing recall on maps that played no part
in finding it? Script `scripts/structor_unplaced_heldout.py` (cases / run / score); data
`records/data/structor-unplaced-heldout.json` (per case and arm: residues, matched, precision, recall, F1; pooled
values, intervals and the verdict). Nothing in this section is changed after the results are seen; the results are
added below it.

- Maps: every entry of the two model-refinement benchmark sets (`model-benchmark.md`'s 19 entries and the 36 entries
  of `model-refine-heldout.md`; deposited EMDB maps with a fitted PDB model, released 2026-05 to 2026-11, 2.1 - 4.5 Å),
  minus (1) entries in any part of the tracer's split (training, the 25 validation maps, the 40 sealed test maps: the
  rule was found on the test maps and checked on the validation maps), and (2) entries with a protein entity that
  shares at least half of its 8-residue words with an entity of a test or validation map. The kept maps get case IDs
  H01, H02, ... in list order; the record names no entries. The composition rule was not looked at on any of these
  maps before this protocol. (Ten of the first set's entries were used for the start-model mode's record,
  `structor-start.md`, whose plain Structor arm keeps every chain; nothing of the rule was chosen there.)
- Code and weights: this branch's commit that adds this section (its hash is given with the results), weights
  `structor-w2.pt` as in the sealed test; the rule as shipped (opt-in): `structor_trace.composition_budget` /
  `beyond_composition`.
- Inputs per map: the full deposited map read as the Structor job reads it (padded to a cube), its reported
  resolution, the deposited model's protein entities (canonical sequences) with copies = the entity's chains in the
  deposited model (the sample a user would state; identical sequences merged as the job merges them). No symmetry,
  hand check, mask, nucleic acid or refinement: the trace stage, as in the test run above.
- Arms: the detector runs once per map; `structor.trace_map` then runs twice on the same candidates, `unplaced` keep and
  `unplaced` composition.
- Metrics: the arm's C-alphas matched one to one within 3 Å to the deposited protein C-alphas (all chains, first
  conformer; most pairs, then least total distance); precision = matched / model residues, recall = matched /
  deposited residues, F1 = 2PR / (P + R); pooled sums over maps; 95 % bootstrap intervals over maps (2,000 draws,
  seed 0). A map that fails in a run scores 0 in both arms and stays in the denominators.
- Verdict, fixed now. A map is worse when composition's F1 is lower than keep's by more than 0.005 or its recall by
  more than 0.02. FAIL: any map worse, or pooled precision lower than keep's, or pooled recall lower by more than
  0.01. INCONCLUSIVE: not FAIL and the rule changes fewer than 3 maps (no harm shown, but not the gain). PASS:
  otherwise. Only a PASS lets the rule be proposed as the default; the owner decides.

### Results (2026-12-22): FAIL

- Code: the protocol commit `dcc45de11` for the runs (a claim file per case was added to the runner so that several
  workers could share the list; it changes nothing in a run), and the scorer as corrected before any scoring in
  `1c25e0063` (verdict on unrounded values; modified amino acids of the protein chains kept in the reference; a map
  without readable protein entities refused instead of traced without sequences; the word-overlap exclusion on the
  candidate's own words, which can only exclude fewer maps than the first version, and no candidate shared more than
  0.35 of its words under either reading). 53 maps kept, 2 excluded (both in the tracer's split), no map without inputs.
  No run failed. 43 maps ran on the CPU, 10 on a GPU; both arms of a map always ran in one process on the same candidates.
- The rule changed 6 of 53 maps; on 38 the two traces are identical, on the other 9 (GPU runs) the residue and
  matched counts are identical and the coordinates differ in the last digits.

| | precision | recall | residues | matched |
|---|---|---|---|---|
| keep, pooled | 0.7745 [0.591, 0.933] | 0.8645 [0.809, 0.914] | 96,339 | 74,617 |
| composition, pooled | 0.8114 [0.645, 0.941] | 0.8628 [0.806, 0.913] | 91,777 | 74,471 |
| composition - keep | +0.037 [+0.003, +0.066] | -0.0017 [-0.005, 0.000] | | |

| map | res Å | deposited | keep P / R / F1 | composition P / R / F1 |
|---|---|---|---|---|
| H02 | 3.24 | 1,350 | 0.773 / 0.879 / 0.822 | 0.842 / 0.879 / 0.860 |
| H17 | 3.54 | 1,461 | 0.110 / 0.992 / 0.197 | 0.131 / 0.992 / 0.231 |
| H27 | 2.80 | 417 | 0.772 / 0.918 / 0.839 | 0.901 / 0.918 / 0.910 |
| H36 | 3.34 | 1,062 | 0.813 / 0.976 / 0.887 | 0.976 / 0.976 / 0.976 |
| H51 | 4.00 | 306 | 0.816 / 0.899 / 0.855 | 0.863 / 0.863 / 0.863 (worse: recall -0.036) |
| H53 | 4.20 | 696 | 0.163 / 0.833 / 0.273 | 0.282 / 0.639 / 0.391 (worse: recall -0.194) |

- Verdict by the fixed rule: FAIL (two maps lose more than 0.02 of recall). The rule stays opt-in; it is not proposed as
  the default.
- Readings (after the verdict; they change nothing in it): where the rule fires on a map whose deposited model covers the
  map (H02, H27, H36) it removes residues without losing a matched one. H17 and H53 hold far more protein than the
  deposited model (placed residues 11,071 and 1,417 against 1,461 and 696 deposited): the stated sample, taken from the
  deposited chains, likely understates the map's content, and on H53 the pieces nearest the placed chains are not the ones the
  deposit modelled, so correct residues go (135 matched fewer). H51 (4.0 Å) loses 11 correct residues with 31 removed. A
  user who states fewer copies than the map holds meets the H53 case; the help text says the rule keeps residues only
  up to the stated composition.

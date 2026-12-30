# Building missing side chains: calibration

RefineModel's side-chain building (setting `build_side_chains`; the model editor's *Build side chains*) builds the side
chains of residues truncated at CB or CA and keeps each only when a density test passes (docs/wiki/refinemodel.md). This
page records how its acceptance rule was chosen on 15 development cases and what it did there at each resolution. The
test of the rule on held-out structures, reported in the Celeris 0.4.4 manuscript (Supplementary Note 5), is summarised
under "Held-out test" below.

## Data

Deposited models with their half maps (EMDB), heavy atoms of the amino acids, the first alternate conformer:

| Entry | Map | Resolution (Å) | Residues | Side chains stripped | Deposited stubs |
|---|---|---|---|---|---|
| beta-galactosidase | 6CVM / EMD-7770 | 1.9, made 2.5 / 3.0 / 3.5 / 4.0 / 4.5 | 4,084 | 873 (chain A) | 0 |
| apoferritin (24-mer) | 7A4M assembly / EMD-11638 | 1.22, made 2.5 / 3.5 / 4.5 | 4,128 | 608 (4 chains) | 0 |
| SLC19A3 (membrane) | 8S4U / EMD-19716 | 3.09, and made 4.0 | 502 | 423 | 0 |
| nhTMEM16 (membrane) | 8TPQ / EMD-41481 | 3.35 | 1,154 | 892 | 108 |
| VirB4 dimer | 7O43 / EMD-12717 | 3.4 | 1,569 | 1,217 | 142 |
| CRL4-DDB1-CRBN complex | 9UUQ / EMD-64515 | 3.41 | 2,581 | 2,264 | 39 |
| TAP (membrane) | 9N65 / EMD-49049 | 3.7 | 1,121 | 951 | 1 |
| TRPM8 tetramer (membrane) | 6NR4 / EMD-0489 | 4.3 | 3,036 | 508 (chain A) | 732 |

- beta-galactosidase (6CVM, EMD-7770) and mouse apoferritin (7A4M assembly, EMD-11638) were made worse to 2.5 - 4.5 Å:
  both half maps blurred by B = 10 d² (Å²) and given independent white noise of the variance that brings
  their FSC to 0.143 at d. Chain A of beta-gal and four of the 24 apoferritin chains were stripped, the other chains kept
  whole (they are the stripped residues' neighbours).
- The other entries are used as deposited, at their own resolution. "FSC reached" in the tables is the unmasked half-map
  FSC 0.143 crossing (the deposited resolutions are masked).
- Stripped: every residue of the stripped chains with a complete side chain past CB, cut to CB. Deposited stubs: residues
  the authors left truncated; they are candidates like the stripped ones but have no answer, and should mostly stay
  truncated.

## Measures

Built against half map 1, tested on half map 2 (the job's default); the in-sample column tests on the full map instead.

- precision: built side chains with chi1 within 40° of the deposited one / built;
- recall: built and right / stripped; "chi1 any": right / stripped if every stripped residue were kept (the rotamer
  choice alone);
- weak: stripped residues whose deposited side chain has little density in the full map at that resolution (mean map
  along it under 1 solvent sd, or under 0.3 of its backbone's: the test's own measures on the deposited coordinates);
  false on weak = built / weak;
- SC RMSD: median side-chain RMSD (atoms past CB, symmetric atoms swapped) of the built ones.

## The rule

Four tests on the half map the side chain was not built against; a residue passing all four keeps its side chain:

| Test | Threshold |
|---|---|
| side-chain Q-score - Q expected at the local resolution | ≥ -0.35 |
| side-chain Q-score - the residue's backbone (N, CA, C, O) Q-score | ≥ -0.30 |
| mean map along the side chain / over N, CA, C | ≥ 0.35 |
| mean map along the side chain / solvent sd | ≥ 2 |

Chosen by a sweep over 9,828 rules (Q margin -0.6 - 0, backbone margin none or -0.6 - 0, ratio 0.2 - 0.6, z 0 - 3), each
case one vote: the rule with the highest mean recall among those with mean precision ≥ 0.85 and at most 10 % of the
weak-density side chains built (in the sweep: recall 0.51, precision 0.85, weak built 6.5 %; the 15 cases built again
with the builder of the held-out test: precision 0.851, recall 0.529, weak built 0.051 over the cases with at least 10
weak side chains). Two neighbours of it on the same
front: z ≥ 3 (recall 0.46, deposited stubs built 14 % instead of 22 %, but SLC19A3's own 3.1 Å map loses a third of its
side chains: its solvent sd is high) and no backbone test with Q margin -0.6, ratio 0.4 (recall 0.60, precision 0.81,
stubs 62 %). The backbone-relative Q test is needed because right side chains in an unsharpened map at 3.5 Å read
Q - Q_expected -0.26 (median, apoferritin), so a Q test against the expected value alone rejects half of them; the
side chain's Q against its own backbone's does not depend on the map's filtering.

What the four tests measure is whether there is side-chain density, not whether the rotamer is right: right and wrong
rotamers have the same density ratio and z at 3.4 Å and coarser (VirB4: ratio median 0.55 vs 0.51). Making the test
stricter at 4 - 4.5 Å raises precision by a few percent at most (beta-gal 4.5 Å: 69 % -> 75 % while recall falls 50 %
-> 15 %); there the limit is the rotamer choice (chi1 any).

## Results

| Case | Res (Å) | FSC reached | Stripped | Built | Precision | Recall | chi1 any | Weak | False on weak | Stubs built | SC RMSD (Å) | In-sample built / precision |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| apoferritin 7A4M | 2.5 | 2.53 | 608 | 457 | 99 % | 74 % | 95 % | 101 | 0 % | - | 0.25 | 480 / 99 % |
| beta-gal 6CVM | 2.5 | 2.5 | 873 | 744 | 95 % | 81 % | 92 % | 44 | 2 % | - | 0.23 | 745 / 95 % |
| beta-gal 6CVM | 3.0 | 2.99 | 873 | 663 | 94 % | 71 % | 87 % | 32 | 6 % | - | 0.29 | 680 / 93 % |
| SLC19A3 8S4U | 3.09 | 3.71 | 423 | 347 | 92 % | 75 % | 88 % | 10 | 20 % (2) | - | 0.27 | 377 / 92 % |
| nhTMEM16 8TPQ | 3.35 | 3.84 | 892 | 520 | 90 % | 53 % | 83 % | 29 | 3 % | 6 / 108 | 0.42 | 663 / 88 % |
| VirB4 7O43 | 3.4 | 4.31 | 1,217 | 825 | 84 % | 57 % | 77 % | 46 | 11 % | 48 / 142 | 0.59 | 949 / 82 % |
| CRL4 9UUQ | 3.41 | 4.24 | 2,264 | 1,345 | 83 % | 49 % | 75 % | 173 | 8 % | 12 / 38 | 0.58 | 1,625 / 80 % |
| beta-gal 6CVM | 3.5 | 3.47 | 873 | 569 | 88 % | 57 % | 78 % | 29 | 7 % | - | 0.47 | 569 / 88 % |
| apoferritin 7A4M | 3.5 | 3.5 | 608 | 277 | 92 % | 42 % | 87 % | 128 | 4 % | - | 0.41 | 358 / 92 % |
| TAP 9N65 | 3.7 | 7.32 | 951 | 455 | 83 % | 40 % | 75 % | 163 | 6 % | 1 / 1 | 0.59 | 591 / 80 % |
| beta-gal 6CVM | 4.0 | 3.99 | 873 | 536 | 81 % | 50 % | 70 % | 25 | 4 % | - | 0.63 | 537 / 81 % |
| SLC19A3 8S4U | 4.0 | 4.03 | 423 | 275 | 71 % | 46 % | 62 % | 15 | 7 % | - | 0.84 | 282 / 70 % |
| TRPM8 6NR4 | 4.3 | 5.03 | 508 | 211 | 73 % | 31 % | 62 % | 113 | 2 % | 189 / 732 | 0.65 | 248 / 74 % |
| beta-gal 6CVM | 4.5 | 4.49 | 873 | 570 | 73 % | 48 % | 64 % | 20 | 25 % (5) | - | 0.87 | 565 / 73 % |
| apoferritin 7A4M | 4.5 | 4.71 | 608 | 214 | 77 % | 27 % | 68 % | 199 | 7 % | - | 0.88 | 279 / 75 % |

Short side chains (Ser, Thr, Val, Cys: one or two atoms past CB) over all cases: precision 76 %, weak ones built 10 %,
deposited stubs built 31 %; the others 89 %, 5 % and 24 %. A one-atom side chain lies inside its CB's density at 3 Å:
in a synthetic test (a 3 Å model map from which some side chains were left out) two serines and a valine whose side
chains were missing from the map pass the test, the longer ones do not.

The table above is the sweep's run. The development values of the held-out test below come from a rebuild of the same
15 cases, so that both columns of that test come from one builder and one scorer.

## Resolution dependence

- 2.5 - 3.1 Å: 92 - 99 % of the built side chains have chi1 within 40° of the deposited one; 71 - 81 % of the
  stripped side chains come back (74 % for apoferritin, whose surface side chains are weak at 2.5 Å once degraded);
  median side-chain RMSD 0.23 - 0.29 Å.
- 3.3 - 3.7 Å: precision 83 - 92 %, recall 40 - 57 %, side-chain RMSD 0.41 - 0.59 Å. The real maps (VirB4, CRL4, TAP,
  nhTMEM16) are a little below the degraded ones at the same nominal resolution: their deposited side chains are
  themselves less certain, and chi1 any is 75 - 83 %.
- 4.0 - 4.7 Å: precision 71 - 81 %, recall 27 - 50 %, RMSD 0.63 - 0.88 Å. Chi1 any (62 - 70 %) is the ceiling: a built
  side chain at this resolution is a plausible rotamer that has density, not a determined one.
- Weak-density side chains: at most 11 % built in every case with more than 30 of them (VirB4 5 of 46); the two
  higher values are 2 of 10 and 5 of 20.
- Deposited stubs (no truth; the authors left them truncated): 6 % built in nhTMEM16, 26 % in TRPM8 (4.3 Å), 32 - 34 %
  in CRL4 and VirB4. In VirB4 these stubs are mostly Glu / Asp / Lys / Arg / Ser and their built side chains read a
  density ratio of 0.50 (median), like the side chains the authors did build (0.55), but a lower Q (-0.39 against the
  expected, built ones -0.13): density beside the stub that the Q test lets through. A stricter z (≥ 3) cuts these builds
  from 22 % to 14 % on average (TRPM8 189 -> 36) at the cost of a tenth of the recall.
- In-sample (the full map as the test, as without half maps): 3 - 30 % more side chains kept at a precision lower by 0 -
  3 %.

## Held-out test

With the rule, the builder, the endpoints and the criteria fixed before any held-out case was built
([sidechain-heldout](../records/benchmarks/sidechain-heldout.md); data
[sidechain-heldout-chi1named-044.json](../records/data/sidechain-heldout-chi1named-044.json)), 30 single-particle EMDB
entries with two half maps and 3,000 - 40,000 deposited atoms were drawn with a fixed seed, ten in each of three
resolution bins (2.0 - 2.75, 2.75 - 3.5 and 3.5 - 4.5 Å), leaving out the development entries, the entries of the
model-refinement benchmark and every entry related to one of these or to an earlier draw. Of the 30 entries, 28 were
scored (one holds nucleic acid only; one was excluded by the map-model mismatch rule fixed in advance). The rule held by
all three criteria: the held-out precision (χ1 within 40°) was 0.847 (95 % bootstrap interval 0.807 - 0.882, criterion
at least 0.80 for the lower bound), the rate of building into weak density 0.063 (0.037 - 0.094; criterion at most
0.10), and the held-out precision was not lower than the development precision by more than 0.10 in any bin (-0.041,
+0.013 and -0.074). Recall was 0.593 (0.532 - 0.651) and the complete correctness of the built side chains 0.676. By
bin, the precision was 0.933, 0.891 and 0.728 at 2.0 - 2.75, 2.75 - 3.5 and 3.5 - 4.5 Å, and the rate of building into
weak density 0.093 at 3.5 - 4.5 Å. With χ1 taken under the symmetric naming of the valine Cγ atoms, the held-out
precision was 0.854 (0.815 - 0.888).

## Reproducing

`scripts/sidechain_eval.py` makes the degraded maps, runs the build on every case, sweeps the rules and writes the
tables (usage in its docstring).

# Exemplar Build here: deleted stretches and chain ends built again in EMDB maps

Question: does Build here (Structor's detector and builder run on the unbuilt density around a chain end, the chain
continued step by step, a gap of the chain taken by Structor on its density corridor) rebuild missing stretches and
chain ends as well as Fill gap / Extend and the Structor pipeline do, and does it leave density the model already
explains alone? Script `scripts/buildhere_eval.py`; code `celeris/modelgrow.py`; record
`records/data/exemplar-build-here.json`.

## Protocol

Four EMDB entries with deposited models, 2.21-3.1 Å, two with half maps (cases case_bh22, case_bh25, case_bh30,
case_bh31; the number is the resolution in tenths of an Å). The records keep the entries as anonymous case IDs;
their accession codes are not part of the public record. Each model was loaded as an Exemplar session (one
conformer kept, not refined, `--place none`).

Selection (deterministic, seed 0): runs of peptide-linked, consecutively numbered amino acids of 30 or more residues;
two internal stretches each of 5, 10, 20 and 40 residues whose median backbone density z is at least 1.0 and whose
lowest residue z is at least 0.3, with 3 residues kept on either side and no overlap; and the 10-residue ends of the
longest runs where those ends are real chain ends with median z of at least 1.0 (one N end and one C end per case
where they exist). Each stretch is deleted and built again from the same start by each method:

- a: Fill gap (stretches) or Extend (ends) with the deposited types: residue-by-residue growth, each end stopping
  where the density fails, the junction closed when the ends meet.
- b: Build here, Continue chain from the residue before the stretch (the residue after it for an N end) with the
  chain's sequence: 18 Å sphere, 2.75 Å zone around the model's atoms (1.8 Å around side chains and free ends), at
  most the deleted number of residues. At an end facing a gap of its chain of more than 6 residues, Structor on the
  gap's density corridor first, kept only when it closes the gap in its length. Otherwise 5 residues per step; a step
  that stops at a gap continues there with the corridor's runs from the anchors whose register fits the sequence, and
  4 residues or fewer left go to Fill gap.
- b2: Build missing parts on the stretch with compare off: Structor's path of exactly the gap's length between the
  two anchors; else Structor on the gap's corridor (the runs from the anchors that fit the register) and Fill gap for
  the rest; Fill gap alone when neither builds.
- d: Structor on the gap's density corridor alone (`modelgrow.corridor_gap`, runs from the anchors accepted), stretches
  only.
- c: the Structor pipeline (`structor.build`: detector, builder, register on the chain's sequence, backbone, refinement,
  side chains) with its region set to the voxels within 5 Å of the deleted residues' atoms. This region is taken from
  the deposited residues and so tells Structor where the missing chain lies; methods a, b, b2 and d get only the
  anchor residues and the map. c is therefore an upper reference, not a like-for-like comparison.

The corridor (b, b2, d) comes from the map and the kept model only: the voxels inside the ellipsoid whose summed
distance to the two anchors' C-alphas is at most (gap residues + 1) x 3.8 Å, at half the anchors' backbone density
level or above, more than 2.75 Å from every kept atom, in connected pieces that come within 5 Å of an anchor's C-alpha.
Structor runs there without refinement and side chains; the splice into the model is refined with rotamers.

Measures against the deposited residues: residues built of those deleted; C-alpha rmsd (by residue number; for c, each
deposited C-alpha paired with the nearest Structor C-alpha within 3 Å); register (the nearest deposited C-alpha is the
residue's own; for c, the residue is named by the sequence at the deposited position); types equal; all-atom clashes
touching the rebuilt residues (MolProbity's rule, in the model within 10 Å); Ramachandran outliers; seconds per residue
built (each method's own wall time including scans and refinement).

Null test: Build here at the C-alpha of 20 residues drawn from inside the complete
deposited model (8 linked residues or more on either side), no sequence, must add nothing; residues added are counted.

Rows: a and c from the first runs of this record (their code has not changed since); b, b2, d and the null test from
the corridor runs; b on the 5-residue stretches from a run with the final threshold (walk first at gaps of 6 residues
or fewer; the corridor run had tried the corridor first at every gap over 4 residues, kept in the data file as
`corridor_first_b_5`, 35 of 40 residues at 0.99 Å). b on gaps over 6 residues, b at ends and b2 are the same code
path under both thresholds.


### case_bh22 (2.21 Å)

| stretch | method | built | Cα rmsd (Å) | within 1 Å | register | clashes | Rama outliers | s / residue | stop / how |
|---|---|---|---|---|---|---|---|---|---|
| stretch 5 (C 56-60) | a | 4 / 5 | 0.97 | 0.75 | 1.00 | 0 | 0 | 13.45 | not closed, 1 left |
| stretch 5 (C 56-60) | b | 5 / 5 | 0.49 | 1.00 | 1.00 | 0 | 0 | 12.78 | the gap closed |
| stretch 5 (C 56-60) | b2 | 4 / 5 | 0.97 | 0.75 | 1.00 | 0 | 0 | 8.30 | fill_gap, not closed |
| stretch 5 (C 56-60) | d | 0 / 5 | - | - | - | - | - | - | nothing: Structor built nothing in the corridor, not closed |
| stretch 5 (C 56-60) | c | 5 / 5 | 0.55 | 1.00 | 1.00 | 6 | 0 | 5.74 | 22 residues built in the region |
| stretch 5 (C 214-218) | a | 3 / 5 | 0.59 | 1.00 | 1.00 | 0 | 0 | 13.63 | not closed, 2 left |
| stretch 5 (C 214-218) | b | 0 / 5 | - | - | - | - | - | - | no unbuilt fragment continues the chain from this end |
| stretch 5 (C 214-218) | b2 | 3 / 5 | 0.59 | 1.00 | 1.00 | 0 | 0 | 11.10 | fill_gap, not closed |
| stretch 5 (C 214-218) | d | 0 / 5 | - | - | - | - | - | - | nothing: Structor built nothing in the corridor, not closed |
| stretch 5 (C 214-218) | c | 5 / 5 | 0.61 | 1.00 | 1.00 | 3 | 0 | 6.02 | 24 residues built in the region |
| stretch 10 (B 315-324) | a | 9 / 10 | 2.29 | 0.78 | 0.89 | 11 | 2 | 9.91 | not closed, 1 left |
| stretch 10 (B 315-324) | b | 10 / 10 | 0.53 | 1.00 | 1.00 | 0 | 0 | 4.78 | the gap closed |
| stretch 10 (B 315-324) | b2 | 9 / 10 | 2.29 | 0.78 | 0.89 | 11 | 2 | 7.93 | fill_gap, not closed |
| stretch 10 (B 315-324) | d | 0 / 10 | - | - | - | - | - | - | nothing: no Structor run from an anchor fits the sequence (8 residues in the co, not closed |
| stretch 10 (B 315-324) | c | 10 / 10 | 0.64 | 0.90 | 1.00 | 5 | 0 | 3.35 | 28 residues built in the region |
| stretch 10 (C 177-186) | a | 8 / 10 | 2.34 | 0.38 | 0.62 | 2 | 0 | 8.74 | not closed, 2 left |
| stretch 10 (C 177-186) | b | 10 / 10 | 0.76 | 0.80 | 1.00 | 0 | 0 | 0.93 | the gap closed |
| stretch 10 (C 177-186) | b2 | 10 / 10 | 0.83 | 0.80 | 1.00 | 3 | 0 | 0.58 | structor |
| stretch 10 (C 177-186) | d | 10 / 10 | 0.77 | 0.80 | 1.00 | 0 | 0 | 0.80 | corridor |
| stretch 10 (C 177-186) | c | 10 / 10 | 0.69 | 0.90 | 1.00 | 5 | 0 | 3.10 | 38 residues built in the region |
| stretch 20 (A 34-53) | a | 20 / 20 | 1.52 | 0.80 | 0.90 | 0 | 0 | 7.38 | closed |
| stretch 20 (A 34-53) | b | 20 / 20 | 0.61 | 1.00 | 1.00 | 0 | 0 | 0.60 | the gap closed |
| stretch 20 (A 34-53) | b2 | 20 / 20 | 0.55 | 1.00 | 1.00 | 0 | 0 | 1.02 | structor |
| stretch 20 (A 34-53) | d | 18 / 20 | 0.54 | 1.00 | 1.00 | 0 | 0 | 0.39 | corridor (ends), not closed |
| stretch 20 (A 34-53) | c | 20 / 20 | 0.63 | 1.00 | 1.00 | 7 | 0 | 1.52 | 85 residues built in the region |
| stretch 20 (C 586-605) | a | 8 / 20 | 0.83 | 0.75 | 1.00 | 1 | 0 | 10.55 | not closed, 12 left |
| stretch 20 (C 586-605) | b | 20 / 20 | 0.81 | 0.85 | 1.00 | 2 | 0 | 0.61 | the gap closed |
| stretch 20 (C 586-605) | b2 | 20 / 20 | 0.81 | 0.85 | 1.00 | 2 | 0 | 0.61 | structor |
| stretch 20 (C 586-605) | d | 20 / 20 | 0.81 | 0.85 | 1.00 | 2 | 0 | 0.63 | corridor |
| stretch 20 (C 586-605) | c | 20 / 20 | 0.88 | 0.75 | 1.00 | 26 | 0 | 1.75 | 64 residues built in the region |
| stretch 40 (B 162-201) | a | 16 / 40 | 0.91 | 0.81 | 1.00 | 3 | 0 | 6.73 | not closed, 24 left |
| stretch 40 (B 162-201) | b | 40 / 40 | 0.57 | 0.95 | 1.00 | 1 | 0 | 0.38 | the gap closed |
| stretch 40 (B 162-201) | b2 | 40 / 40 | 0.57 | 0.95 | 1.00 | 1 | 0 | 0.37 | structor |
| stretch 40 (B 162-201) | d | 40 / 40 | 0.56 | 0.95 | 1.00 | 1 | 0 | 0.31 | corridor |
| stretch 40 (B 162-201) | c | 40 / 40 | 0.58 | 0.97 | 0.97 | 23 | 1 | 0.89 | 106 residues built in the region |
| stretch 40 (B 506-545) | a | 23 / 40 | 0.83 | 0.74 | 1.00 | 1 | 0 | 5.97 | not closed, 17 left |
| stretch 40 (B 506-545) | b | 39 / 40 | 0.79 | 0.90 | 1.00 | 8 | 0 | 1.37 | no unbuilt fragment continues the chain from this end |
| stretch 40 (B 506-545) | b2 | 40 / 40 | 0.78 | 0.93 | 1.00 | 8 | 0 | 0.69 | structor |
| stretch 40 (B 506-545) | d | 39 / 40 | 0.78 | 0.90 | 1.00 | 8 | 0 | 0.38 | corridor (ends), not closed |
| stretch 40 (B 506-545) | c | 40 / 40 | 0.88 | 0.85 | 1.00 | 31 | 0 | 0.72 | 80 residues built in the region |
| n end 10 (A 503-512) | a | 0 / 10 | - | - | - | - | - | - | the map at the new backbone is z 1.03 < 1.19 |
| n end 10 (A 503-512) | b | 7 / 10 | 1.00 | 0.43 | 1.00 | 1 | 0 | 1.51 | a clash with A 330 (PRO) |
| n end 10 (A 503-512) | c | 9 / 10 | 0.87 | 0.67 | 0.78 | 4 | 0 | 2.76 | 33 residues built in the region |
| c end 10 (A 637-646) | a | 7 / 10 | 1.06 | 0.43 | 1.00 | 2 | 0 | 7.77 | the map at the new backbone is z 0.02 < 0.97 |
| c end 10 (A 637-646) | b | 10 / 10 | 0.69 | 1.00 | 1.00 | 2 | 0 | 1.27 |  |
| c end 10 (A 637-646) | c | 10 / 10 | 0.85 | 0.80 | 0.00 | 3 | 0 | 2.14 | 36 residues built in the region |

### case_bh25 (2.53 Å)

| stretch | method | built | Cα rmsd (Å) | within 1 Å | register | clashes | Rama outliers | s / residue | stop / how |
|---|---|---|---|---|---|---|---|---|---|
| stretch 5 (A 8-12) | a | 5 / 5 | 0.39 | 1.00 | 1.00 | 0 | 0 | 17.30 | closed |
| stretch 5 (A 8-12) | b | 5 / 5 | 1.98 | 0.20 | 0.60 | 1 | 0 | 27.98 | the gap closed |
| stretch 5 (A 8-12) | b2 | 0 / 5 | - | - | - | - | - | - | nothing, not closed |
| stretch 5 (A 8-12) | d | 0 / 5 | - | - | - | - | - | - | corridor, not closed |
| stretch 5 (A 8-12) | c | 5 / 5 | 0.55 | 1.00 | 1.00 | 1 | 0 | 4.48 | 32 residues built in the region |
| stretch 5 (B 18-22) | a | 5 / 5 | 0.13 | 1.00 | 1.00 | 1 | 0 | 7.12 | closed |
| stretch 5 (B 18-22) | b | 5 / 5 | 0.26 | 1.00 | 1.00 | 1 | 0 | 7.80 | the gap closed |
| stretch 5 (B 18-22) | b2 | 5 / 5 | 0.12 | 1.00 | 1.00 | 1 | 0 | 9.60 | fill_gap |
| stretch 5 (B 18-22) | d | 0 / 5 | - | - | - | - | - | - | corridor, not closed |
| stretch 5 (B 18-22) | c | 5 / 5 | 0.15 | 1.00 | 1.00 | 3 | 0 | 4.86 | 31 residues built in the region |
| stretch 10 (A 89-98) | a | 8 / 10 | 2.06 | 0.75 | 0.88 | 1 | 0 | 9.84 | not closed, 2 left |
| stretch 10 (A 89-98) | b | 10 / 10 | 0.67 | 0.90 | 1.00 | 3 | 0 | 2.63 | the gap closed |
| stretch 10 (A 89-98) | b2 | 10 / 10 | 0.83 | 0.80 | 1.00 | 3 | 0 | 1.10 | structor |
| stretch 10 (A 89-98) | d | 10 / 10 | 0.67 | 0.90 | 1.00 | 5 | 0 | 1.04 | corridor |
| stretch 10 (A 89-98) | c | 10 / 10 | 0.29 | 1.00 | 1.00 | 12 | 0 | 3.10 | 57 residues built in the region |
| stretch 10 (B 174-183) | a | 8 / 10 | 0.50 | 1.00 | 1.00 | 4 | 0 | 12.56 | not closed, 2 left |
| stretch 10 (B 174-183) | b | 10 / 10 | 0.29 | 1.00 | 1.00 | 1 | 0 | 2.71 | the gap closed |
| stretch 10 (B 174-183) | b2 | 10 / 10 | 0.30 | 1.00 | 1.00 | 1 | 0 | 2.52 | structor |
| stretch 10 (B 174-183) | d | 10 / 10 | 0.29 | 1.00 | 1.00 | 1 | 0 | 2.39 | corridor |
| stretch 10 (B 174-183) | c | 10 / 10 | 0.26 | 1.00 | 1.00 | 3 | 0 | 2.70 | 39 residues built in the region |
| stretch 20 (A 224-243) | a | 10 / 20 | 3.88 | 0.50 | 0.50 | 4 | 0 | 10.99 | not closed, 10 left |
| stretch 20 (A 224-243) | b | 20 / 20 | 0.23 | 1.00 | 1.00 | 3 | 0 | 1.15 | the gap closed |
| stretch 20 (A 224-243) | b2 | 20 / 20 | 0.24 | 1.00 | 1.00 | 3 | 0 | 1.04 | structor |
| stretch 20 (A 224-243) | d | 20 / 20 | 0.25 | 1.00 | 1.00 | 3 | 0 | 0.97 | corridor |
| stretch 20 (A 224-243) | c | 20 / 20 | 0.31 | 1.00 | 1.00 | 15 | 0 | 1.71 | 95 residues built in the region |
| stretch 20 (D 204-223) | a | 6 / 20 | 2.70 | 0.83 | 0.83 | 1 | 0 | 10.20 | not closed, 14 left |
| stretch 20 (D 204-223) | b | 19 / 20 | 0.52 | 0.95 | 1.00 | 13 | 1 | 5.96 | a clash with A 161 (VAL) |
| stretch 20 (D 204-223) | b2 | 19 / 20 | 0.53 | 0.95 | 1.00 | 7 | 0 | 3.34 | structor, not closed |
| stretch 20 (D 204-223) | d | 18 / 20 | 0.45 | 1.00 | 1.00 | 7 | 0 | 0.96 | corridor (ends), not closed |
| stretch 20 (D 204-223) | c | 19 / 20 | 0.47 | 0.95 | 1.00 | 10 | 0 | 1.78 | 87 residues built in the region |
| stretch 40 (A 304-343) | a | 17 / 40 | 0.59 | 0.88 | 1.00 | 4 | 1 | 7.19 | not closed, 23 left |
| stretch 40 (A 304-343) | b | 40 / 40 | 0.26 | 1.00 | 1.00 | 3 | 0 | 0.65 | the gap closed |
| stretch 40 (A 304-343) | b2 | 40 / 40 | 0.26 | 1.00 | 1.00 | 0 | 0 | 0.65 | structor |
| stretch 40 (A 304-343) | d | 40 / 40 | 0.26 | 1.00 | 1.00 | 3 | 0 | 0.67 | corridor |
| stretch 40 (A 304-343) | c | 40 / 40 | 0.38 | 0.95 | 1.00 | 8 | 0 | 0.82 | 126 residues built in the region |
| stretch 40 (B 104-143) | a | 15 / 40 | 0.62 | 0.87 | 1.00 | 2 | 1 | 9.61 | not closed, 25 left |
| stretch 40 (B 104-143) | b | 40 / 40 | 0.35 | 1.00 | 1.00 | 7 | 3 | 1.58 | the gap closed |
| stretch 40 (B 104-143) | b2 | 15 / 40 | 0.62 | 0.87 | 1.00 | 2 | 1 | 13.31 | fill_gap, not closed |
| stretch 40 (B 104-143) | d | 0 / 40 | - | - | - | - | - | - | corridor, not closed |
| stretch 40 (B 104-143) | c | 40 / 40 | 0.39 | 0.95 | 1.00 | 26 | 1 | 0.87 | 128 residues built in the region |
| n end 10 (B 1-10) | a | 3 / 10 | 1.36 | 0.67 | 0.67 | 0 | 0 | 14.93 | the map at the new backbone is z 0.56 < 1.38 |
| n end 10 (B 1-10) | b | 9 / 10 | 0.29 | 1.00 | 1.00 | 0 | 0 | 4.32 | the map at the new backbone is z 1.33 < 1.38 |
| n end 10 (B 1-10) | c | 10 / 10 | 0.35 | 1.00 | 1.00 | 2 | 0 | 2.20 | 54 residues built in the region |
| c end 10 (A 375-384) | a | 3 / 10 | 0.73 | 1.00 | 1.00 | 0 | 0 | 12.03 | the map at the new backbone is z 0.91 < 1.14 |
| c end 10 (A 375-384) | b | 5 / 10 | 0.26 | 1.00 | 1.00 | 0 | 0 | 1.80 | no unbuilt fragment continues the chain from this end |
| c end 10 (A 375-384) | c | 10 / 10 | 0.51 | 0.90 | 1.00 | 5 | 0 | 2.50 | 31 residues built in the region |
| c end 10 (B 375-384) | a | 4 / 10 | 0.54 | 0.75 | 1.00 | 0 | 0 | 8.53 | the map at the new backbone is z 0.46 < 1.16 |
| c end 10 (B 375-384) | b | 9 / 10 | 0.77 | 0.89 | 1.00 | 1 | 1 | 5.71 | nothing unbuilt here |
| c end 10 (B 375-384) | c | 10 / 10 | 0.58 | 0.80 | 1.00 | 0 | 0 | 2.66 | 42 residues built in the region |

### case_bh30 (3.0 Å)

| stretch | method | built | Cα rmsd (Å) | within 1 Å | register | clashes | Rama outliers | s / residue | stop / how |
|---|---|---|---|---|---|---|---|---|---|
| stretch 5 (A 77-81) | a | 5 / 5 | 0.20 | 1.00 | 1.00 | 0 | 0 | 14.14 | closed |
| stretch 5 (A 77-81) | b | 5 / 5 | 0.49 | 1.00 | 1.00 | 0 | 0 | 10.88 | another chain end reached |
| stretch 5 (A 77-81) | b2 | 5 / 5 | 0.49 | 1.00 | 1.00 | 0 | 0 | 2.56 | structor |
| stretch 5 (A 77-81) | d | 5 / 5 | 1.05 | 0.60 | 1.00 | 4 | 0 | 1.56 | corridor |
| stretch 5 (A 77-81) | c | 5 / 5 | 0.27 | 1.00 | 1.00 | 1 | 0 | 6.18 | 25 residues built in the region |
| stretch 5 (D 103-107) | a | 4 / 5 | 0.81 | 1.00 | 1.00 | 1 | 0 | 14.75 | not closed, 1 left |
| stretch 5 (D 103-107) | b | 5 / 5 | 0.25 | 1.00 | 1.00 | 0 | 0 | 16.14 | the gap closed |
| stretch 5 (D 103-107) | b2 | 4 / 5 | 0.81 | 1.00 | 1.00 | 1 | 0 | 17.98 | fill_gap, not closed |
| stretch 5 (D 103-107) | d | 0 / 5 | - | - | - | - | - | - | nothing: Structor built nothing in the corridor, not closed |
| stretch 5 (D 103-107) | c | 5 / 5 | 0.54 | 1.00 | 1.00 | 2 | 0 | 5.54 | 25 residues built in the region |
| stretch 10 (E 45-54) | a | 6 / 10 | 2.61 | 0.50 | 0.67 | 2 | 0 | 12.90 | not closed, 4 left |
| stretch 10 (E 45-54) | b | 10 / 10 | 0.33 | 1.00 | 1.00 | 1 | 0 | 3.08 | the gap closed |
| stretch 10 (E 45-54) | b2 | 10 / 10 | 0.39 | 1.00 | 1.00 | 2 | 0 | 0.58 | structor |
| stretch 10 (E 45-54) | d | 10 / 10 | 0.33 | 1.00 | 1.00 | 1 | 0 | 0.78 | corridor |
| stretch 10 (E 45-54) | c | 10 / 10 | 0.33 | 1.00 | 1.00 | 1 | 0 | 3.28 | 33 residues built in the region |
| stretch 10 (H 30-39) | a | 6 / 10 | 4.26 | 0.00 | 0.50 | 0 | 0 | 13.93 | not closed, 4 left |
| stretch 10 (H 30-39) | b | 10 / 10 | 0.64 | 1.00 | 1.00 | 0 | 0 | 3.50 | the gap closed |
| stretch 10 (H 30-39) | b2 | 10 / 10 | 0.64 | 1.00 | 1.00 | 0 | 0 | 1.21 | structor |
| stretch 10 (H 30-39) | d | 10 / 10 | 0.64 | 1.00 | 1.00 | 0 | 0 | 1.27 | corridor |
| stretch 10 (H 30-39) | c | 10 / 10 | 0.56 | 1.00 | 1.00 | 5 | 0 | 3.46 | 30 residues built in the region |
| stretch 20 (C 85-104) | a | 5 / 20 | 0.59 | 1.00 | 1.00 | 0 | 0 | 12.74 | not closed, 15 left |
| stretch 20 (C 85-104) | b | 20 / 20 | 0.67 | 0.95 | 1.00 | 2 | 0 | 0.66 | the gap closed |
| stretch 20 (C 85-104) | b2 | 20 / 20 | 0.68 | 0.95 | 1.00 | 4 | 0 | 0.70 | structor |
| stretch 20 (C 85-104) | d | 20 / 20 | 0.67 | 0.90 | 1.00 | 2 | 0 | 0.67 | corridor |
| stretch 20 (C 85-104) | c | 20 / 20 | 0.40 | 1.00 | 1.00 | 0 | 0 | 1.60 | 66 residues built in the region |
| stretch 20 (C 115-134) | a | 8 / 20 | 0.80 | 0.75 | 1.00 | 3 | 0 | 13.59 | not closed, 12 left |
| stretch 20 (C 115-134) | b | 20 / 20 | 0.54 | 1.00 | 1.00 | 5 | 2 | 2.83 | the gap closed |
| stretch 20 (C 115-134) | b2 | 20 / 20 | 0.43 | 1.00 | 1.00 | 3 | 1 | 1.71 | structor |
| stretch 20 (C 115-134) | d | 18 / 20 | 0.52 | 1.00 | 1.00 | 3 | 2 | 0.63 | corridor (ends), not closed |
| stretch 20 (C 115-134) | c | 20 / 20 | 0.39 | 1.00 | 1.00 | 1 | 0 | 1.62 | 77 residues built in the region |
| stretch 40 (E 165-204) | a | 14 / 40 | 4.28 | 0.07 | 0.43 | 3 | 0 | 9.56 | not closed, 26 left |
| stretch 40 (E 165-204) | b | 22 / 40 | 0.87 | 0.73 | 1.00 | 1 | 0 | 1.21 | no unbuilt fragment continues the chain from this end |
| stretch 40 (E 165-204) | b2 | 40 / 40 | 1.24 | 0.78 | 0.97 | 10 | 2 | 1.16 | structor |
| stretch 40 (E 165-204) | d | 40 / 40 | 1.17 | 0.70 | 0.95 | 14 | 1 | 1.26 | corridor (ends) |
| stretch 40 (E 165-204) | c | 40 / 40 | 0.62 | 0.90 | 1.00 | 13 | 0 | 0.96 | 101 residues built in the region |
| stretch 40 (J 45-84) | a | 7 / 40 | 3.22 | 0.14 | 0.57 | 0 | 1 | 12.70 | not closed, 33 left |
| stretch 40 (J 45-84) | b | 40 / 40 | 0.52 | 0.97 | 1.00 | 4 | 0 | 0.82 | the gap closed |
| stretch 40 (J 45-84) | b2 | 40 / 40 | 0.52 | 0.97 | 1.00 | 5 | 0 | 0.66 | structor |
| stretch 40 (J 45-84) | d | 40 / 40 | 0.53 | 0.97 | 1.00 | 7 | 0 | 0.54 | corridor |
| stretch 40 (J 45-84) | c | 40 / 40 | 0.43 | 1.00 | 1.00 | 22 | 0 | 0.78 | 88 residues built in the region |
| n end 10 (A 2-11) | a | 4 / 10 | 2.12 | 0.50 | 0.75 | 0 | 0 | 10.50 | the map at the new backbone is z 1.82 < 1.87 |
| n end 10 (A 2-11) | b | 8 / 10 | 2.88 | 0.38 | 0.50 | 0 | 0 | 2.48 | the map at the new backbone is z 1.66 < 1.87 |
| n end 10 (A 2-11) | c | 10 / 10 | 0.48 | 1.00 | 1.00 | 0 | 0 | 2.48 | 23 residues built in the region |
| c end 10 (A 209-218) | a | 9 / 10 | 1.23 | 0.78 | 0.78 | 4 | 0 | 12.38 | the map at the new backbone is z 1.45 < 1.73 |
| c end 10 (A 209-218) | b | 10 / 10 | 0.44 | 1.00 | 1.00 | 1 | 0 | 3.74 |  |
| c end 10 (A 209-218) | c | 10 / 10 | 0.57 | 1.00 | 1.00 | 2 | 0 | 2.72 | 30 residues built in the region |

### case_bh31 (3.1 Å)

| stretch | method | built | Cα rmsd (Å) | within 1 Å | register | clashes | Rama outliers | s / residue | stop / how |
|---|---|---|---|---|---|---|---|---|---|
| stretch 5 (J 250-254) | a | 5 / 5 | 0.73 | 0.80 | 1.00 | 0 | 0 | 14.96 | closed |
| stretch 5 (J 250-254) | b | 5 / 5 | 1.20 | 0.60 | 1.00 | 0 | 0 | 20.06 | the gap closed |
| stretch 5 (J 250-254) | b2 | 5 / 5 | 0.36 | 1.00 | 1.00 | 0 | 0 | 2.44 | structor |
| stretch 5 (J 250-254) | d | 5 / 5 | 0.37 | 1.00 | 1.00 | 0 | 0 | 2.54 | corridor |
| stretch 5 (J 250-254) | c | 5 / 5 | 0.64 | 1.00 | 1.00 | 3 | 0 | 5.42 | 34 residues built in the region |
| stretch 5 (L 32-36) | a | 5 / 5 | 0.68 | 1.00 | 1.00 | 1 | 0 | 13.58 | closed |
| stretch 5 (L 32-36) | b | 5 / 5 | 0.85 | 0.80 | 1.00 | 0 | 0 | 4.74 | another chain end reached |
| stretch 5 (L 32-36) | b2 | 5 / 5 | 1.17 | 0.40 | 1.00 | 2 | 0 | 2.58 | structor |
| stretch 5 (L 32-36) | d | 5 / 5 | 1.07 | 0.40 | 1.00 | 2 | 0 | 2.08 | corridor |
| stretch 5 (L 32-36) | c | 5 / 5 | 0.81 | 0.80 | 1.00 | 0 | 0 | 4.30 | 28 residues built in the region |
| stretch 10 (A 357-366) | a | 7 / 10 | 0.96 | 0.86 | 1.00 | 3 | 0 | 12.57 | not closed, 3 left |
| stretch 10 (A 357-366) | b | 10 / 10 | 1.22 | 0.50 | 1.00 | 1 | 0 | 2.06 | the gap closed |
| stretch 10 (A 357-366) | b2 | 0 / 10 | - | - | - | - | - | - | nothing, not closed |
| stretch 10 (A 357-366) | d | 10 / 10 | 1.23 | 0.50 | 0.90 | 1 | 0 | 1.97 | corridor |
| stretch 10 (A 357-366) | c | 10 / 10 | 1.22 | 0.40 | 1.00 | 6 | 1 | 3.28 | 33 residues built in the region |
| stretch 10 (I 367-376) | a | 6 / 10 | 1.27 | 0.50 | 1.00 | 2 | 0 | 10.33 | not closed, 4 left |
| stretch 10 (I 367-376) | b | 10 / 10 | 0.63 | 0.90 | 1.00 | 5 | 0 | 3.11 | the gap closed |
| stretch 10 (I 367-376) | b2 | 10 / 10 | 0.70 | 0.90 | 1.00 | 1 | 0 | 2.57 | structor |
| stretch 10 (I 367-376) | d | 10 / 10 | 0.70 | 0.90 | 1.00 | 3 | 0 | 2.76 | corridor |
| stretch 10 (I 367-376) | c | 10 / 10 | 0.61 | 1.00 | 1.00 | 5 | 0 | 3.03 | 44 residues built in the region |
| stretch 20 (H 322-341) | a | 12 / 20 | 0.98 | 0.67 | 1.00 | 5 | 0 | 11.97 | not closed, 8 left |
| stretch 20 (H 322-341) | b | 14 / 20 | 0.88 | 0.64 | 1.00 | 3 | 0 | 2.59 | no unbuilt fragment continues the chain from this end |
| stretch 20 (H 322-341) | b2 | 16 / 20 | 1.64 | 0.75 | 0.94 | 8 | 0 | 5.66 | structor, not closed |
| stretch 20 (H 322-341) | d | 13 / 20 | 1.12 | 0.85 | 1.00 | 8 | 0 | 2.19 | corridor (ends), not closed |
| stretch 20 (H 322-341) | c | 17 / 20 | 1.21 | 0.65 | 0.88 | 6 | 0 | 2.34 | 60 residues built in the region |
| stretch 20 (K 382-401) | a | 7 / 20 | 4.43 | 0.43 | 0.71 | 3 | 1 | 15.56 | not closed, 13 left |
| stretch 20 (K 382-401) | b | 0 / 20 | - | - | - | - | - | - | no unbuilt fragment continues the chain from this end |
| stretch 20 (K 382-401) | b2 | 7 / 20 | 4.39 | 0.43 | 0.71 | 2 | 1 | 18.14 | fill_gap, not closed |
| stretch 20 (K 382-401) | d | 0 / 20 | - | - | - | - | - | - | nothing: no Structor run from an anchor fits the sequence (22 residues in the c, not closed |
| stretch 20 (K 382-401) | c | 17 / 20 | 1.12 | 0.53 | 0.65 | 20 | 0 | 2.41 | 55 residues built in the region |
| stretch 40 (A 252-291) | a | 9 / 40 | 1.18 | 0.56 | 1.00 | 0 | 0 | 15.06 | not closed, 31 left |
| stretch 40 (A 252-291) | b | 4 / 40 | 3.18 | 0.50 | 0.75 | 1 | 0 | 6.60 | no unbuilt fragment continues the chain from this end |
| stretch 40 (A 252-291) | b2 | 34 / 40 | 1.64 | 0.79 | 0.94 | 5 | 2 | 2.73 | structor, not closed |
| stretch 40 (A 252-291) | d | 30 / 40 | 0.64 | 0.83 | 1.00 | 2 | 1 | 0.63 | corridor (ends), not closed |
| stretch 40 (A 252-291) | c | 39 / 40 | 0.76 | 0.82 | 1.00 | 12 | 0 | 1.27 | 102 residues built in the region |
| stretch 40 (K 232-271) | a | 10 / 40 | 2.19 | 0.30 | 0.70 | 5 | 0 | 17.61 | not closed, 30 left |
| stretch 40 (K 232-271) | b | 13 / 40 | 0.80 | 0.85 | 1.00 | 1 | 0 | 2.62 | no unbuilt fragment continues the chain from this end |
| stretch 40 (K 232-271) | b2 | 0 / 40 | - | - | - | - | - | - | nothing, not closed |
| stretch 40 (K 232-271) | d | 12 / 40 | 0.74 | 0.92 | 1.00 | 1 | 0 | 1.08 | corridor (ends), not closed |
| stretch 40 (K 232-271) | c | 33 / 40 | 1.35 | 0.55 | 0.91 | 44 | 1 | 1.50 | 103 residues built in the region |
| n end 10 (M 113-122) | a | 8 / 10 | 1.31 | 0.50 | 1.00 | 3 | 0 | 9.76 | the map at the new backbone is z 0.96 < 1.66 |
| n end 10 (M 113-122) | b | 5 / 10 | 0.68 | 0.80 | 1.00 | 2 | 0 | 2.66 | no unbuilt fragment continues the chain from this end |
| n end 10 (M 113-122) | c | 10 / 10 | 0.52 | 0.90 | 1.00 | 0 | 0 | 3.50 | 35 residues built in the region |
| c end 10 (M 571-580) | a | 5 / 10 | 2.43 | 0.60 | 0.60 | 0 | 0 | 13.90 | the map at the new backbone is z 1.57 < 1.59 |
| c end 10 (M 571-580) | b | 8 / 10 | 0.87 | 0.75 | 1.00 | 0 | 0 | 4.33 | no unbuilt fragment continues the chain from this end |
| c end 10 (M 571-580) | c | 9 / 10 | 0.69 | 0.89 | 1.00 | 1 | 0 | 3.12 | 26 residues built in the region |

## Summary over the four cases

Residue-weighted over the built residues; s / residue = summed wall time over residues built.

| method | items | residues built | Cα rmsd (Å) | within 1 Å | register | clashes | Rama outliers | s / residue |
|---|---|---|---|---|---|---|---|---|
| a: stretches, all | 32 | 281 / 600 (0.47) | 2.01 | 0.68 | 0.88 | 63 | 6 | 10.7 |
| a: stretches, 5 residues | 8 | 36 / 40 (0.90) | 0.61 | 0.94 | 1.00 | 3 | 0 | 13.6 |
| a: stretches, 10 residues | 8 | 58 / 80 (0.72) | 2.25 | 0.62 | 0.83 | 25 | 2 | 11.2 |
| a: stretches, 20 residues | 8 | 76 / 160 (0.47) | 2.30 | 0.71 | 0.87 | 17 | 1 | 10.9 |
| a: stretches, 40 residues | 8 | 111 / 320 (0.35) | 1.97 | 0.61 | 0.87 | 18 | 3 | 9.4 |
| a: ends, all | 9 | 43 / 90 (0.48) | 1.45 | 0.63 | 0.86 | 9 | 0 | 11.2 |
| b: stretches, all | 32 | 486 / 600 (0.81) | 0.71 | 0.91 | 0.99 | 67 | 6 | 2.6 |
| b: stretches, 5 residues | 8 | 35 / 40 (0.88) | 0.98 | 0.80 | 0.94 | 2 | 0 | 14.4 |
| b: stretches, 10 residues | 8 | 80 / 80 (1.00) | 0.69 | 0.89 | 1.00 | 11 | 0 | 2.9 |
| b: stretches, 20 residues | 8 | 133 / 160 (0.83) | 0.63 | 0.92 | 1.00 | 28 | 3 | 2.0 |
| b: stretches, 40 residues | 8 | 238 / 320 (0.74) | 0.71 | 0.93 | 1.00 | 26 | 3 | 1.2 |
| b: ends, all | 9 | 71 / 90 (0.79) | 1.16 | 0.82 | 0.94 | 7 | 1 | 3.2 |
| b2: stretches, all | 32 | 491 / 600 (0.82) | 1.02 | 0.90 | 0.99 | 85 | 9 | 2.4 |
| b2: stretches, 5 residues | 8 | 31 / 40 (0.78) | 0.72 | 0.87 | 1.00 | 4 | 0 | 7.2 |
| b2: stretches, 10 residues | 8 | 69 / 80 (0.86) | 1.02 | 0.90 | 0.99 | 21 | 2 | 2.3 |
| b2: stretches, 20 residues | 8 | 142 / 160 (0.89) | 1.23 | 0.91 | 0.98 | 29 | 2 | 2.7 |
| b2: stretches, 40 residues | 8 | 249 / 320 (0.78) | 0.92 | 0.90 | 0.99 | 31 | 5 | 1.7 |
| d: stretches, all | 32 | 453 / 600 (0.76) | 0.71 | 0.90 | 0.99 | 78 | 4 | 0.9 |
| d: stretches, 5 residues | 8 | 15 / 40 (0.38) | 0.89 | 0.67 | 1.00 | 6 | 0 | 2.2 |
| d: stretches, 10 residues | 8 | 70 / 80 (0.88) | 0.72 | 0.87 | 0.99 | 11 | 0 | 1.6 |
| d: stretches, 20 residues | 8 | 127 / 160 (0.79) | 0.65 | 0.95 | 1.00 | 25 | 2 | 0.9 |
| d: stretches, 40 residues | 8 | 241 / 320 (0.75) | 0.72 | 0.90 | 0.99 | 36 | 2 | 0.7 |
| c: stretches, all | 32 | 585 / 600 (0.97) | 0.70 | 0.89 | 0.98 | 325 | 4 | 1.8 |
| c: stretches, 5 residues | 8 | 40 / 40 (1.00) | 0.55 | 0.97 | 1.00 | 19 | 0 | 5.3 |
| c: stretches, 10 residues | 8 | 80 / 80 (1.00) | 0.64 | 0.90 | 1.00 | 42 | 1 | 3.2 |
| c: stretches, 20 residues | 8 | 153 / 160 (0.96) | 0.73 | 0.87 | 0.95 | 85 | 0 | 1.8 |
| c: stretches, 40 residues | 8 | 312 / 320 (0.97) | 0.72 | 0.88 | 0.99 | 179 | 3 | 1.0 |
| c: ends, all | 9 | 88 / 90 (0.98) | 0.62 | 0.89 | 0.86 | 17 | 0 | 2.7 |

## Null test

| case | points | residues added | stops |
|---|---|---|---|
| case_bh22 | 20 | 1 | nothing unbuilt here: 17; no unbuilt fragment continues the chain from this end: 2; a clash with a neighbour: 1 |
| case_bh25 | 20 | 0 | nothing unbuilt here: 17; no unbuilt fragment continues the chain from this end: 3 |
| case_bh30 | 20 | 0 | nothing unbuilt here: 15; a clash with a neighbour: 4; no unbuilt fragment of 4 or more linked residues here: 1 |
| case_bh31 | 20 | 5 | nothing unbuilt here: 8; no unbuilt fragment of 4 or more linked residues here: 6; no unbuilt fragment continues the chain from this end: 4; the map at the new backbone is z 1.39 < 1.90: 1; the map at the new backbone is z 0.98 < 1.33: 1 |

## Against the previous Build here (walk and Fill gap hand-over only)

Same stretches, ends and points; the previous rows are those of this record's first version.

| group | b before | b now | b2 before | b2 now |
|---|---|---|---|---|
| 5-residue gaps | 35 / 40, 0.89 Å | 35 / 40, 0.98 Å | 31 / 40, 0.72 Å | 31 / 40, 0.72 Å |
| 10-residue gaps | 70 / 80, 0.61 Å | 80 / 80, 0.69 Å | 69 / 80, 1.02 Å | 69 / 80, 1.02 Å |
| 20- and 40-residue gaps | 148 / 480, 1.30 Å | 371 / 480, 0.68 Å | 190 / 480, 2.04 Å | 391 / 480, 1.04 Å |
| chain ends | 71 / 90, 1.15 Å | 71 / 90, 1.16 Å | - | - |
| null test, residues added at 80 points | 6 | 6 | - | - |

Per item, b now against b before: more residues on 12 of 41 items, fewer on none. b2: more on 11 of 32, fewer on none.

## Run notes

- Corridor runs: case_bh25 and case_bh31 on one RTX PRO 6000 Blackwell, case_bh22 and
  case_bh30 on one RTX 5090; each case one process, 20 GB memory cap. Seconds are comparable within a case only.
- c's "residues built in the region" counts everything Structor built in its region, which takes in the
  neighbouring chains' density within 5 Å of the deleted atoms: its clash counts include its residues laid over
  the kept model and are not comparable with the other methods.
- c's register is its residue number against the residue's place in the chain's sequence as the harness aligns
  them; at case_bh22's C end (0.00 at 0.85 Å rmsd) the two numberings differ, not the placement.

## Reading

- Long gaps (20 and 40 residues): Build here now builds 371 of 480 deleted residues at 0.68 Å C-alpha rmsd, register
  1.00 (before: 148 at 1.30 Å); Build missing parts 391 at 1.04 Å (before 190 at 2.04 Å); the corridor alone 368 at
  0.69 Å; the Structor pipeline told the region (c) 465 at 0.72 Å. The corridor closed the gap on 9 of 16 long
  stretches for b. Where it does not, it is mostly a broken corridor: case_bh31 (3.1 Å) gives 31 of 120 for b,
  55 for d, and c 106 of 120.
- Short gaps (5 and 10 residues): 115 of 120 residues at 0.79 Å (before 105 at 0.72 Å). The 10 more residues are two
  10-residue gaps of case_bh31 that the walk left half built. On 5-residue gaps the same walk-first path gave 0.89 Å
  in the first run and 0.98 Å now (one gap of case_bh31 at 0.44 and 1.20 Å): that spread is between runs, not between
  versions. On the 13 short gaps built in full by both thresholds, corridor first and walk first read 0.75 and
  0.76 Å.
- Chain ends: unchanged (71 of 90 at 1.16 Å; Extend 43 at 1.45 Å, c 88 at 0.62 Å).
- Clashes grow with the residues built (b on stretches 31 before, 67 now over 486 residues; c 325 over 585).
- Time: Build here 2.6 s per residue on stretches (the corridor builds a long gap in one step), 3.2 s at ends; Fill
  gap / Extend 10.7 and 11.2 s.
- Null test: 6 residues at 80 points inside complete models, as before: case_bh22 1 and case_bh31 5. The first
  version's CPU replay traced them to residues added past deposited chain ends (no sequence given, so the corridor
  never runs here), not over modelled density.

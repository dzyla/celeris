# Measurements quoted in the shared guide (docs/guide-shared.md)

**Provenance.** Transcribed, not recomputed, from the commits named in each section: their messages, and
for the clashscore comparison the MEASURED block of scripts/clashscore_vs_wwpdb.py, for the disulfides the
docstring of scripts/disulfide_eval.py. Unless a section names a shipped script, its numbers are stated in a
commit message; no archived run output. Shipped scripts that reproduce a section: scripts/clashscore_vs_wwpdb.py
(clashscore), scripts/disulfide_eval.py (disulfides), scripts/problem_fix_eval.py (rebuild of displaced stretches),
scripts/modelbuild_eval.py (glycans), scripts/modelzone_eval.py (the editor's live refinement on 6CVM chain A in
EMD-7770, which commit ce043cfbd measured with its `live` and `livespeed` modes); the timing values (the editor's
re-check, problems list, live numbers, restraints and superposition times) are stated in commit messages only and
no shipped script reproduces them.

The values below were measured when each feature was added; they are copied from the commit that added the feature
and its text (the commit hash is given). No value was recomputed for this page.

## Download from EMPIAR: `best_n` ranked by the deposited star files (commit ce8b322a7, 2026-11-04)

Data: EMPIAR-10489, the entry's deposited RELION star files (particles of its two final classes; micrograph CTF
values). `best_n` 1000, `rank_by` the particle star files (particles per micrograph), ties ordered by the micrograph
CTF fit resolution.

| | value |
|---|---|
| micrographs in the entry | 4,887 |
| particles of the two final classes | 39,687 |
| particles on the best 1000 micrographs | 14,884 |
| median CTF fit resolution, best 1000 against all | 3.46 Å against 3.63 Å |

## RefineModel `disulfides` auto (commit 6bc392364, 2026-11-10; scripts/disulfide_eval.py `refine`)

Data: PDB 6KFH in EMD-9973 (3.6 Å, 16 disulfide pairs) and PDB 6VXX in EMD-21452 (2.8 Å, 36 pairs). One SG atom of
every pair turned 60 deg about its CA - CB bond (`--perturb`), then RefineModel with `disulfides` auto.

| model | pairs | bonded after refinement | SG - SG after refinement | pairs a distance rule alone (SG - SG < 3 Å) bonded |
|---|---|---|---|---|
| 6KFH / EMD-9973 | 16 | 16 | 2.04 ± 0.1 Å | 8 |
| 6VXX / EMD-21452 | 36 | 36 | 2.04 ± 0.1 Å | 15 |

The deposited models refined in the same way keep all 16 / 36 pairs (21 / 26 s on an RTX 5090).

## Export to cryoSPARC through particles_cryosparc.star (commit cee8eeb11, 2026-11-02)

Data: a beta-galactosidase particle set (6,148 particles of one D2 refinement). Exported by
ExportParticles, imported in cryoSPARC 5.0.6 with Import Particle Stack, reconstructed there at the exported poses.

| arm | resolution |
|---|---|
| Celeris map of the same particles | 2.87 Å |
| cryoSPARC reconstruction from particles_cryosparc.star | 2.87 Å |
| the same with linked stacks | 2.87 Å |
| corrected-optics set (5,143 particles), cryoSPARC / Celeris | 2.89 Å / 2.89 Å |

FSC between the cryoSPARC half map A and the Celeris half map 1: 0.999 at 3 Å. 2D poses are not carried by this import.

## Mask regions by local resolution (commit a849decf3)

CB1-G-protein complex (EMPIAR-10288, 3.51 Å, 6N4B fitted):

| mask | atoms inside | local resolution inside / outside |
|---|---|---|
| usual | 97.0 % | - |
| most solid part (50 %) | 94.8 % | 3.35 / 7.22 Å |
| variable part | 0 % (the detergent micelle) | 8.4 / 4.1 Å |
| whole | 97.0 %, +4 % volume | added density at 8.4 Å |

## Sharpening: effect of the mask choice (commit 65b94fd79)

B-factor change from the choice of mask alone: 0.3 - 2.2 Å² by data set (EMPIAR-10204, EMPIAR-10288, EMPIAR-10025).

## Model editor (6CVM chain A in EMD-7770, 1.9 Å, unless stated)

- Fix all (commit ceab89a89): 15 residues displaced, 76 listed (61 as deposited): 26 improved, 4 likely
  genuine (Q 0.76-0.77), 29 not improved, 17 fixed on the way; accepting the 26 improved items took 1.2 s; displaced
  residues fixed 13 / 15; chain problems 130 -> 52; 664 s on 4 CPU threads. Same 25 residues: GPU 27.3 s per item,
  CPU 9.95 s per item.
- First suggested fix (commit 22969d053): peptide flip before the residue, on the residues where both orders were
  tried: Ramachandran 22 / 27, CaBLAM 17 / 19; rotamer 8 / 10; twisted peptide 6 / 8; low Q 9 / 12; angle outlier
  23 / 33; Cα geometry 2 / 4; Cβ, cis peptide, missing atoms, bond outliers and clashes all.
- Rebuild of straightened stretches (commit 0d814a244), 4 / 6 / 8 residues: before 4.85 / 8.71 / 14.9 Å; refinement
  1.38 / 2.11 / 6.07 Å; rebuild 0.28 / 0.21 / 0.53 Å; best of 3 candidates 0.23 / 0.21 / 0.52 Å; candidates 0.7 / 1.6 /
  5.6 s median, with the refinement 4.6 / 8.3 / 17 s.
- Restraints rebuilt per edit: 0.2 s for 9k atoms; waters found at level 1.0 rmsd: precision 0.977, first-shell
  recall 0.573 (commit f7f21031e).
- Glycans (commit 25aeb7dcc; model maps at 3 Å of 25 deposited glycans, 108 sugars): whole trees rebuilt, 91 / 108
  within 1 Å, misses at α1-6 arms; EMD-21452 (6VXX chain A, 16 glycans out): 14 / 21 deposited sugars back within
  1 Å, 16 sugars built beyond the deposited model.
- Disulfide Form (commit 6bc392364): BPTI with Cys 14 SG turned 160° (SG-SG 3.7 Å): 2.02 Å in about 4 s on the CPU.
- Superposition (commit d46b3100d): two copies of a 45-residue fragment, comparison < 0.1 s, moved copy within 0.01 Å.
- Live numbers (commit 6539bba82; 6CVM chains A-C, 24,651 atoms, 4 CPU threads): effect 0.13-0.18 s, accept and
  re-check 0.09-0.13 s; residues measured again after an edit: 0.05 s (commit 1827c420b).
- Docking with chains absent from the map (commit 94a7b4829): error of chains A, B 1.31 / 1.17 / 1.03 Å with C, D
  and 1.15 / 0.79 / 0.75 Å without, at 2.5 / 4 / 6 Å.
- Hydrogens and clashes (commit 246db3bd4): 262 neutron structures, His state as deposited 57.9 % (Reduce 58.1 %),
  with hydrogens written 60.6 % of 687; 1,050 cryo-EM models against phenix.molprobity 2.1: clashscore difference
  +0.004 ± 0.125, within 0.5 for 99.2 %.

## Model editor: further measurements

- Re-check after an edit (commit ce043cfbd): the residues near every accepted edit, undo or redo are checked again in
  0.04-0.14 s (6CVM chain A in EMD-7770); the whole model's problems list takes 1-2 s.
- Swing (commit a0bd0ab5e): a beta-galactosidase model in a 2.62 Å map, residues 1-6 out of density; chain A segment
  Q / CC (2.5 Å mask): start 0.151 / 0.292, Rigid body zone 0.272 / 0.332, Flexible fit zone 0.104 / 0.290, Swing
  0.451 / 0.639 (139°, Cα 7.1 Å); each chain alone finds the same placement (0.2 Å Cα after NCS superposition).
- Rebuild against smooth displacement (commit 0d814a244, scripts/problem_fix_eval.py `--loops`; 6CVM chain A in
  EMD-7770, 6 sites, median Cα rmsd to the deposited model): stretches of 4 / 6 / 8 residues displaced smoothly by
  4 Å Cα rms: refinement 0.28 / 0.43 / 0.33 Å, rebuild 0.31 / 0.45 / 0.65 Å.

## Clashscore against the wwPDB validation reports (commit 57c1b8664; scripts/clashscore_vs_wwpdb.py)

26 deposited entries, 0.48 - 4.2 Å, 13 X-ray and 13 cryo-EM (1EJG 3NIR 1CRN 1UBQ 2LZM 1AKE 4HHB 1IGT 1STP 8T0B 5A1A
6CVM 6KFH 6SAE 6N4B 5U6O 3J5P 6VXX 7K00 7A4M 1TIM 3PQR 6NB6 5XNL 6Z6U 7KKL), every conformer counted. Pearson r
0.9918 (Spearman 0.997; without 4HHB r 0.9971), median difference 0.00, median |difference| 0.06, 20 of 26 within
0.5, 23 within 1.0. Outside 1.0: 4HHB 174.29 against 142.32 (CA-C bonds of 1.75 Å exceed Probe's bond limit), 3NIR
16.57 against 26.37 (two residue types at one position), 5XNL 7.45 against 9.93 (chlorophyll hydrogens: Reduce's
dictionary has none). Values as in the script's MEASURED block.

## Duplicates (commits ca5766652 and e42c08c41)

- HIV-1 capsid (EMPIAR-10164, 21,346 particles at a subtomogram refinement's fixed poses, C6, box 192 at 1.35 Å):
  514 removed at 34.5 Å (560 across half sets before). Common mask, corrected masked FSC 0.143 at 4.054 Å
  deduplicated vs 4.060 Å kept, mean 4.5-3.5 Å 0.152 vs 0.151.
- CB1 Refine3D (90,957 particles, one picker): 1 duplicate at 55 Å. CB1 blob picks (80,192) and learned-picker picks
  (167,370) joined: 78,693 of 247,560 (32 %) removed at 55 Å; without removal 156,982 particles had another picker's
  particle within 55 Å.
- EMPIAR-10164 sphere picks, 500 Å first map: 0.15 x diameter (75 Å) removed 5,704 of 7,981 particles and the bin-2
  refinement reached 8.04 Å; with 30 Å 6.40 Å. Nearest-neighbour distances 55.9 / 56.3 / 57.4 Å, so about 28 Å.

## Particle stacks: load stage (commit 792fb11b1)

CB1 (EMPIAR-10288), 90,992 particles, one RTX 5090, NVMe, 3 runs: float16 1.7-3.0 s, int8 decoded on the CPU
3.4-3.7 s, int8 on the device 1.1-1.3 s, int8 + zstd 1.8-2.0 s; sizes 10.48 / 5.24 / 4.03 GB. Other sizes, FSC
agreement and network loading: records/data/particle-format.json.

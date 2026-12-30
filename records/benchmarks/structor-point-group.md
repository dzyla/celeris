# Structor with a stated point group (M24, Table S1 row 19)

Code: 444439b8080a8b394950e607beef428a59dfcb53, frozen for 0.4.4. One NVIDIA GeForce RTX 5080 (16 GB, desktop), torch
2.11.0+cu128. Structor weights structor-w2 (SHA-256 ab9c8431...). One job at a time, run on 2026-12-24 from 00:13 to 01:05.
Data: records/data/structor-point-group.json. Scripts: symfind.py (map choice) and m24_eval.py (run / score / table)
in records/benchmarks/structor-point-group/.

## Protocol (fixed before the first Structor run)

- Maps: the 25 Structor validation maps (training/structor/manifest/split.json, `val`), downloaded from EMDB with
  their half maps; the deposited models from the PDB; the entities from the RCSB FASTA of each entry.
- Choice of maps and groups (symfind.py): the C-alphas of the deposited protein; centre = voxel n // 2 of the deposited
  map grid in the model frame; a group holds when, for every non-identity operator (RELION frames: Cn about z, the D
  2-fold about x), at least 0.9 of the C-alphas have another C-alpha within 2 A of their image. We take the largest
  group that holds, testing C2-C12, D2-D12, T, O and I.
  - 9 of the 25 maps hold a group: 6 C2-C4 maps below 3.5 A, 2 at 3.5-4 A and 1 at 4.16 A. Four of the nine state a
    point group in EMDB (three C2, one D2); no other map states a group other than C1.
  - On the D2-stated map our rule finds C2, because the deposited model holds D2 only about a centre 1.09 A from the
    box centre voxel. That map also ran with D2 as an extra arm.
- Arms, one project per map: ImportMap of the deposited map with its half maps, the stated resolution and sym C1; the
  FASTA as the sample, with copies = its chain counts. Then the Structor job at its defaults, except `symmetry`:
  - c1: symmetry C1 (copies by the junction test);
  - grp: symmetry = the chosen group (copies as operator images);
  - extra: D2 on the D2-stated map.
- Scores against the deposited model (protein residues aligned to the sample's entities):
  - right copy: deposited residues matched one-to-one within 3 A (maximum matching) by a model residue of the same
    entity and number, whose model chain is the one assigned one-to-one to that deposited chain (per entity, by the
    most matched residues) / deposited residues. (the rule of score.seq_score, ported into m24_eval.py).
  - any copy: the same without the chain condition.
  - CC_mask and Q: modelval.report on the full map.
  - Pooled over the maps of a band. Paired 95 % intervals from 2,000 bootstrap draws over maps (seed 0).
- Bands: each map's stated resolution.

## Results (8 maps below 4 A)

| Band (map resolution) | maps | right copy, C1 -> group | difference (95 % interval) | any copy, difference | CC_mask, difference (lowest) | Q, difference (lowest) |
|---|---|---|---|---|---|---|
| < 3 A | 5 | 0.846 -> 0.967 | +0.120 (+0.000 .. +0.305) | +0.002 | -0.000 (-0.002) | -0.000 (-0.003) |
| 3 - 3.5 A | 1 | 0.692 -> 0.774 | +0.082 (one map) | +0.017 | +0.010 | +0.014 |
| 3.5 - 4 A | 2 | 0.725 -> 0.796 | +0.070 (+0.021 .. +0.112) | +0.043 | +0.001 (-0.004) | -0.003 (-0.005) |

- No map is lower in right-copy or any-copy coverage with the group. The group was applied on all 8 maps: centre
  moved <= 1.1 A, mate share >= 0.99.
- The gain comes from 4 of the 8 maps (right copy +0.248, +0.428, +0.082, +0.112 on case_m24_02, 05, 06, 07). On 3
  maps the junction test already put every residue in the right copy, and the difference is 0.000. On case_m24_08 it
  is +0.021.
- D2 instead of C2 on the D2-stated map: right copy 0.998 with both (C1 also 0.998), CC_mask 0.781 / 0.781.
- The 4.16 A map (C3, 12 copies; not in the table): Structor built almost nothing in sequence, with or without the
  group (any copy 0.001 / 0.002, right copy 0.000 / 0.000).
- Structor seconds per job (RTX 5080): 91-169 s. The group did not change the time beyond +-5 %, except on case_m24_02
  (156 -> 91 s).

Per map (C1 / group):

| case | map res (A) | group | right copy | any copy | CC_mask | Q | model chains | seconds |
|---|---|---|---|---|---|---|---|---|
| case_m24_01 | 2.40 | C2 | 0.998 / 0.998 | 0.998 / 0.998 | 0.778 / 0.781 | 0.636 / 0.639 | 7 / 7 | 169 / 156 |
| case_m24_02 | 2.45 | C4 | 0.744 / 0.992 | 0.992 / 0.992 | 0.782 / 0.780 | 0.615 / 0.613 | 17 / 15 | 156 / 91 |
| case_m24_03 | 2.61 | C4 | 0.950 / 0.950 | 0.950 / 0.950 | 0.772 / 0.772 | 0.611 / 0.610 | 11 / 11 | 148 / 148 |
| case_m24_04 | 2.66 | C2 | 0.931 / 0.931 | 0.931 / 0.931 | 0.893 / 0.894 | 0.607 / 0.607 | 3 / 3 | 93 / 94 |
| case_m24_05 | 2.82 | C2 | 0.507 / 0.936 | 0.926 / 0.936 | 0.809 / 0.807 | 0.556 / 0.553 | 7 / 5 | 110 / 113 |
| case_m24_06 | 3.30 | C2 | 0.692 / 0.774 | 0.757 / 0.774 | 0.726 / 0.736 | 0.487 / 0.501 | 23 / 24 | 109 / 104 |
| case_m24_07 | 3.62 | C3 | 0.611 / 0.723 | 0.708 / 0.778 | 0.809 / 0.815 | 0.473 / 0.473 | 98 / 108 | 148 / 151 |
| case_m24_08 | 3.72 | C2 | 0.860 / 0.881 | 0.911 / 0.923 | 0.871 / 0.867 | 0.501 / 0.496 | 20 / 19 | 116 / 111 |
| case_m24_09 | 4.16 | C3 | 0.000 / 0.000 | 0.001 / 0.002 | 0.708 / 0.712 | 0.376 / 0.389 | 353 / 356 | 127 / 130 |

## Pooled result

Pooled over the 8 maps (11,644 deposited residues), right copy is 0.788 -> 0.887 and any copy 0.886 -> 0.903.

## How to run it again

```
python -I symfind.py VAL.txt DATA OUT.json CODE          # map choice (DATA/models/*.cif.gz, DATA/headers/*.xml)
M24_CODE=CODE M24_COMMIT=SHA PYTHONPATH=CODE python m24_eval.py run   --case C --map M --half1 H1 --half2 H2 --fasta F --res R --group G --work W [--extra G2]
M24_CODE=CODE M24_COMMIT=SHA PYTHONPATH=CODE python m24_eval.py score --case C --map M --truth T --fasta F --res R --group G --work W --out R.json [--extra G2]
python m24_eval.py table R1.json ... --out TABLE.json
```
The launchers used for the runs (m24_case.sh / m24_all.sh) hold machine paths and are not kept. The case IDs map to EMDB entries in a private file on the run
machine.

## Repeat at 1cfcef747 (the 0.4.4 code)

Code: 1cfcef74755ed6aa78f756fd84a2f3601617fb1f. GPU cluster, one NVIDIA RTX A5000, torch 2.12.0+cu130, LSF job 96964
(runs and scores, one job at a time), tables by LSF job 96967. Same nine cases, arms, scripts (m24_eval.py run / score /
table) and map choice as above (symfind.py not rerun). Data: records/data/structor-point-group-044.json (per case: the
score JSON of m24_eval.py; bands_8_maps / bands_9_maps_with_4_5: its table). The manuscript (Supplementary Note 5,
Symmetry) quotes these values.

| Band (map resolution) | maps | right copy, C1 -> group | difference (95 % interval) | any copy, difference | CC_mask, difference (lowest) | Q, difference (lowest) |
|---|---|---|---|---|---|---|
| < 3 A | 5 | 0.846 -> 0.967 | +0.120 (+0.000 .. +0.304) | +0.002 | +0.000 (-0.003) | +0.000 (-0.000) |
| 3 - 3.5 A | 1 | 0.704 -> 0.778 | +0.074 (one map) | +0.018 | +0.004 (+0.004) | +0.009 (+0.009) |
| 3.5 - 4 A | 2 | 0.732 -> 0.800 | +0.068 (+0.020 .. +0.109) | +0.044 | +0.001 (-0.001) | -0.001 (-0.004) |

- Pooled over the 8 maps below 4 A (11,644 deposited residues): right copy 0.791 -> 0.888, any copy 0.885 -> 0.903
  (first run 0.788 -> 0.887 and 0.886 -> 0.903).
- No map is lower in right-copy or any-copy coverage with the group. CC_mask and Q decreased by at most
  0.0031 and 0.0038 on any of the 8 maps.
- D2 instead of C2 on the D2-stated map (case_m24_01): right copy 0.998 (C2 0.998, C1 0.998),
  CC_mask 0.778 / 0.780.
- Structor seconds per job (RTX A5000): 164-263 s (first run, RTX 5080: 91-169 s).

Per map (C1 / group):

| case | map res (A) | group | right copy | any copy | CC_mask | Q | model chains | seconds |
|---|---|---|---|---|---|---|---|---|
| case_m24_01 | 2.40 | C2 | 0.998 / 0.998 | 0.998 / 0.998 | 0.778 / 0.780 | 0.637 / 0.637 | 7 / 7 | 248 / 258 |
| case_m24_02 | 2.45 | C4 | 0.744 / 0.992 | 0.992 / 0.992 | 0.781 / 0.782 | 0.614 / 0.615 | 16 / 14 | 164 / 170 |
| case_m24_03 | 2.61 | C4 | 0.952 / 0.952 | 0.952 / 0.952 | 0.772 / 0.771 | 0.610 / 0.610 | 11 / 11 | 261 / 256 |
| case_m24_04 | 2.66 | C2 | 0.929 / 0.931 | 0.929 / 0.931 | 0.889 / 0.892 | 0.602 / 0.603 | 3 / 3 | 179 / 176 |
| case_m24_05 | 2.82 | C2 | 0.507 / 0.934 | 0.927 / 0.934 | 0.806 / 0.803 | 0.556 / 0.555 | 6 / 4 | 188 / 190 |
| case_m24_06 | 3.30 | C2 | 0.704 / 0.778 | 0.759 / 0.778 | 0.732 / 0.736 | 0.492 / 0.501 | 22 / 22 | 173 / 178 |
| case_m24_07 | 3.62 | C3 | 0.604 / 0.713 | 0.703 / 0.774 | 0.812 / 0.810 | 0.474 / 0.470 | 91 / 108 | 253 / 263 |
| case_m24_08 | 3.72 | C2 | 0.882 / 0.902 | 0.913 / 0.925 | 0.867 / 0.871 | 0.496 / 0.498 | 21 / 20 | 185 / 204 |
| case_m24_09 | 4.16 | C3 | 0.000 / 0.000 | 0.001 / 0.002 | 0.707 / 0.707 | 0.381 / 0.379 | 356 / 356 | 199 / 191 |

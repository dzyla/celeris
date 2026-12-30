# untraced-044 at the release commit: the items that are not Refine3D runs

**Provenance.** Record untraced-044 (paper branch) measured thirteen formerly untraced numbers of the 0.4.4 supplement
at commit bd66951354, which is not an accepted measurement commit. Its three Refine3D items were measured again at
1cfcef747 (records/data/untraced-refine3d-044.json). This page holds the other items, measured again at the release
commit 44a067e5b (origin/main; gate56 changes only RefineModel job defaults, which none of these items runs: the SN5
harness calls `modelrefine.refine_model` directly, whose B fit has shells flat and no neighbour pull with or without
gate56). Same harnesses as the record (<development scripts>/untraced044/, unchanged), wrapped in one LSF job
(`rel_job.sh`, `rel_submit.sh`) plus the TomoExportWarp weighting arms (`tomo/attr_job.sh`) and the editor timing on
the record's CPU type (`editor_job.sh`). Data: public EMPIAR / EMDB / PDB entries only. Values per item:
records/data/untraced-rel-044.json (no paths; written by `rel_record.py`, which reads the outputs of both commits and
compares them).

Machines: cluster job 97146 on a cluster node, one NVIDIA GeForce RTX 2080 Ti (11 GB; the record used an RTX 4500 Ada),
PyTorch 2.12.0+cu130; job 97147 (TomoExportWarp weighting arms) on a cluster node; job 97216 (editor timing, CPU only) on
a cluster node, AMD EPYC 9174F, 8 threads, as the record. DownloadEMPIAR best_n ran on the cluster's login node (CPU). No time
except the editor's is quoted.

## Summary (text = the supplement as of origin/paper/fill-1227)

| Note | Item | Text | bd66951354 | 44a067e5b | |
|---|---|---|---|---|---|
| SN 11 | DownloadEMPIAR, EMPIAR-10489 best 1000 | 14,884 of 39,687 on 1000 of 4,887 | same | 14,884 of 39,687 on 1000 of 4,887; CTF median 3.46 / 3.63 Å | identical |
| SN 11 | ClassAverages, simulated, moved box centres | 0.977-0.980 | 0.980, 0.977, 0.980 | 0.980, 0.977, 0.980 | identical |
| SN 11 | SymmetryHint, 16 EMDB maps x 4 | 64 / 64, margins 0.89-1.00 | 64 / 64, 0.887-0.999 | 64 / 64, 0.887-0.999 (O 0.782-0.800; no C1 suggestion) | identical |
| SN 19 | Mask edge test, simulated halves | 1 Å/px, 3.50 Å; 0.18 at 3.5 Å; 2.71 -> 2.88 Å; 6 Å edge 0.01; 2.89 Å | 0.178; 2.71 -> 2.88; 0.009; 2.89 | 0.178 (shell 18; 0.171 interpolated); 2.71 -> 2.88 Å; 0.009; 2.89 / 2.89 Å; unmasked 3.50 Å | identical |
| SN 19 | Mask editor, seconds per change, 8 CPU threads | 0.08-0.52 s | 0.08-0.52 s (EPYC 9174F) | 0.08-0.70 s (EPYC 9174F, shared node); 0.18-1.31 s on a Xeon Silver 4114 | max differs |
| SN 5 | Nucleic: detector P recall, local res < 3 / 4-5 Å (10 maps) | 86 % / 17 % | 0.855 / 0.167 | 0.855 / 0.167 | identical |
| SN 5 | Nucleic: exact base type, built nucleotides (no sequence) | 34 % | 0.338 | 0.338 | identical |
| SN 5 | Nucleic: ribosome EMD-42495 P within 1.5 Å before -> after refinement | 0.867 -> 0.634 | 0.867 -> 0.634 | 0.867 -> 0.559 | after refinement lower |
| SN 11 | TomoHandPick, EMPIAR-10164, 10 Å click noise | 15.2 Å (p90 26), radius 0.5 % (p90 1.4 %) | 15.23 (25.97), 0.5 (1.4) | 15.23 Å (p90 25.97), 0.5 % (1.4 %), 47 / 47 | identical |
| SN 11 | TomoExportWarp TS_01 / TS_03, cc at 40 Å, default sirt_like weighting | 0.68 / 0.77 | 0.682 / 0.766 | 0.682 / 0.766 | identical |
| SN 11 | TomoExportWarp, ramp weighting | 0.81 / 0.85 | 0.814 / 0.849 (axis field) | 0.814 / 0.849 (axis field); 0.811 / 0.849 (image field) | identical |
| SN 11 | TomoExportWarp, MTools matched | 2,307 | 2,307 | create_species finished with ignore_unmatched off (every row matched) | identical |
| SN 11 | MembraneSegment TS_026 (EMPIAR-10988) | precision 0.29 at recall 0.24 | 0.291 / 0.240 | 0.291 / 0.240 (46 membranes) | identical |
| SN 11 | MembraneSegment EMPIAR-10164, 90 Å | 20 of 47 | 20 / 47 | 20 / 47 (45 Å: 0 / 47) | identical |
| SN 14 | Hand gradient, TS_01, bin 2 | +0.884 ± 0.064 | +0.884 ± 0.064 | +0.884 ± 0.064 (bin 1 +0.892 ± 0.068; 34 tilts; hand -1) | identical |

## Notes

- SN 5, ribosome after refinement: the share of the built model's phosphorus atoms within 1.5 Å of their deposited
  place after `refine_model` (60 iterations, no sequence registration on this map) is 0.559 at 44a067e5b against 0.634
  at bd66951354; before refinement it is 0.867 at both. `modelrefine.py` changed between the two commits
  (bd66951354..44a067e5b: 776 lines), and the card changed (RTX 2080 Ti against RTX 4500 Ada): the per-map rows before
  refinement differ in the third decimal on four of ten test maps (base type of EMD-66871 0.441 -> 0.412, EMD-71558
  0.619 -> 0.667), so part of any difference may be the card's arithmetic. Pooled over the nine refined test maps, P recall after
  refinement is 0.543 against 0.548 (per map -0.005 EMD-64056, -0.015 EMD-52983, +0.014 EMD-51668; the pooled
  no-sequence base type is 0.338 at both commits). The sentence of SN 5 that refinement
  moves phosphorus atoms out of their density holds, with 0.867 -> 0.559 at the release.
- SN 19 editor: the timing depends on the CPU and on the other load of a shared node. On the record's CPU type
  (EPYC 9174F, 8 threads) the changes took 0.08-0.70 s: slider changes 0.08-0.09 s, domain marks 0.20-0.49 s, the
  first preview (suggestion) 0.13-0.70 s. The record's 0.52 s maximum was a domain mark; the 0.70 s here is one
  first preview.
- Everything else is identical to the bd66951354 values at every printed digit.

## TomoExportWarp weighting arms at 44a067e5b (cluster job 97147)

Harness `tomo/attr_job.sh` (unchanged): the TomoImport -> TomoReconstruct -> TomoExportWarp chain of EMPIAR-10164
TS_01 / TS_03 with weighting and field set per arm, Warp's tomogram from each field's export (WarpTools 2.0.0dev34
ts_reconstruct --angpix 10), `tomo_external_eval.py compare` (40 Å low-pass NCC). Every value equals the bd66951354
run (cluster job 92614) at three decimals.

| Arm (weighting, field) | NCC 40 Å TS_01 / TS_03 | unfiltered NCC TS_01 / TS_03 |
|---|---|---|
| ramp, image | 0.811 / 0.849 | 0.371 / 0.798 |
| ramp, axis | 0.814 / 0.849 | 0.373 / 0.799 |
| sirt_like 30, image | 0.676 / 0.765 | 0.561 / 0.838 |
| sirt_like 30, axis (job defaults) | 0.682 / 0.766 | 0.566 / 0.839 |
| control: our ramp / image tomogram vs the 2026-11-27 record's | 1.000 / 1.000 | 1.000 / 1.000 |
| control: Warp's tomogram of the export vs the record's | 1.000 / 1.000 | 0.997 / 1.000 |

Geometry in every arm: permutation identity, z sign -1, shift 1 voxel (as at bd66951354). The text's "0.81 and 0.85
with ramp weighting" and "0.68 and 0.77 with TomoReconstruct's default SIRT-like weighting" hold at the release.

## Commands

    # AMC login node, from a checkout that holds <development scripts>/untraced044 (this branch):
    scp -r <development scripts>/untraced044/* <cluster>:<work dir>/reruns/bundles/UNTR044/h/
    bash <work dir>/reruns/bundles/UNTR044/h/rel_submit.sh 44a067e5b          # empiar_best on the login node + LSF 97146
    bsub ... -w "ended(97146)" bash .../h/tomo/attr_job.sh 44a067e5b                 # LSF 97147
    bsub -q normal -n 8 -M 32 -m "<hosts>" bash .../h/editor_job.sh 44a067e5b   # LSF 97216, CPU only
    python <development scripts>/untraced044/rel_record.py <UNTR copy> <bd66951354 copy> 44a067e5b9 records/data/untraced-rel-044.json --lsf 97146 97147 97216

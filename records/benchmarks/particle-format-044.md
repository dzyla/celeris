# particle-format at 0.4.4 (gate50, Celeris ecf3711c9)

Data files: records/data/particle-format-044.json (every value of this page, per draw), records/data/pstore-equivalence-044.json (the test of equivalence, scripts/pstore_tost.py) and records/data/pstore-tost-input-044.json (its input, the per-draw scores and resolutions). One run of the harness on one workstation GPU, 2026-12-28 04:05 to 2026-12-29 09:32 (MST). The column "record" gives the values of the earlier record (records/data/particle-format.json, Celeris 792fb11b) beside the rerun.

Compact particle stacks (int8 .npy, int8 + zstd .i8z) against float16 MRC stacks at gate50 with the record's harness (the benchmark script of the 2026-11-19 record, not part of the release): sizes, cold loads, write benches, Reconstruct at fixed poses and Refine3D; null family = float16 + float16 with Gaussian noise of the rounding's variance (jitter seeds), 8-bit family = int8 stacks (the codec's own writer) + offset-seeded replicates (bench replicate); int8-zstd draws = family 'repeat', left out of the statistics.

Times: not idle-protocol (shared machine): one workstation, one RTX PRO 4000 Blackwell (24 GB) per job, CELERIS_VRAM_GB=16, host memory cap 64 GB; the job's card checked idle before each step, a training job on another card; replicate encoding on the CPU beside the draws.

## Sizes (float16 GB, x int8, x int8-zstd)

| set | record | gate50 |
| :-- | :-- | :-- |
| hcn1 | 5.16 GB, x2.000, x2.602 | 5.16 GB, x2.000, x2.601 (int8 2579345088 B, i8z 1983132223 B) |
| bgal450 | 2.07 GB, x2.000, x2.607 | 2.07 GB, x2.000, x2.607 (int8 1033807948 B, i8z 793111135 B) |
| cb1 | 10.48 GB, x2.000, x2.603 | 10.48 GB, x2.000, x2.601 (int8 5241924352 B, i8z 4030376184 B) |
| bgal153k | 31.42 GB, x2.000, x2.586 | 31.41 GB, x2.000, x2.591 (int8 15703974984 B, i8z 12120553623 B) |
| stain | 0.88 GB, x2.000, x2.254 | 0.95 GB, x1.996, x2.254 (int8 477272400 B, i8z 422718488 B) |
| inhouse_c3 | 59.80 GB, x2.000, x2.372 | 59.80 GB, x2.000, x2.372 (int8 29897448288 B, i8z 25211551820 B) |
| inhouse_c2 | 93.68 GB, x2.000, x2.367 | 93.68 GB, x2.000, x2.367 (int8 46841507096 B, i8z 39577845096 B) |

Record tozst_public (bytes): cb1 int8 5241924352 / i8z 4027688601; hcn1 int8 2579345088 / i8z 1983132161; stain_nf155 int8 441746832 / i8z 391213115

## Widened steps and the rounding's added noise

| set | record widened / particles | gate50 widened / particles (share) | record added noise (median / p99 of weakest shell) | gate50 |
| :-- | :-- | :-- | :-- | :-- |
| hcn1 | 1957 / 39352 | 1909 / 39352 (0.04851) | 0.000326 / 0.0005 (1578 particles) | 0.000326 / 0.000501 (1578 particles) |
| bgal450 | 9 / 5105 | 9 / 5105 (0.00176) | - | 0.000326 / 0.000326 (2506 particles) |
| cb1 | 6 / 90992 | 6 / 90992 (7e-05) | - | 0.000326 / 0.000326 (3505 particles) |
| bgal153k | 717 / 153345 | 713 / 153345 (0.00465) | - | 0.000326 / 0.000326 (1627 particles) |
| stain | 106285 / 107634 | 114496 / 116290 (0.98457) | 0.000541 / 0.00131 (14614 particles) | 0.000536 / 0.001328 (15107 particles) |
| inhouse_c3 | 2306 / 4012 (0.57478) | 2307 / 4012 (0.57502) | - | 0.000326 / 0.000455 (139 particles) |
| inhouse_c2 | 16110 / 16263 (0.99059) | 16110 / 16263 (0.99059) | - | 0.000459 / 0.000762 (923 particles) |

Rules: widened = stored int8 step > (weakest codec shell's mean power)^0.5 / 16 x 1.0001

## Cold loads (seconds; not idle-protocol (shared machine))

| load | record | gate50 runs |
| :-- | :-- | :-- |
| c2_hdd_fp16 | 485.7 | 553.27, 551.01 |
| c2_hdd_i8z | 246.1 | 315.37, 317.09 |
| c2_hdd_int8 | 282.7 | 364.20, 361.23 |
| c3_hdd_fp16 | 349.3 | 350.35, 350.10 |
| c3_hdd_i8z | 192.8 | 205.30, 210.20 |
| c3_hdd_int8 | 203.7 | 232.17, 242.05 |
| c3_nvme_fp16 | 15.9 | 17.45, 14.42 |
| c3_nvme_i8z | 12.5 | 12.23, 12.15 |
| c3_nvme_int8 | 7.2 | 7.23, 6.72 |
| hcn1_hdd_fp16 | 23.1 | 25.22, 24.52 |
| hcn1_hdd_i8z | 12.3 | 15.02, 14.99 |
| hcn1_hdd_int8 | 14.9 | 17.61, 17.56 |

Record HCN1 hard disk = a hard-disk array of a second workstation; here one hard disk of the workstation. CB1 over NFS (1 GbE): not rerun (the workstation has no NFS client mount).

## Write benches (200 stacks; not idle-protocol (shared machine))

| bench | record mrcs / int8 / int8-zstd MB/s with sync | gate50 |
| :-- | :-- | :-- |
| c3_nvme | 876.4 / 280.9 / 216.9 | 1072.7 / 313.4 / 487.7 |
| c3_hdd | 139.6 / 92.4 / 95.0 | 140.5 / 109.1 / 119.5 |
| c2_nvme | 1114.4 / 292.7 / 222.8 | 945.7 / 219.8 / 392.0 |
| c2_hdd | 209.2 / 107.0 / 89.7 | 196.3 / 114.8 / 133.5 |

## Cold Reconstructs (s; not idle-protocol (shared machine))

| run | record wall / load | gate50 wall / load | resolution A |
| :-- | :-- | :-- | :-- |
| cl_c3_fp16 | 132.4 / 37.4 | 252.7 / 173.4 | 2.728 |
| cl_c3_int8 | 97.1 / 26.5 | 237.4 / 163.0 | 2.728 |
| cl_c3_i8z | 102.7 / 30.2 | 243.5 / 170.0 | 2.728 |
| cl_c2_fp16 | 2065.8 / 46.5 | 608.9 / 538.1 | 3.513 |
| cl_c2_int8 | 238.6 / 31.9 | 495.7 / 410.8 | 3.513 |
| cl_c2_i8z | 258.7 / 31.5 | 458.0 / 377.8 | 3.513 |

## Families (score = map-model band mean where the set has a model, else half-map band mean)

| set | job | family | record score | gate50 score | record FSC 0.143 A | gate50 FSC 0.143 A | gate50 s (mean) |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| hcn1 | reconstruct | null | 0.6455 ± 0.0000 (n 3) | 0.6779 ± 0.0001 (n 3) | 3.777 ± 0.001 (n 3) | 3.768 ± 0.002 (n 3) | 20.0 |
| hcn1 | reconstruct | int8 | 0.6456 ± 0.0001 (n 4) | 0.6780 ± 0.0001 (n 4) | 3.777 ± 0.001 (n 4) | 3.769 ± 0.001 (n 4) | 13.0 |
| hcn1 | reconstruct | int8 - null | 0.00008 | 0.00002 | -0.0006 | 0.0004 | |
| hcn1 | refine3d | null | 0.6242 ± 0.0009 (n 6) | 0.6911 ± 0.0020 (n 6) | 3.809 ± 0.008 (n 6) | 3.725 ± 0.008 (n 6) | 122.7 |
| hcn1 | refine3d | int8 | 0.6249 ± 0.0008 (n 4) | 0.6882 ± 0.0038 (n 4) | 3.805 ± 0.007 (n 4) | 3.727 ± 0.003 (n 4) | 112.3 |
| hcn1 | refine3d | int8 - null | 0.00063 | -0.00297 | -0.0048 | 0.0017 | |
| bgal450 | reconstruct | null | 0.5584 ± 0.0001 (n 3) | 0.5584 ± 0.0000 (n 3) | 2.990 ± 0.000 (n 3) | 2.981 ± 0.001 (n 3) | 30.8 |
| bgal450 | reconstruct | int8 | 0.5584 ± 0.0001 (n 10) | 0.5583 ± 0.0001 (n 10) | 2.991 ± 0.000 (n 10) | 2.981 ± 0.001 (n 10) | 27.5 |
| bgal450 | reconstruct | int8 - null | 0.00002 | -0.00007 | 0.0008 | 0.0002 | |
| bgal450 | refine3d | null | 0.5584 ± 0.0005 (n 11) | 0.5708 ± 0.0002 (n 11) | 2.986 ± 0.003 (n 11) | 2.917 ± 0.001 (n 11) | 100.0 |
| bgal450 | refine3d | int8 | 0.5581 ± 0.0008 (n 10) | 0.5708 ± 0.0002 (n 10) | 2.987 ± 0.004 (n 10) | 2.917 ± 0.002 (n 10) | 95.7 |
| bgal450 | refine3d | int8 - null | -0.00035 | 0.00002 | 0.0012 | -0.0007 | |
| cb1 | reconstruct | null | 0.5632 ± 0.0001 (n 3) | 0.6013 ± 0.0000 (n 3) | 3.857 ± 0.001 (n 3) | 3.678 ± 0.003 (n 3) | 31.8 |
| cb1 | reconstruct | int8 | 0.5633 ± 0.0001 (n 4) | 0.6013 ± 0.0001 (n 4) | 3.858 ± 0.001 (n 4) | 3.679 ± 0.001 (n 4) | 16.9 |
| cb1 | reconstruct | repeat | 0.5632 ± 0.0001 (n 4) | 0.6012 (n 1) | 3.858 ± 0.000 (n 4) | 3.677 (n 1) | 16.7 |
| cb1 | reconstruct | int8 - null | 0.00002 | -0.00002 | 0.0009 | 0.0011 | |
| cb1 | refine3d | null | 0.5867 ± 0.0012 (n 17) | 0.6027 ± 0.0025 (n 17) | 3.816 ± 0.006 (n 17) | 3.684 ± 0.031 (n 17) | 254.2 |
| cb1 | refine3d | int8 | 0.5861 ± 0.0014 (n 16) | 0.6014 ± 0.0025 (n 16) | 3.821 ± 0.008 (n 16) | 3.696 ± 0.027 (n 16) | 225.3 |
| cb1 | refine3d | repeat | 0.5848 ± 0.0001 (n 2) | 0.5998 (n 1) | 3.829 ± 0.003 (n 2) | 3.676 (n 1) | 234.8 |
| cb1 | refine3d | int8 - null | -0.00054 | -0.00139 | 0.0044 | 0.0122 | |
| bgal153k | reconstruct | null | 0.8266 ± 0.0000 (n 3) | 0.8266 ± 0.0001 (n 3) | 2.664 ± 0.000 (n 3) | 2.663 ± 0.000 (n 3) | 97.4 |
| bgal153k | reconstruct | int8 | 0.8266 ± 0.0000 (n 3) | 0.8266 ± 0.0000 (n 3) | 2.664 ± 0.000 (n 3) | 2.663 ± 0.000 (n 3) | 44.5 |
| bgal153k | reconstruct | int8 - null | 0.00000 | -0.00003 | 0.0000 | 0.0000 | |
| bgal153k | refine3d | null | 0.8267 ± 0.0001 (n 5) | 0.8350 ± 0.0001 (n 5) | 2.662 ± 0.001 (n 5) | 2.650 ± 0.002 (n 5) | 575.6 |
| bgal153k | refine3d | int8 | 0.8266 ± 0.0001 (n 3) | 0.8350 ± 0.0001 (n 3) | 2.664 ± 0.002 (n 3) | 2.650 ± 0.002 (n 3) | 501.4 |
| bgal153k | refine3d | int8 - null | -0.00011 | 0.00001 | 0.0016 | 0.0005 | |
| stain | reconstruct | null | 0.7376 ± 0.0000 (n 3) | 0.7333 ± 0.0001 (n 3) | 21.317 ± 0.001 (n 3) | 21.206 ± 0.001 (n 3) | 10.2 |
| stain | reconstruct | int8 | 0.7376 ± 0.0000 (n 4) | 0.7333 ± 0.0001 (n 4) | 21.316 ± 0.001 (n 4) | 21.206 ± 0.001 (n 4) | 11.2 |
| stain | reconstruct | repeat | 0.7376 (n 1) | 0.7333 (n 1) | 21.316 (n 1) | 21.207 (n 1) | 8.1 |
| stain | reconstruct | int8 - null | 0.00000 | 0.00000 | -0.0010 | 0.0003 | |
| stain | refine3d | null | 0.7425 ± 0.0022 (n 4) | 0.7449 ± 0.0009 (n 4) | 21.318 ± 0.016 (n 4) | 20.957 ± 0.075 (n 4) | 229.0 |
| stain | refine3d | int8 | 0.7419 ± 0.0020 (n 4) | 0.7450 ± 0.0019 (n 4) | 21.331 ± 0.007 (n 4) | 20.991 ± 0.123 (n 4) | 225.5 |
| stain | refine3d | repeat | 0.7400 (n 1) | 0.7436 (n 1) | 21.333 (n 1) | 20.845 (n 1) | 222.4 |
| stain | refine3d | int8 - null | -0.00050 | 0.00010 | 0.0125 | 0.0338 | |
| inhouse_c3 | reconstruct | null | 0.5319 ± 0.0001 (n 5) | 0.8590 ± 0.0000 (n 5) | 3.034 ± 0.001 (n 5) | 2.728 ± 0.000 (n 5) | 399.4 |
| inhouse_c3 | reconstruct | int8 | 0.5318 ± 0.0001 (n 5) | 0.8590 ± 0.0000 (n 5) | 3.034 ± 0.001 (n 5) | 2.728 ± 0.000 (n 5) | 256.5 |
| inhouse_c3 | reconstruct | repeat | 0.5318 (n 1) | 0.8590 (n 1) | 3.035 (n 1) | 2.728 (n 1) | 249.5 |
| inhouse_c3 | reconstruct | int8 - null | -0.00012 | 0.00000 | 0.0000 | 0.0000 | |
| inhouse_c3 | refine3d | null | 0.5402 ± 0.0025 (n 3) | 0.8927 ± 0.0002 (n 3) | 2.996 ± 0.004 (n 3) | 2.668 ± 0.008 (n 3) | 4515.6 |
| inhouse_c3 | refine3d | int8 | 0.5398 ± 0.0019 (n 3) | 0.8929 ± 0.0004 (n 3) | 2.994 ± 0.009 (n 3) | 2.662 ± 0.009 (n 3) | 4586.4 |
| inhouse_c3 | refine3d | repeat | 0.5410 (n 1) | 0.8934 (n 1) | 2.999 (n 1) | 2.653 (n 1) | 5722.1 |
| inhouse_c3 | refine3d | int8 - null | -0.00034 | 0.00023 | -0.0020 | -0.0063 | |
| inhouse_c2 | reconstruct | null | 0.4885 ± 0.0000 (n 4) | 0.4865 ± 0.0001 (n 4) | 3.512 ± 0.001 (n 4) | 3.513 ± 0.000 (n 4) | 674.4 |
| inhouse_c2 | reconstruct | int8 | 0.4885 ± 0.0001 (n 4) | 0.4864 ± 0.0001 (n 4) | 3.512 ± 0.000 (n 4) | 3.513 ± 0.000 (n 4) | 509.4 |
| inhouse_c2 | reconstruct | repeat | 0.4885 (n 1) | 0.4864 (n 1) | 3.512 (n 1) | 3.513 (n 1) | 466.1 |
| inhouse_c2 | reconstruct | int8 - null | 0.00000 | -0.00002 | -0.0002 | 0.0000 | |
| inhouse_c2 | refine3d | null | 0.5440 ± 0.0035 (n 6) | 0.5772 ± 0.0019 (n 6) | 3.284 ± 0.008 (n 6) | 3.216 ± 0.007 (n 6) | 965.3 |
| inhouse_c2 | refine3d | int8 | 0.5443 ± 0.0040 (n 6) | 0.5762 ± 0.0024 (n 6) | 3.291 ± 0.008 (n 6) | 3.231 ± 0.009 (n 6) | 706.2 |
| inhouse_c2 | refine3d | repeat | 0.5456 (n 1) | 0.5765 (n 1) | 3.284 (n 1) | 3.226 (n 1) | 1086.5 |
| inhouse_c2 | refine3d | int8 - null | 0.00033 | -0.00095 | 0.0070 | 0.0142 | |

## Test of equivalence (scripts/pstore_tost.py on the gate50 draws, margins +-0.005 / +-0.05 A)

| set | job | endpoint | record diff (90 % CI) verdict | gate50 n 8-bit / null | gate50 diff (90 % CI) | p | verdict |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| hcn1 | reconstruct | score | +0.00008 (-0.00004, +0.00019) equivalent | 4 / 3 | +0.00002 (-0.00007, +0.00011) | 3.6e-09 | equivalent |
| hcn1 | reconstruct | fsc143_a | -0.00058 (-0.00176, +0.00060) equivalent | 4 / 3 | +0.00042 (-0.00202, +0.00286) | 5.9e-05 | equivalent |
| hcn1 | refine3d | score | +0.00063 (-0.00037, +0.00164) equivalent | 4 / 6 | -0.00297 (-0.00734, +0.00141) | 0.19 | inconclusive |
| hcn1 | refine3d | fsc143_a | -0.00475 (-0.01386, +0.00436) equivalent | 4 / 6 | +0.00167 (-0.00559, +0.00892) | 2.2e-06 | equivalent |
| bgal450 | reconstruct | score | +0.00002 (-0.00013, +0.00017) equivalent | 10 / 3 | -0.00007 (-0.00012, -0.00002) | 2.5e-17 | equivalent |
| bgal450 | reconstruct | fsc143_a | +0.00080 (+0.00037, +0.00123) equivalent | 10 / 3 | +0.00023 (-0.00063, +0.00110) | 1.7e-07 | equivalent |
| bgal450 | refine3d | score | -0.00035 (-0.00084, +0.00014) equivalent | 10 / 11 | +0.00002 (-0.00012, +0.00015) | 6.5e-24 | equivalent |
| bgal450 | refine3d | fsc143_a | +0.00117 (-0.00152, +0.00386) equivalent | 10 / 11 | -0.00066 (-0.00192, +0.00059) | 9.3e-23 | equivalent |
| cb1 | reconstruct | score | +0.00002 (-0.00016, +0.00019) equivalent | 4 / 3 | -0.00002 (-0.00009, +0.00004) | 1.5e-10 | equivalent |
| cb1 | reconstruct | fsc143_a | +0.00092 (+0.00003, +0.00180) equivalent | 4 / 3 | +0.00108 (-0.00369, +0.00586) | 0.0002 | equivalent |
| cb1 | refine3d | score | -0.00054 (-0.00130, +0.00022) equivalent | 16 / 17 | -0.00139 (-0.00285, +0.00007) | 0.00011 | equivalent |
| cb1 | refine3d | fsc143_a | +0.00439 (+0.00031, +0.00846) equivalent | 16 / 17 | +0.01225 (-0.00490, +0.02939) | 0.00038 | equivalent |
| bgal153k | reconstruct | score | +0.00000 (-0.00005, +0.00005) equivalent | 3 / 3 | -0.00003 (-0.00012, +0.00006) | 5.9e-07 | equivalent |
| bgal153k | reconstruct | fsc143_a | +0.00000 (-0.00050, +0.00050) equivalent | 3 / 3 | +0.00000 (-0.00050, +0.00050) | 1.5e-09 | equivalent |
| bgal153k | refine3d | score | -0.00011 (-0.00023, +0.00001) equivalent | 3 / 5 | +0.00001 (-0.00008, +0.00009) | 8.4e-09 | equivalent |
| bgal153k | refine3d | fsc143_a | +0.00160 (-0.00120, +0.00440) equivalent | 3 / 5 | +0.00053 (-0.00192, +0.00299) | 5e-08 | equivalent |
| stain | reconstruct | score | +0.00000 (-0.00005, +0.00005) equivalent | 4 / 3 | -0.00001 (-0.00010, +0.00008) | 1.3e-08 | equivalent |
| stain | reconstruct | fsc143_a | -0.00100 (-0.00252, +0.00052) equivalent | 4 / 3 | +0.00025 (-0.00129, +0.00179) | 5.2e-06 | equivalent |
| stain | refine3d | score | -0.00050 (-0.00340, +0.00240) equivalent | 4 / 4 | +0.00010 (-0.00207, +0.00227) | 0.0037 | equivalent |
| stain | refine3d | fsc143_a | +0.01250 (-0.00651, +0.03151) equivalent | 4 / 4 | +0.03375 (-0.11142, +0.17892) | 0.42 | inconclusive |
| inhouse_c3 | reconstruct | score | -0.00012 (-0.00027, +0.00003) equivalent | 5 / 5 | +0.00000 (-0.00005, +0.00005) | 5.9e-16 | equivalent |
| inhouse_c3 | reconstruct | fsc143_a | +0.00000 (-0.00064, +0.00064) equivalent | 5 / 5 | +0.00000 (-0.00034, +0.00034) | 1.8e-17 | equivalent |
| inhouse_c3 | refine3d | score | -0.00033 (-0.00424, +0.00357) equivalent | 3 / 3 | +0.00023 (-0.00039, +0.00085) | 0.00021 | equivalent |
| inhouse_c3 | refine3d | fsc143_a | -0.00200 (-0.01631, +0.01231) equivalent | 3 / 3 | -0.00633 (-0.02142, +0.00876) | 0.0018 | equivalent |
| inhouse_c2 | reconstruct | score | +0.00000 (-0.00016, +0.00016) equivalent | 4 / 4 | -0.00002 (-0.00017, +0.00012) | 1.6e-07 | equivalent |
| inhouse_c2 | reconstruct | fsc143_a | -0.00025 (-0.00084, +0.00034) equivalent | 4 / 4 | +0.00000 (-0.00040, +0.00040) | 1.6e-13 | equivalent |
| inhouse_c2 | refine3d | score | +0.00033 (-0.00364, +0.00430) equivalent | 6 / 6 | -0.00095 (-0.00321, +0.00131) | 0.0045 | equivalent |
| inhouse_c2 | refine3d | fsc143_a | +0.00700 (-0.00155, +0.01555) equivalent | 6 / 6 | +0.01417 (+0.00576, +0.02258) | 1.1e-05 | equivalent |

Pooled:

| job | endpoint | group | record | gate50 diff (90 % CI) | Q p | verdict |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| reconstruct | score | public (5) | +0.00001 (-0.00002, +0.00003) equivalent | -0.00003 (-0.00006, -0.00001) | 0.469 | equivalent |
| reconstruct | score | all (7) | +0.00000 (-0.00002, +0.00003) equivalent | -0.00003 (-0.00005, -0.00000) | 0.591 | equivalent |
| reconstruct | fsc143_a | public (5) | +0.00038 (+0.00015, +0.00061) equivalent | +0.00011 (-0.00020, +0.00041) | 0.944 | equivalent |
| reconstruct | fsc143_a | all (7) | +0.00023 (+0.00003, +0.00042) equivalent | +0.00004 (-0.00014, +0.00022) | 0.987 | equivalent |
| refine3d | score | public (5) | -0.00012 (-0.00021, -0.00002) equivalent | +0.00001 (-0.00005, +0.00007) | 0.318 | equivalent |
| refine3d | score | all (7) | -0.00012 (-0.00021, -0.00002) equivalent | +0.00001 (-0.00005, +0.00007) | 0.416 | equivalent |
| refine3d | fsc143_a | public (5) | +0.00171 (+0.00040, +0.00301) equivalent | -0.00026 (-0.00127, +0.00075) | 0.603 | equivalent |
| refine3d | fsc143_a | all (7) | +0.00179 (+0.00051, +0.00306) equivalent | -0.00005 (-0.00105, +0.00094) | 0.040 | equivalent |

Overall (gate50): not shown: hcn1 refine3d score inconclusive, stain refine3d fsc143_a inconclusive. Sets tested: hcn1, bgal450, cb1, bgal153k, stain, inhouse_c3, inhouse_c2; not tested (fewer than 2 draws per family in a job): none. Record overall: equivalent.

## Not rerun


- CB1 cold loads over NFS (1 GbE): no NFS client on the workstation.
- The design study's prototype arms (q6 / q5 / micrograph cuts, T20S; the 2026-11-19 design study, not part of the release) and its block-zstd encode speeds (-19b): prototype code not on main.



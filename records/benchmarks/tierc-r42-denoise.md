# Micrograph denoising, eight-entry comparison (five held-out entries), at the release commit

What: the denoising comparison of Supplementary Note 16 (row 42: the fine-tuned general network, the default trained
from scratch, Gaussian / Wiener filters, Neighbor2Neighbor, Topaz-Denoise; particle visibility and picking on denoised
micrographs) measured again with the release code, under the protocol written before the first runs
(`<development docs>/benchmarks/denoise-better-2026-11.md`). The earlier numbers came partly from development runs without
a rerunnable record.

Code: 44a067e5b (release). Scripts: `<paper campaign>/tierc/r42.sh` (driver),
`<development scripts>/denoise_better.py` (prep / bench / ref / pick / visibility), `training/denoise/denoise_bench.py`
(filters). Topaz-Denoise: topaz-em 0.2.5, pretrained `unet`, its own normalisation, applied at 3 Å. One RTX A5000 per
job (a cluster node). Data file: `records/data/tierc-r42-denoise.json`.

Conditions: per entry 18 training micrographs (48 for the from-scratch default) and 16 test micrographs no network saw,
two seeds (0, 1) per trained variant, 3 Å per pixel; held-out gain in dB (SN16 definition). Visibility and picking on
52 micrographs per entry with deposited particles (none used in training); average precision (AP) against the
deposited particles at a match radius of half the particle diameter (also 0.25 in the data file); DeepPick = the
release's general network.

## Held-out gain, dB (mean of two seeds; Topaz one run)

| Entry | general fine-tuned 60 s | default (48 from scratch) | Neighbor2Neighbor | Topaz-Denoise unet | best Gaussian low-pass | own Wiener | Wiener oracle |
|---|---|---|---|---|---|---|---|
| EMPIAR-10028 | 8.42 (8.40, 8.44) | 8.52 | 2.04 | 7.15 | 7.56 | 4.20 | 8.35 |
| EMPIAR-10216 | 10.55 (10.55, 10.54) | 10.63 | 9.39 | 8.98 | 9.57 | 9.84 | 10.21 |
| EMPIAR-10345 | 13.81 (13.81, 13.81) | 13.83 | 13.18 | 13.00 | 13.10 | 12.77 | 13.55 |
| EMPIAR-10444 | 8.64 (8.64, 8.64) | 8.66 | 8.04 | 7.37 | 7.93 | 8.32 | 8.45 |
| EMPIAR-10671 | 9.82 (9.82, 9.82) | 9.90 | 9.13 | 8.64 | 9.25 | 9.38 | 9.76 |

- Neighbor2Neighbor lost 0.6-6.4 dB against the fine-tuned general network (0.61 on 10444, 6.38 on 10028), Topaz-Denoise
  0.8-1.6 dB (0.81 on 10345, 1.57 on 10216), the best Gaussian low-pass 0.57-0.98 dB. The Wiener oracle (shell weights
  from the test pair itself; a bound, not a method) is 0.06-0.34 dB below the fine-tuned network.
- The default trained from scratch was 0.02-0.10 dB above the fine-tuned network (10345 +0.015, 10444 +0.02, 10671
  +0.08, 10216 +0.085, 10028 +0.10); its two seeds agree within 0.01 dB.
- Training time on the RTX A5000 (not the paper's GPU): fine-tuning 15-25 s of training; the default used its 300 s
  budget (250-296 s, 12,820-16,137 steps); Neighbor2Neighbor 69-77 s.

## Particle visibility at the deposited particles (seed 0, seed 1)

| Entry | raw | general fine-tuned | default (48 from scratch) | default vs fine-tuned |
|---|---|---|---|---|
| EMPIAR-10028 | 0.126 | 0.558, 0.557 | 0.564, 0.577 | higher, beyond the seeds' spread |
| EMPIAR-10216 | 0.056 | 0.788, 0.799 | 0.943, 0.940 | higher, beyond |
| EMPIAR-10345 | 0.050 | 0.316, 0.307 | 0.338, 0.335 | higher, beyond |
| EMPIAR-10444 | 0.065 | 0.560, 0.564 | 0.564, 0.584 | higher in the mean (0.574 vs 0.562), within the spread |
| EMPIAR-10671 | 0.019 | 0.196, 0.240 | 0.330, 0.346 | higher, beyond |

## Picking on denoised micrographs (AP, match radius 0.5 diameter; trained variants: mean of two seeds)

| Entry | blob raw | blob fine-tuned | blob default | DeepPick raw | DeepPick fine-tuned | DeepPick default |
|---|---|---|---|---|---|---|
| EMPIAR-10028 | 0.883 | 0.823 | 0.837 | 0.913 | 0.821 | 0.811 |
| EMPIAR-10216 | 0.930 | 0.933 | 0.954 | 0.903 | 0.891 | 0.931 |
| EMPIAR-10345 | 0.668 | 0.466 | 0.506 | 0.660 | 0.111 | 0.076 |
| EMPIAR-10444 | 0.284 | 0.282 | 0.293 | 0.312 | 0.241 | 0.241 |
| EMPIAR-10671 | 0.152 | 0.134 | 0.183 | 0.172 | 0.144 | 0.139 |

- On micrographs denoised by the fine-tuned general network the blob picker's AP changed by -0.20 to +0.00
  (EMPIAR-10345: 0.67 raw, 0.47 denoised); DeepPick's fell on all five (EMPIAR-10216 0.903 -> 0.891; EMPIAR-10345 0.66
  -> 0.11).
- Default against fine-tuned: blob AP higher on all five (+0.011 to +0.049).

## The protocol's criterion at the release commit

Against the fine-tuned general network the default improved visibility beyond the seed spread on four of the five
entries (10028, 10216, 10345, 10671), was higher in the mean but within the spread on EMPIAR-10444 and worse on none;
its blob AP fell on none (it rose on all five) and its held-out gain fell on none. The default therefore meets the
criterion in this run. In the development runs it did not (lower visibility on EMPIAR-10444, 0.563 against 0.571, and
blob AP 0.682 against 0.695 on EMPIAR-10345); neither difference is reproduced here.

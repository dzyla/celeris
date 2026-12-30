# TemplateMatch: the template's B-factor from each micrograph's power spectrum

Question: the size study (records/benchmarks/tm2d-size-limit.md) found the planted particles' signal falling off
faster than the template made from the model (thin-ice apoferritin images: a Gaussian envelope of B 102 relative to
the model map at B 0; lamellae: B 61), and the cascade and the exhaustive search both found more with a blurred
template. Can a B-factor be taken from each micrograph's own data, with no user number, picks or scores, and is the
search with it no worse on every held-out set - recall, precision, false picks on phase-randomised copies, time?

Code: `tm2d_search.envelope_bfactor` / `template_power`, `Search.template_b`, `TemplateMatchSettings.bfactor` -1 (the
default, with the near-miss step bounded: see Decision and "Bounded near-miss step"). Data: the held-out sets of records/benchmarks/tm2d-heldout-comparison.md (S: 16 thin-ice
apoferritin images, O, a model-map template; L: 8 lamella windows, the deposited, already blurred 60S template; C: 8
cell windows, a model-map 50S template; each with phase-randomised copies), the size ladder of tm2d-size-limit.md
(models planted at the calibrated envelope in S00-S07 / L00-L07 null images), and the EMPIAR panel (3 micrographs per
entry, own templates, as in the TemplateMatch presets measurement). GPU: RTX 4500 Ada unless stated; one search per
micrograph after a warm-up, the job's own s / micrograph median.

## The estimator

E|F(k)|^2 = N(|k|) + A T(|k|) exp(-B |k|^2 / 2) CTF_t^2(k) on the search's working grid, 10 A to max(4.2 A, res_a);
N: hat functions in |k|^2 two CTF periods apart; T: the template's radial power on its own grid; A >= 0; likelihood
of the power (exponential), binned by (|k|^2, CTF^2) (128 x 16), reweighted least squares. A defocus offset of
-600 .. 600 A (100 A steps) at t 0, then B (-100 .. 400 A^2, 20 A^2 steps, parabola) x thickness t (0 .. 3000 A,
CTF^2 averaged over the slab, McMullan et al. 2015). b = clamp(B, 0, 400) when the rings gain >= 12 log-likelihood
units over a smooth spectrum, else 0. 0.2 - 0.4 s per micrograph on 8 CPU cores, less on a GPU.

What was tried before it (CPU, held-out real images, the deposited or model template):

| model | S (16 images) | L (8) | C (8) |
|---|---|---|---|
| thin specimen, at the CTF fit | B 57 - 300; S03 / S09 / S11 preferred t ~ 1250 A | - | B 110 - 380 |
| + defocus offset scan | median 76 (S11 3; the others 53 - 157); t 0 on 15 of 16 | | |
| + thickness | the same | B -53 .. -12 at t 750 - 2250 A -> 0 | B at the grid's -100 edge, thickness preferred by 63 - 331 ll -> 0 |
| per-plane depth mixture (free weights) | overfit: B negative | | |

S per image (the adopted model): 60, 61, 75, 83, 116, 58, 78, 63, 109, 53, 77, 4, 121, 85, 157, 63 (median 76; the
particle calibration said 102). With the 3 A model maps of the size ladder as templates (B relative to an unblurred
map): S 1igt median 128, 6be1 146; L 6swa 130 (t 0 - 2250 A).

Synthetic spectra (tests/test_tm2d_envelope.py; T of a test map, 1600^2 px, rings at 0.6 / 2 / 6 x the background):
B 0 / 80 / 160 / 240 read 0.5 / 92 / 229 / 400 at 0.6 (ring evidence 656 / 154 / 51 / 22: faint rings read high),
0.4 / 84 / 179 / 292 at 2, 0.3 / 81 / 163 / 259 at 6; a flat background the same. A 300 A defocus error is found; a
template blurred by 60 reads 60 less; a 150 nm slab is read as thickness, not as B.

## Held-out sets

The stage-cut rule (cascade): with a blurred template the band shares read higher, apoferritin's micrographs got the
fixed gates and lost recall (B 100 fixed: deposited recall 0.406 -> 0.324, exhaustive recall 0.80 -> 0.50). The rule
now reads the template as the map is (B 0) whatever B the search uses; with it B 100 gives 0.526.

Held-out sets, the template at B 0 (as before) against the automatic B (-1); B 100 / 80 fixed for comparison (the
size study's calibration). Recall / precision against the deposited picks (20 A, one to one); exh = recall of the
exhaustive search's detections (B 0, 4 S images / 1 L / 1 C); null = picks on the phase-randomised copies (16 / 8 / 8
images); s = median per micrograph (warm, Ada; the fixed-B arms ran on a host that suspended jobs, their times are
not compared). Code: fcfae8103 (B 0 old), this branch (rest).

| set | arm | picks | recall | precision | exh | null | s |
|---|---|---|---|---|---|---|---|
| S | cascade, B 0 (base code) | 3,311 | 0.406 | 0.855 | 0.801 | 1 | 12.3 |
| S | cascade, B 0 | 3,308 | 0.405 | 0.854 | 0.800 | - | 10.4 |
| S | cascade, B 100 (old stage rule) | 2,605 | 0.324 | 0.866 | 0.496 | 1 | - |
| S | cascade, B 100 | 4,340 | 0.526 | 0.844 | 0.785 | 4 | 16.6 |
| S | cascade, automatic | 4,281 | 0.519 | 0.845 | 0.787 | 3 | 15.9 |
| S | Fast, B 0 | 1,527 | 0.192 | 0.876 | 0.378 | 0 | 0.65 |
| S | Fast, B 100 (old stage rule) | 2,075 | 0.260 | 0.872 | 0.402 | 1 | - |
| S | Fast, automatic | 2,025 | 0.255 | 0.878 | 0.415 | 1 | 0.70 |
| S | exhaustive, B 0 (4 images) | 738 | 0.410 | 0.920 | 1.0 | 4 on 4 | 262 (A5000) |
| S | exhaustive, B 100 (4 images) | 1,051 | 0.575 | 0.906 | 0.966 | 1 on 4 | 262 (A5000) |
| L | cascade, B 0 | 186 | 0.949 | 0.909 | 0.929 | 1 | 21.2 |
| L | cascade, B 80 | 173 | 0.893 | 0.919 | 0.786 | 0 | - |
| L | cascade / Fast, automatic (B 0 on all 8) | 186 | 0.949 | 0.909 | 0.929 | 1 / 1 | 21.4 / 21.8 |
| C | cascade, B 0 | 299 | 0.039 | 0.033 | 0.963 | 0 | 11.4 |
| C | cascade, B 80 | 306 | 0.039 | 0.033 | 0.926 | 0 | - |
| C | cascade / Fast, automatic (B 0 on all 8) | 299 | 0.039 | 0.033 | 0.963 | 0 / 0 | 11.2 / 11.2 |

(C's deposited set is not a complete particle list: recall / precision there say little; the exhaustive agreement
does. The S cascade's time rises in the near-miss step: S03 near 3.9 -> 13.9 s, S05 3.3 -> 7.4 s - more candidates
near the threshold, from more particles.)

## Size ladder

Models planted at the calibrated envelope (tm2d-size-limit.md, deterministic seeds) into S00-S07 (thin ice) and
L00-L07 (lamellae) null images, the model map at B 0 as the template (the estimator reads B relative to it: S 1igt
median 128, 6be1 146, L 6swa 130); 12 particles per image; tm2d_audit.py run, tmsize.py eval / table (logistic fit of
detection on log mass with the background micrographs resampled; masses with hydrogens). 6be1: 4 images (48
particles). s / micrograph: the audit run's median, both arms in one job on one GPU (RTX 4500 Ada), except 2ffx
automatic (another host; B 100 fixed ran in the B 0 job: 125 s).

| background | model (kDa) | cascade B 0 | cascade auto | s / mic B 0 -> auto | Fast B 0 | Fast auto |
|---|---|---|---|---|---|---|
| S | 6bdf (650) | 0.958 | 0.979 | 79 -> 377 | | |
| S | 2ffx (475) | 0.396 | 0.615 (B 100 fixed: 0.635) | 30 -> 118 | 0.146 | 0.312 (1.8 s both) |
| S | 6be1 (241) | 0.167 | 0.292 | 111 -> 512 | | |
| S | 1igt (148) | | | | 0.021 | 0.052 (11 s both) |
| L | 1aon (848) | 0.062 | 0.083 | 130 -> 170 | | |

Half detection (recall 0.5 at the automatic threshold), S, cascade: logistic 447 kDa (95 % interval 391 - 498) -> 352
kDa (299 - 410); model-free ladder crossing 503 -> 373 kDa. Fast search: the two models do not bracket 0.5 (no
limit read). L: one model (848 kDa) only; the 2 MDa model's run had not finished one image after 75 min (cascade,
automatic B) and was stopped.

The cascade's time: the near-miss step (every candidate within 2 z of the threshold searched exhaustively at its
3 x 3 pixels) takes most of it, and with the blurred template more candidates fall in that band - 6bdf S00 near 67 ->
406 s with 1,739 -> 3,068 stored candidates and the same 12 picks.

## Panel

Panel, own templates, 3 micrographs per entry and their phase-randomised copies, the same tree and GPU (RTX 4500 Ada)
for both arms; recall / precision against the deposited particles (a quarter of the diameter), exh = against the
archived exhaustive search (B 0, 1 micrograph).

| entry | arm | picks | recall | precision | exh | null (3) | s |
|---|---|---|---|---|---|---|---|
| apoferritin, O, 130 A | cascade B 0 / auto | 632 / 752 | 0.708 / 0.833 | 0.834 / 0.824 | 0.831 / 0.880 | 0 / 1 | 6.1 / 8.1 |
| | Fast B 0 / auto | 327 / 398 | 0.371 / 0.453 | 0.844 / 0.847 | 0.450 / 0.490 | 0 / 0 | 0.49 / 0.45 |
| C8 channel, 110 A | cascade | 80 / 117 | 0.105 / 0.138 | 0.438 / 0.393 | 0.688 / 0.719 | 0 / 0 | 13.6 / 16.9 |
| | Fast | 15 / 30 | 0.012 / 0.027 | 0.267 / 0.300 | 0.094 / 0.156 | 0 / 0 | 0.70 / 0.78 |
| C3 trimer, 130 A | cascade | 17 / 17 | 0.009 / 0.009 | 0.647 / 0.647 | 0.125 / 0.125 | 0 / 0 | 28.9 / 28.7 |
| | Fast | 4 / 4 | 0.002 / 0.002 | 0.5 / 0.5 | 0 / 0 | 0 / 0 | 1.79 / 1.81 |
| D7 proteasome, 160 A | cascade | 2,905 / 2,906 | 0.899 / 0.899 | 0.298 / 0.298 | 0.914 / 0.914 | 0 / 0 | 12.4 / 12.6 |
| | Fast | 2,544 / 2,545 | 0.815 / 0.816 | 0.308 / 0.308 | 0.792 / 0.792 | 0 / 0 | 2.67 / 2.80 |
| 80S | cascade (= Fast) | 459 / 475 | 0.986 / 1.0 | 0.760 / 0.745 | - | 0 / 1 | 26.3 / 27.6 |
| C1, 150 A | all | 2 | 0 | 0 | 0 | 0 | 4.3 - 4.5 |
| C1, 100 A | all | 0 | 0 | 0 | 0 | 0 | 12.1 - 12.3 (cascade), 1.4 - 1.5 (Fast) |

False picks over every phase-randomised image above (S 16, L 8, C 8, panel 21 = 53): cascade 2 (B 0) -> 6
(automatic), Fast 0 -> 2. The threshold's nominal rate is 1 per image; the exhaustive search with B 100 made 1 on 4 S
images against 4 with B 0.

## Decision

The owner took the automatic B as the default with the near-miss step bounded (2026-12-22): bfactor -1 is the default
on branch gap/tm2dbfac-default, with the bound below. Without the bound the costs were:

- **Precision:** 0.01 lower (S, apoferritin, 80S) and 0.045 lower (C8 channel, 117 against 80 picks), against
  deposited sets that are not complete. The exhaustive search with B 100 is 0.014 lower.
- **False picks on phase-randomised images:** 2 -> 6 of 53 for the cascade and 0 -> 2 for Fast, against a nominal 53.
- **Time:** held-out S 10.4 -> 15.9 s, apoferritin 6.1 -> 8.1 s, C8 channel 13.6 -> 16.9 s, and ladder images 1.3 -
  4.8x. All of it was the near-miss step, which had more candidates within 2 z of the threshold (6bdf S00: 67 -> 406
  s, 1,739 -> 3,068 stored candidates, the same 12 picks). The Fast preset's time does not change.

The stage-rule fix (B 0 for the rule) holds whatever B is used.

## Bounded near-miss step

The near-miss step searches every candidate within NEAR_MARGIN (2) below the threshold again with the full grid at
its 3 x 3 pixels. Its cost per candidate is the exhaustive grid's size: 0.004 s for apoferritin (O symmetry) against
0.12 s for the C1 ladder model 2ffx. With the template's B from the micrograph, the band held 2.3x (S), 8.5x (2ffx)
and 5.2x (6be1) as many candidates.

What the step gains. Candidates were dumped with the step on every candidate in the band (auto B and B 0, RTX 4500
Ada). Gain = exhaustive z minus cascade z, deficit = threshold minus cascade z. A candidate is promoted only if its gain
reaches its deficit:

| set | candidates per micrograph | promoted | deficits of the promoted (median / max) |
|---|---|---|---|
| S held-out, auto B (16) | 2,148 | 644 | 0.68 / 1.99 |
| panel apoferritin (8 runs) | 838 | 237 | 1.15 / 2.0 |
| panel C8 channel (8 runs) | 505 | 158 | 0.51 / 1.98 |
| ladder 2ffx, auto B (8) | 947 | 35 | 0.27 / 1.15 |
| ladder 6be1, auto B (4) | 2,830 | 8 | - / - |

Promotions come from up to 2 below the threshold on apoferritin. A narrower band would lose them (margin 1.0 kept 438
of 644 on S), so the band stays. What differs between the sets is the gain: apoferritin candidates gain up to 5.4,
the ladder models' at most 1.5.

The rule (`Search._near_bounded`):

- Candidates are searched nearest the threshold first, in blocks: the first 128, then up to 512, 2048, ... in all.
- After each block, each remaining candidate counts the share of the gains found so far that are at least its
  deficit. The step ends when that sum is below 0.5, half a pick.
- The candidates nearest the threshold are the likeliest particles and gain the most, so the sum overstates what is
  left. Each block projects every template again, which is why there are few blocks (x4).

Replayed on the dumps, the rule kept every promotion on 2ffx, 6be1 and the panel, and 643 of 644 on S. It searched 14
% of the band on 2ffx, 5 % on 6be1, 84 % on C8, 92 % on S and all of it on the panel apoferritin.

Measured with the rule (auto B; "uncapped" = every candidate searched, the same code with CELERIS_TM_NEAR_STOP=0 or the
commit before; RTX 4500 Ada on a shared node, so the times are noisy by about 20 %):

| set | arm | recall | precision | null picks | s / micrograph |
|---|---|---|---|---|---|
| S held-out (16) | B 0 | 0.406 | 0.855 | 0 of 16 (earlier run) | 13.6 |
| | auto, uncapped | 0.518 | 0.845 | 3 of 16 (earlier run) | 17.4 |
| | auto, bounded | 0.518 | 0.845 | 3 of 16 | 18.4 (B 0 bounded 13.6) |
| panel apoferritin (3) | B 0 | 0.708 | 0.833 | 0 of 3 | 9.7 |
| | auto, uncapped | 0.831 | 0.823 | 1 of 3 (earlier run) | 10.5 |
| | auto, bounded | 0.832 | 0.824 | 1 of 3 | 10.2 |
| panel C8 channel (3) | B 0 | 0.105 | 0.438 | 0 of 3 | 15.1 |
| | auto, uncapped | 0.138 | 0.397 | 0 of 3 (earlier run) | 21.1 |
| | auto, bounded | 0.138 | 0.397 | 0 of 3 | 19.0 |
| ladder 2ffx (8, 12 planted each) | B 0 | 0.396 | 4.8 picks / mic | | 28.9 |
| | auto, uncapped | 0.615 | 7.5 picks / mic | 0 of 8 | 133.4 |
| | auto, bounded | 0.615 | 7.5 picks / mic | 0 of 8 | 31.9 |
| ladder 6be1 (4) | B 0 | 0.167 | 2.2 picks / mic | | 116.3 |
| | auto, uncapped | 0.292 | 3.5 picks / mic | 1 of 8 (the same image) | 511.3 |
| | auto, bounded | 0.292 | 3.5 picks / mic | 1 of 8 | 50.3 |

The ladder's bounded and B 0 bounded arms ran in one job, and in the same job the step on every candidate
(CELERIS_TM_NEAR_STOP=0) took 125.0 s per micrograph on 2ffx and 514.7 s on 6be1 for the same recall (0.615, 0.292)
and picks. The uncapped rows above are the commit before, in another job on the same node.

With the bound the careful search with the automatic B takes 1.35x the time of B 0 on S (18.4 against 13.6 s), where
the near-miss step on apoferritin is cheap and the rule searches 92 % of it (it is where the recall comes from), 1.10x on
2ffx, and less than B 0 itself on 6be1, whose near-miss step at B 0 is bounded too (116 -> 50.5 s, recall 0.167
both). B 0 with the bound: S 0.405 against 0.406 (3,307 against 3,309 picks), the panel's two entries identical or one
pick apart; the earlier panel arm and this one, with the same code, also differ by one pick.

## Lead B: the per-pixel standard deviation

The exhaustive statistic divides by each pixel's own standard deviation over its 20.6 M trials; at a particle, its
own partial matches raise that sd (z / SNR 0.82 in the size study). Offline, on saved exhaustive maps of S00-S03 (B 0,
RTX A5000) and their phase-randomised copies, detections at the image threshold (local maxima 0.4 diameters apart,
20 A to the deposited picks, inside half a template box):

| statistic | recall | precision | null picks (4 images) | z at the deposited picks, median |
|---|---|---|---|---|
| per-pixel mean and sd (the search) | 0.410 | 0.919 | 4 | 6.96 |
| local mean and sd (block medians over 2 diameters) | 0.940 | 0.800 | 451 | 9.18 |
| per-pixel mean, local sd (2 diameters) | 0.497 | 0.906 | 9 | 7.18 |
| per-pixel mean, the smaller of the per-pixel and local sd | 0.498 | 0.907 | 9 | 7.18 |
| per-pixel mean, local sd, threshold +0.10 (4 null picks) | 0.460 | 0.908 | 4 | |

The per-pixel mean is needed (a local mean makes hundreds of false picks); the local sd gains recall but raises the
null rate as well, and at the same null rate (threshold +0.1, chosen on the null images) the gain is 0.410 -> 0.460.
Four images of one set, an offset read from the same null images, and a threshold the statistic no longer derives:
not adopted; a follow-up would derive the threshold of the local-sd statistic and test it on held-out nulls.

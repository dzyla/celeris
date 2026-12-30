# Live extracts binned so that its refinements run padded: before / after on the RC Live panel

Question: Live extracted particles at the micrographs' pixel size (box_px 0). On fine pixels (0.4 - 0.85 A/px) the
automatic boxes were 450 - 576 px, and all six RC Live panel sessions with such boxes refined at pad 1 (one of them by
the out-of-memory fallback). One gave a wrong map with a reported 2.9 A. Rule tested here (fix/live-binned-extract;
development note "Live box and pad 1"): a Live extraction without a saved box is Fourier-cropped to the largest
box whose 3D refinement fits pad 2 on the session's smallest GPU (the whole card, `livesession.gpus.refine_budget`).
A box that fits is not binned, and a saved box wins. Rounds of the continuous refinement during the collection
crop their working box at load to what pad 2 fits in the memory that is free then (`engine.pad2_box`; section 4).

Case IDs are anonymous: live_a, live_b and live_c are the three RC panel entries that refined at pad 1; ctrl_a,
ctrl_b and ctrl_c are three entries of the same panel whose boxes fit pad 2 and must be unchanged.

## 1. Code and protocol

- before: dev main `b4ade3817` (2026-12-21, the gate before this branch). after: the branch at `0e14f87a5`, which
  makes the same binning decision for these sessions as the final rule (whole-card budget, ledger off, no template
  route; the later commits change when and where the decision is made, not its result here) but not the
  during-collection crop. after2: the branch at `75faab794` (the during-collection crop and the full-box round after
  the collection, section 4).
- Harness: scripts/e2_panel.py `run` / `score` at each variant's commit, unchanged from the panel (400 movies per
  hour, unattended, holds answered "continue" after 60 s, 45 min stall rule, 12 h limit). Arms "resolution" and "auto"
  for the three pad-1 cases, "resolution" for the controls.
- Environment as the panel: scratch folder off, GPU ledger off, a config folder per session. One LSF job per
  session, 2 GPUs and 16 cores of one node. GPUs: live_a and live_b 2 x RTX A5000 (24 GB), as in the RC run; live_c
  2 x RTX PRO 4500 Blackwell (32 GB); controls 2 x RTX 4500 Ada (24 GB).
- Scoring: the panel's (deposited model docked into the half maps' average, map-model FSC 0.5) and, for this record,
  every map scored again with each hand forced (the map mirrored or not, the docking searched at 6 and 10 A
  low-pass, the better kept per hand): `band` = mean map-model FSC over 8 - 3.5 A after docking, `FSC0.5` = its
  0.5 crossing. Checks of the scorer: the deposited EMDB maps against their models with the same code - live_a 2.27 A
  (mirrored 17.0), live_c 3.37 (18.0), ctrl_c 3.39 (40.6), ctrl_a 2.24 (29.9), ctrl_b and live_b below. The live_b
  deposited map has band 0.66 (mirrored 0.05) but FSC0.5 37.7 A, so the FSC0.5 crossing is not usable for live_b and
  its maps are judged by band; ctrl_b's deposited map 3.46 A (mirrored 26.0). Each map is read at its own pixel size
  (binned maps at the coarser one). The forced-hand scorer passes the half maps' average as both halves (no FSC
  weighting); at low resolution its FSC0.5 is coarser than the panel scorer's, and for ctrl_b the two disagree outright
  (panel 6.9 - 7.9 A, forced-hand band <= 0.008 in both hands for the same job's map) - not resolved here; both are
  listed.

## 2. Results

Reported = the final job's corrected masked FSC 0.143, beside the map-model numbers. "pad-1 rounds / rounds" = the
continuous refinement's rounds at pad 1 and all of them. Time = the session's wall time. Band and FSC0.5 are the
forced-hand scorer's, as-is / mirrored, the better hand in bold; "InitialModel band" = the same for the session's ab
initio map, before any refinement. Box: the raw box -> the extraction's box.

| case | arm | code | box (raw -> cut) | pad-1 rounds / rounds | reported (A) | panel map-model FSC0.5 (A) | band as-is / mirrored | FSC0.5 as-is / mirrored (A) | InitialModel band as-is / mirrored | time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| live_a | auto | before | 576 -> 576 | 2 / 2 | 2.84 | 12.065 | 0.028 / **0.188** | 24.1 / 12.6 | 0.037 / 0.113 | 146 |
| live_a | auto | after | 576 -> 384 | 2 / 2 | 2.99 | 14.135 | 0.026 / **0.066** | 23.5 / 13.8 | 0.023 / 0.049 | 159 |
| live_a | resolution | before | 576 -> 576 | 1 / 1 | 2.92 | 13.962 | 0.015 / **0.018** | 21.6 / 21.1 | 0.009 / 0.018 | 168 |
| live_a | resolution | after | 576 -> 384 | 2 / 2 | 2.92 | 13.82 | 0.003 / **0.057** | 15.8 / 14.0 | 0.025 / 0.016 | 156 |
| live_a | resolution | after2 | 576 -> 384 | 0 / 1 | 2.78 | 13.95 | 0.016 / **0.054** | 21.2 / 13.9 | 0.025 / 0.040 | 138 |
| live_b | auto | before | 480 -> 480 | 1 / 1 | 13.63 | 22.153 | 0.002 / **0.003** | 37.8 / 39.1 | -0.000 / 0.002 | 82 |
| live_b | auto | after | 480 -> 384 | 0 / 1 | 12.78 | 42.709 | 0.015 / **0.017** | 42.8 / 42.2 | 0.007 / 0.003 | 80 |
| live_b | resolution | before | 480 -> 480 | 1 / 1 | 13.63 | 22.251 | 0.001 / **0.001** | 41.5 / 41.3 | 0.003 / 0.006 | 83 |
| live_b | resolution | after | 480 -> 384 | 0 / 1 | 9.29 | 21.984 | **0.025** / 0.018 | 39.2 / 41.7 | 0.003 / 0.004 | 83 |
| live_c | auto | before | 450 -> 450 | 0 / 1 | 4.23 | 13.668 | 0.003 / **0.005** | 14.6 / 14.5 | 0.006 / 0.008 | 67 |
| live_c | auto | after | 450 -> 400 | 0 / 1 | 3.82 | 13.787 | **0.006** / 0.002 | 13.7 / 14.6 | 0.007 / 0.003 | 67 |
| live_c | resolution | before | 450 -> 450 | 0 / 1 | 4.23 | 13.631 | **0.008** / 0.002 | 14.3 / 14.0 | -0.004 / 0.003 | 69 |
| live_c | resolution | after | 450 -> 400 | 0 / 1 | 4.84 | 14.399 | **-0.001** / -0.003 | 14.9 / 13.9 | 0.001 / 0.008 | 68 |
| ctrl_a | resolution | before | 384 -> 384 | - | no map | - | - | - | - | 88 |
| ctrl_a | resolution | after | 384 -> 384 | 0 / 1 | 3.48 | 3.399 | **0.561** / 0.017 | 3.4 / 30.5 | 0.388 / 0.019 | 65 |
| ctrl_b | resolution | before | 288 -> 288 | 0 / 1 | 4.25 | 7.872 | 0.004 / **0.008** | 29.9 / 41.3 | 0.006 / 0.002 | 165 |
| ctrl_b | resolution | after | 288 -> 288 | 0 / 1 | 4.13 | 6.853 | **0.005** / -0.001 | 38.5 / 40.8 | 0.005 / 0.004 | 156 |
| ctrl_c | resolution | before | 360 -> 360 | 0 / 1 | 6.64 | 11.015 | 0.003 / **0.044** | 28.1 / 11.1 | 0.005 / 0.035 | 58 |
| ctrl_c | resolution | after | 360 -> 360 | 0 / 1 | 6.41 | 26.16 | 0.005 / **0.029** | 35.8 / 25.9 | 0.008 / 0.018 | 57 |

What the numbers say:
- The binning by itself did not get every session padded. live_b (both arms) and live_c refined at pad 2 after
  binning; live_a, binned 576 -> 384 px on a 24 GB card, still refined both rounds of each arm at pad 1 on the `0e14f87a5`
  code, because its rounds planned with a third of the card (section 4); on the final code (after2) its one round
  ran at pad 2 at 384 px. The controls kept their boxes and padding (box and pad
  identical before and after).
- Binning did not make any wrong map right. live_a, live_b and live_c give maps that do not match the deposited model
  in either hand (band <= 0.06; one exception, live_a auto before, mirrored band 0.19 / FSC0.5 12.6 A, a partly right
  map in the wrong hand) while their reported resolutions are 2.8 - 4.8 A (9.3 - 13.6 A for live_b). The maps are
  wrong before the box matters: their InitialModels already score band <= 0.04 as they are (0.11 mirrored for live_a
  auto before). Why these sessions report such resolutions for wrong maps is being investigated separately.
- live_b after binning: reported 9.29 / 12.78 A (resolution / auto) vs 13.63 A before, map-model 21.98 / 42.71 A vs
  22.25 / 22.15 A; band 0.025 / 0.017 vs 0.001 / 0.003. Wrong maps before and after; the auto arm's panel number is
  worse after binning.
- live_c (32 GB card) is worse after binning on the resolution arm: map-model FSC0.5 14.40 vs 13.63 A by the panel
  scorer and reported 4.84 vs 4.23 A; on the auto arm reported 3.82 vs 4.23 A and map-model 13.79 vs 13.67 A. All four
  maps are wrong (band <= 0.01), so these differences are differences between wrong maps. In the RC run box 450 ran
  out of memory and fell to pad 1; in today's before run it did not (its round ran at pad 2 at 450 px), so binning to
  400 px bought nothing measurable on this card.
- The controls vary between runs for reasons upstream of the box: ctrl_a's before run stalled at the 2D selection
  (1,338 particles kept, under the session's 2,000) while the after run gave 3.40 A against the model; ctrl_c's
  InitialModel differed (mirrored 14.1 vs 26.1 A) and so did its final map (11.1 vs 25.9 A). Two sessions per arm are
  not enough to see a binning effect smaller than this spread.

## 3. GPU memory calibration (active set)

The RC out-of-memory on live_c (box 450, D2, 32 GB) was not in refine_peak's estimate: a refinement with an active
set keeps a pair of half-grid accumulators of its own. Measured (CELERIS_PROFILE_3D=mem, live_c's particles, 93k,
forced pad 2): box 256 active-set iteration peak 6.27 GB vs estimate 4.62 GB without the term and 6.23 GB with
`ACTIVE_KEPT_G3` = 12 B per padded voxel; boxes 320 / 384 ran no active round (peaks 7.24 / 12.36 GB vs estimates
7.98 / 12.99). With the term the 450 px estimate is 28.9 GB, above the 27.2 - 27.8 GB the 32 GB card allows, as observed.

## 4. Rounds during the collection

Why live_a resolution (after) stayed at pad 1: Live runs its jobs at CELERIS_GPU_SHARE 3 while the collection runs
(jobs_per_gpu 3), so the refinement planned with a third of the 24 GB card, 6.8 GB, and kept that share for all its
rounds. When round 1 started, the session's Class2D ran on the same GPU (it ended 16 min later) and the movie chain on
the other GPU (it ended 10 min later). The loader kept a 364 px working box (its pad-1 footprint); pad 2 needed
11.2 GB. Round 2 ran after the collection, still with the share: pad 1 again.

Fix (commits `ad2397e6f` .. `75faab794`):
- A Live round crops its working box at load (`engine.pad2_box`, `jobs_sources.live_round_fit`) until its own padded
  refinement fits 90 % of the GPU memory free then, which is what the share and the other running jobs leave
  (gpu_free, measured, not assumed). The footprint is the round's own (`refine_peak` with its local_reg, ref_denmod
  prior and, when its particle count turns it on, the active set) plus the 1.5 GB particle store and 24 b^3 of
  volumes the refinement holds before refine_pad reads the free memory. Floor: Nyquist not coarser than 0.8 x the
  round's reference resolution. On live_a's numbers: 222 px at pad 2 with the active set (Nyquist 2.08 A, reference
  3.54 A) instead of 364 px at pad 1.
- If no padded box fits above the floor, the round keeps the pad-1 box, says so in its log and is flagged.
- After the collection, a round that is alone on its card (no other process, no other ledger slot) plans with the
  whole card (`engine.elastic_share` before the round, `elastic_release` after); during the collection it never does,
  because the session's jobs start on the card at any time.
- After the collection, a refinement whose best round was cropped runs one more round on its selection on the whole
  box, at the padding that box then fits, and that round becomes its map whatever its resolution
  (`jobs_refine3d._needs_full_round` / `_takes_best`): the session's final map is never the crop.

Why crop, not wait or bin the stack to the share: the other jobs hold the memory until the collection ends, so a
waiting round would not run before then, and the session gets no map while it collects. Binning the stack to a
share-3 budget caps every later round, including those that have the whole card after the collection (576 px would
go to about 256 px for good). A cropped round during the collection is padded at a Nyquist still finer than its
reference, and the final round undoes the crop.

Open (development note "Live box and pad 1"): the whole-card borrow is a snapshot, not a ledger reservation;
the best round is otherwise chosen by resolution alone; secondary GPUs are not checked by the fit; refine_pad leaves
the active set out.

Real-data check, after2 (live_a resolution, code `75faab794`, the same A5000 class): its first round started after
the collection had ended (live_end set), so
it was not cropped and planned with the whole card; it ran at pad 2 at the binned 384 px, reported 2.78 A,
map-model 13.95 A (band 0.016 / 0.054), a wrong map like every live_a map here. The crop during the collection is
therefore covered on real data only by the numbers above (the after run's 6.8 GB) and by the tests
(tests/test_live_binned_extract.py), not by a session whose round cropped.

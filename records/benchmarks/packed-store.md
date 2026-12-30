# Packed spectra store: int8 disc vs the 16-bit stores in Refine3D (2026-11-18 / 19)

Post-fix status (2026-11-27): the Refine3D pairs (resolutions, map-model) predate the 2026-11-25 refinement mask fix
(1767a42a); not rerun (record postfix-rerun, section J). Its Celeris times were not re-measured on current code.

Why: the preprint (Methods, "packed store") quotes int8 vs 16-bit Refine3D pairs (beta-gal 4,604: 2.892 / 2.893 A;
153k: 2.668 / 2.669 A; our own 88k set: 3.923 / 3.920 A; 2.5-2.7x less host memory, 153k 31.6 -> 12.6 GB; 2 and 13 %
less time). The only source was the comment at `jobs.STORE_BITS_3D` (and commit aa0ce576); no runs identified, no record
(our notes). This file is that record, measured again.
Record: records/data/packed-store.json. Script: scripts/packed_store_bench.py.

## Protocol

- Code: main 40d947af, unchanged during the runs.
- Arms, set by `CELERIS_STORE_BITS` (engine.py; overrides `Params.store_bits` / `STORE_BITS_3D`):
  - `sq` = 0, the square half spectra as fp16. This is the comparison of the comment and of aa0ce576 ("against the
    square fp16 store"), so the preprint's "16-bit store" is the square store.
  - `pk16` = 16, the packed disc |k| <= b/2 in fp16.
  - `pk8` = 8, the packed disc as int8 with per-particle, per-shell scales (the 3D jobs' default).
- Each arm runs as one process (`packed_store_bench.py run`): Refine3D inline, with defaults and the same inputs in
  every arm. Refine3D seeds are fixed, so a repeat of an arm is the same refinement. The GPU slot comes from the
  machine's GPU ledger on the workstation and from the LSF job on the cluster.
- Order: sq, pk8, pk16 on the workstation and sq, pk16, pk8 on the cluster node. Then `sq2` and `pk8b` ran back to
  back as repeats with a warm page cache.
- Recorded per arm:
  - Reported resolution: corrected masked FSC 0.143 by the shell rule; the interpolated crossing is in brackets.
  - Map-model FSC: mean in the band and FSC 0.5, in the model's mask. The model is docked ONCE into the sq arm's
    half-map average and the same placement is used for every arm (refine_presets_eval.score_fixed).
  - cc of each arm's half-map average with the sq arm's, inside the sq arm's solvent mask.
  - Store size: from the job's own `[load] streaming` log line.
  - Peak process memory: `ru_maxrss` of the arm's process, which includes the pinned store.
  - Job time: run start to finish, without any wait for the GPU slot.
- Contention, sampled every 10 s while the job held its GPU: 1-min load, other processes on its GPU, and the
  utilisation of the machine's other GPUs.
- Timing rule: a time counts only when the machine was quiet, meaning no other GPU work on the machine and a low load.
  A ratio is taken only between quiet runs that both had a warm cache.

Sets:
- **bgal450 (stand-in for "beta-gal 4,604, box 450").** The original set (a cluster copy of a working project) was deleted with the
  2026-11-14 cleanup. The stand-in uses the same data: EMPIAR-10204, the 24 RELION-tutorial movies, from a
  chain (MotionCtf -> blob picks -> 2D -> ab initio D2 -> refinements). It is re-extracted at 0.885 A/px, box 450,
  re-centred on that chain's last refinement, which gives 5,105 particles. Refine3D runs with D2 from the chain's ab
  initio map. Model 6CVM, band 3.5-2.8 A. Its resolution is NOT comparable with the comment's 2.892 A: different
  particles and different preprocessing.
- **r153.** The 153,345 beta-gal particles at 320 px, 1.2445 A/px, D2 (refine-scaling.md, same case ID). Refine3D
  starts from the Celeris ab initio map. Model 6CVM, band 3.5-2.8 A.
- **ih88 (our own set, anonymous ID).** 88,065 particles, box 360, 1.6 A/px, C1. Refine3D defaults with the inputs of the
  source refinement (its CtfRefine particles, the selection's poses and its map). That source refinement ran with
  non-default settings (marginalize 4, NU, ref_denmod), so these default runs do not repeat its 3.92 A. The model is
  the project's own refined model, built into a map of these same particles: it is NOT independent of them. Band
  4.5-3.9 A.

Hardware:
- bgal450 and r153: a workstation with one RTX PRO 4000 Blackwell (24 GB), 32 threads and 122 GB RAM; stacks on local
  NVMe. Other users' jobs ran on the other GPUs of the machine during most runs.
- ih88: a cluster node with an RTX PRO 4500 Blackwell (32 GB) and 80 cores; stacks on the cluster's network file system. The LSF job held all
  four GPUs of the node, so nothing else ran there.

## Results

| set | arm | store (size, where) | FSC 0.143 (interp.) | map-model band / FSC 0.5 | cc with sq | peak RSS | job time | 1-min load |
|---|---|---|--:|--:|--:|--:|--:|--:|
| bgal450 | sq | square fp16, 2.1 GB pinned host | 2.99 (2.990) | 0.5584 / 3.005 | 1 | 10.9 GB | 107.0 s | 11-16 |
| | pk16 | fp16 disc, 1.6 GB pinned host | 2.99 (2.989) | 0.5587 / 3.006 | 0.99394 | 10.9 GB | 105.8 s | 14-19 |
| | pk8 | int8 disc, 0.8 GB **on the GPU** | 2.99 (2.984) | 0.5588 / 3.005 | 0.98965 | 8.9 GB | 104.2 s | 8-13 |
| | sq2 / pk8b | repeats | 2.99 (2.990) / 2.99 (2.984) | 0.5584 / 0.5588 | 1 / 0.98965 | 10.8 / 8.9 GB | 104.6 / 95.4 s | 4-6 / 4-5 |
| r153 | sq | square fp16, 31.6 GB pinned host | 2.67 (2.664) | 0.8266 / 2.671 | 1 | 45.1 GB | 550.5 s | 8-22 |
| | pk16 | fp16 disc, 24.9 GB pinned host | 2.67 (2.664) | 0.8266 / 2.671 | 0.99997 | 45.1 GB | 465.6 s | 3-8 |
| | pk8 | int8 disc, 12.6 GB pinned host | 2.67 (2.662) | 0.8267 / 2.672 | 0.99990 | 29.2 GB | 469.6 s | 3-9 |
| | sq2 / pk8b | repeats | 2.67 (2.664) / 2.67 (2.662) | 0.8266 / 0.8267 | 1.00000 / 0.99990 | 45.1 / 29.2 GB | 502.6 / 453.6 s | 3-10 / 3-9 |
| ih88 | sq | square fp16, 23.0 GB pinned host | 4.03 (4.008) | 0.4933 / 4.185 | 1 | 42.6 GB | 572.0 s (cold cache) | 0-7 |
| | pk16 | fp16 disc, 18.1 GB pinned host | 4.03 (4.008) | 0.4932 / 4.185 | 0.99984 | 42.5 GB | 423.9 s | 1-4 |
| | pk8 | int8 disc, 9.1 GB pinned host | 4.03 (4.008) | 0.4933 / 4.185 | 0.99977 | 26.7 GB | 416.7 s | 1-4 |
| | sq2 / pk8b | repeats | 4.03 (4.008) / 4.03 (4.008) | 0.4933 / 0.4933 | 1.00000 / 0.99977 | 42.5 / 26.6 GB | 454.5 / 418.2 s | 1-4 / 1-6 |

Map quality:
- Within each set every arm reports the same resolution by the shell rule. The interpolated crossings differ by at most
  0.006 A, and map-model band means by at most 0.0004.
- Each repeat reproduces its first run: identical numbers, cc 1.00000 with it.
- int8 against the square store, cc of the half-map averages: 0.99990 (r153) and 0.99977 (ih88), close to the
  comment's 0.99986 / 0.99990. On bgal450 it is 0.98965, and the fp16 disc gives 0.99394 there. On this small set the
  refinement settles on a slightly different map once its input changes, and the map-model FSC is the same.

Memory:
- The store sizes match the comment exactly where the set is the same: r153 31.6 -> 12.6 GB and ih88 23.0 -> 9.1 GB
  (2.5x). The fp16 disc gives 24.9 / 18.1 GB.
- Peak process memory falls by less: r153 45.1 -> 29.2 GB (1.55x) and ih88 42.5 -> 26.6 GB (1.60x). So the
  preprint's "2.5-2.7 times less host memory" is the store's size, not the process's.
- On bgal450 the int8 store (0.8 GB) went to the GPU (placement rule: under max_c64_gb with room left), while the
  square and fp16 stores were in pinned host RAM. Host memory there is not a like-for-like comparison: 10.8 -> 8.9 GB.

Time:
- ih88 (quiet node, warm cache) is the only set with a ratio. Square 454.5 s; int8 416.7 / 418.2 s, i.e. 0.92x (8 %
  less); fp16 disc 423.9 s (7 % less). The cold-cache square run (572.0 s) spent 127 s waiting for the stacks to be
  read from the network file system (159 s load vs 46 s warm) and is not used.
- bgal450 and r153 are times under load: the machine was never quiet. Other users' jobs held one or two other GPUs at
  ~85-100 % during most runs, and the load went up to 22 on 32 threads. No ratio is taken; for reference, the repeats
  ran sq2 -> pk8b in 104.6 -> 95.4 s and 502.6 -> 453.6 s.
- A first bgal450 attempt waited for every GPU of the workstation: an inline Refine3D with all GPUs visible holds all
  of them (scheduler.own_hold). It was stopped and rerun pinned to one GPU, so no job time is affected.

## Against the comment / preprint

- **Same, where the runs are comparable.** Resolution is unchanged by the store on all three sets, map-model FSC is
  unchanged, the r153 and ih88 store sizes are the comment's exactly, and int8 cuts time on the one quiet machine
  (8 %).
- **The numbers differ:**
  - The resolutions are not the comment's. The 4.6k set no longer exists (stand-in 2.99 A, not 2.892), and ih88 ran
    at defaults (4.03 A, not 3.92 A, which was a NU / marginalize run). Only r153 is the same set: 2.664 / 2.662 A
    interpolated here vs 2.669 / 2.668 A.
  - "Host memory 2.5-2.7x less" holds for the store's size; the process's peak memory falls 1.55-1.60x.
  - "2 and 13 % less time" was not reproduced as such: the one quiet pair gives 8 %, and the workstation runs are
    under load (no ratio).
  - The baseline in all of this is the square fp16 store, not a packed 16-bit store; the packed fp16 disc gives the
    same maps at 79 % of the square store's size.

## Row 87 at 0.4.4 (ecf3711c9; records/data/packed-store-bgal-044.json): the EMPIAR-10204 values the paper cites

scripts/packed_store_bench.py, arms ps_sq / ps_pk16 / ps_pk8 / ps_sq2 / ps_pk8b, one RTX PRO 4000 Blackwell with
CELERIS_VRAM_GB=16, the card idle before each run, other GPUs busy and the host load not controlled (r153: 1-min load
9 - 19, stacks read at ~204 MB/s, 141 - 145 s of each run waiting for them). Times not quoted.

- r153 (153,345 particles, 320 px, D2): every arm 2.65 A in 10 iterations (interpolated sq 2.649 / sq2 2.650, pk8 2.648 /
  pk8b 2.647); map-model band 3.5 - 2.8 A against 6CVM 0.8349 / 0.8349 (sq / sq2), 0.8348 / 0.8349 (pk8 / pk8b), FSC 0.5
  2.646 - 2.647 A; correlation with ps_sq's map 0.99998 (pk8), 0.999981 (pk8b); store 12.6 GB (8-bit) / 24.9 GB (disc
  float16) / 31.6 GB (square); peak RSS 40.4 / 40.5 GB (square), 31.4 (pk16), 20.3 / 20.6 GB (8-bit).
- bgal450 (5,105 particles, 450 px): every arm 2.93 A in 7 iterations (2.917 - 2.918), map-model 0.5708 (pk16 0.5706),
  correlation 0.99979 (8-bit); the 8-bit store (0.8 GB) kept on the GPU.

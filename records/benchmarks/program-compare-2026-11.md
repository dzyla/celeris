# Celeris vs RELION vs cryoSPARC: the missing comparisons under the idle protocol (2026-11)

Question: run the missing comparisons between Celeris, RELION and cryoSPARC on the workstation, "make it count".
Inventory of what existed before (matrix, gaps): section 1. Protocol: section 2. Results by window: sections 3 on.
Data: records/data/program-compare-2026-11.json (no paths: scripts/public_record.py). Scripts: scripts/idle_gate.py
(gate, sampler, run wrapper), scripts/ledger_reserve.py (GPU ledger slots of the cards not timed on, held during a
window), scripts/cs_paper_rerun.py (cryoSPARC reruns), scripts/relion_compare.py (RELION / Celeris arms; adds the
whole HCN1 set and repeat arms).

## 1. Inventory before these runs (2026-11-26)

Rows = steps, comparator columns; "strict" = load < 8 for 5 min before and no compute process on any GPU;
"job-GPU" = load gate + only the job's GPU free (the 2026-11-19 Celeris repeats, GPUs 0 / 2 / 3 as free).

| Step | vs cryoSPARC | vs RELION | Gap a reviewer names first |
|---|---|---|---|
| Motion + CTF | T20S 20 movies: cryoSPARC one loaded run (235.4 s); Celeris strict median 66.8 s | E2E-4 single runs (RTX 5090) | cryoSPARC idle repeats |
| Picking | 7 anonymous sets, precision / recall at both programs' thresholds, one 2D seed, no load gate | none scored | public sets, seeds, gate |
| 2D | 4 sets, cryoSPARC single loaded runs; Celeris job-GPU medians (348k strict) | bgal 4,452 strict 3 v 3 | cryoSPARC idle; RELION on HCN1 / T20S |
| Ab initio | cryoSPARC with symmetry imposed, single loaded; E3 (C1) jobs run 11-21..23 under a job-GPU gate, results never recorded | bgal strict 3 v 3 | C1 timings; HCN1 E3 |
| 3D refinement | Table refine: cryoSPARC single loaded; Celeris job-GPU (bgal / T20S / HCN1) or strict (CB1, 153k) medians | bgal / T20S single ungated; HCN1 8k strict 3 v 3 | idle cryoSPARC; RELION full HCN1, bgal / T20S medians |
| 3D classification | ARI on synthetic mixtures and EMPIAR-10076, 3 seeds; no gate; mixed cards | RELION 4 on cluster / CPU | same-card idle timing |
| CTF refine + polish | version-1 bgal only | E2E-4 step times (one contended) | isolated comparison |
| Local refinement, local resolution, sharpening | none | none | everything |
| Movies to map | none (published vendor figures only) | E2E-4 (RTX 5090) single runs | cryoSPARC chain; RELION clean chain |

Every cryoSPARC time of the paper's tables was a single run during the Celeris benchmark session of 2026-11-04 UTC
(records/jobs/README.md): none was an idle-machine time. Every Celeris speed row predates the 2026-11-25 mask fix
(1767a42a); the published Celeris times are re-timed on current main (section 5).

## 2. Protocol

- Card: one RTX PRO 4000 Blackwell (24 GB) of the workstation, the same card for every
  program unless a row says otherwise; 32 hardware threads; one timed job at a time on the machine.
- Gate before every timed run (scripts/idle_gate.py `wait`, the fast-climb gate_cmd.py rule): the last 5 minutes hold
  >= 28 samples (10 s apart), all with the 1-minute load < 8, none with a compute process on any GPU, and no failed
  load / nvidia-smi query (a failed query counts as not idle).
- During the run (`judge`): every sample ok, no compute process on any GPU but the run's own (on its GPU), no gap > 30 s
  between samples, and the 1-minute load < 8 - except that a sample with load >= 8 counts as a break only if processes
  other than the run's own (its job processes plus the cryoSPARC master for a cryoSPARC run; for Celeris, its job and
  its children) used >= 1 CPU core on average over the minute before it (the minute before the run's start included).
  GPU processes count as the run's own only by pid ancestry or by the job's identifiers in their own or their
  parents' command lines, never by user (another job of the same program is foreign). The run's own GPU process must
  be seen on the configured GPU. Every sample is recorded. A run that breaks
  the rule is invalid: kept with the reason, and run again (at most 3 attempts).
- Median of 3 per row. cryoSPARC: random_seed 1, 2, 3; its SSD particle cache on and warm (one untimed Cache
  Particles on SSD job per particle set before its first timed job; a timed job counts only when its event log shows no
  cache misses). cryoSPARC time = started_at -> completed_at of the job record (the process time of the paper's
  tables); queued -> completed and the driver's wall clock recorded beside it.
- cryoSPARC jobs: each recorded paper job made again with its own type, inputs and user-set parameters
  (cs_paper_rerun.py: params_spec of the recorded job.json, or the values that differ from the job register's defaults).
  Inputs: the recorded imports where their stack files exist; bgal 4,452 and HCN1 39,352 re-imported (same .star,
  copies of the same stack files, sign -1) because the recorded imports' stacks are gone.
- Quality: scored for both programs by one tool in one common mask (scripts/csbench_score.py --no-refine --dock-once,
  map-model FSC against the deposited model), not by the timed runs' own reports.

## 3. Window 1 (2026-11-26 20:00 - 11-27 10:00): cryoSPARC rows of the paper's tables

cryoSPARC v5.0.6, one RTX PRO 4000 Blackwell, every run gated before and during, cache warm, worker on the configured
GPU; median (range) of random_seed 1-3. "Recorded" = the single job of the paper (2026-11-04, a loaded session).

| Row | Set | Job | Idle median s (range) | Recorded s |
|---|---|---|--:|--:|
| C2D-1 | β-gal EMPIAR-10204, 4,452 | 2D K 20 | 125.7 (125.0-125.7) | 123.4 |
| C2D-2 | HCN1 EMPIAR-10081, 39,352 | 2D K 50 | 146.2 (145.2-148.0) | 136.4 |
| C2D-3 | T20S EMPIAR-10025, 10,113 | 2D K 50 | 138.0 (137.7-138.5) | 132.4 |
| C2D-4 | β-gal 348,241 at 64 px | 2D K 100 | 442.2 (441.6-442.2) | 431.6 |
| AB-1 | β-gal 4,452 | ab initio, D2 | 207.2 (205.7-208.3) | 193.8 |
| AB-2 | HCN1 | ab initio, C4 | 238.9 (234.9-240.4) | 218.0 |
| AB-3 | T20S | ab initio, D7 | 569.1 (380.1-1,029.2) | 1,370.8 |
| REF-1 | β-gal 4,452 | NU, D2 | 199.0 (197.7-199.6) | 195.8 |
| REF-2 | T20S | NU, D7 | 349.9 (347.2-350.0) | 342.1 |
| REF-3 | HCN1 | NU, C4 | 412.2 (410.4-414.1) | 431.0 |
| REF-4 | CB1-Gi EMPIAR-10288, 90,992 | NU, C1 | 361.9 (302.9-364.6) | 312.2 |
| DEF-1 | β-gal 4,452 | homogeneous, D2 | 109.5 (109.4-109.9) | 100.7 |
| DEF-2 | T20S | homogeneous, D7 | 127.1 (125.1-127.4) | 127.4 |
| DEF-3 | HCN1 | homogeneous, C4 | 203.4 (203.0-226.8) | 210.8 |
| CB1-Gi | CB1-Gi | homogeneous, C1 | 209.2 (203.8-211.1) | 194.8 |

- Relative to the idle medians ((recorded - idle) / idle), the loaded session's single runs are -14 % to +5 %, 11 of
  14 shorter (REF-4 -13.7 %, REF-3 +4.6 %; AB-3 excluded). AB-3 is the exception: 1,370.8 s recorded vs 569.1 s idle,
  and its three idle seeds themselves span 380-1,029 s (load max 2.9-5.3, nothing else on any GPU): the spread is
  cryoSPARC ab initio's own on this set.
- NU refinements reach a 1-minute load of 8.9-11.1 from cryoSPARC's own threads (other processes < 1 core): valid
  under the rule above.
- Not yet timed in this window: β-gal 153k homogeneous (REF-5 / REF-L) and NU (REF-5-NU); see window 2.
- Lost window time: about 6.8 h of the 14 h, in three spells, when other GPU work ran on the workstation; the gate
  held every timed job back. Two runs during which another program appeared on another GPU were invalidated and kept:
  C2D-4 seed 1 (repeated, valid on the second attempt) and REF-5 seed 1 (not repeated in this window: REF-5 moves to
  window 2 with seeds 1-3). The 2D rows and the HeteroRefine / Class3D timings planned after the cryoSPARC rows moved
  to window 2.
- The window-1 runs were judged again from the stored samples after a review of the gate (GPU processes matched by
  their parents' command lines, the master's CPU by its command line rather than by user, the minute before a run's
  start always in the other-processes CPU window): no run changed (other processes' CPU at the load >= 8 samples
  <= 0.23 cores).

## 4. E3 quality (cryoSPARC ab initio in C1, the runs of 2026-11-21..23; times not evidence)

The referee experiment E3's cryoSPARC jobs ran under a gate on the job's GPU only (load up to 26 during some), so their
times are not idle-protocol evidence; their maps are scored here for quality only. Ab initio maps against the recorded
NU map (scripts/csbench_abinitio.py, the Table c2d measure and references), cryoSPARC maximum resolution 12 Å
(its default), box 128:

| Set | cryoSPARC C1, 1 class (seeds 1-3) FSC 0.5 / model cc | C1, 3 classes (largest class) | Celeris InitialModel (median repeat of 2026-11-19) |
|---|---|---|---|
| β-gal 4,452 | 11.38 Å / 0.876-0.886 | 10.99 Å / 0.893-0.894 | 5.69 Å / 0.922 |
| T20S | 12.22 Å / 0.693-0.714 | 12.22-12.62 Å / 0.579-0.710 | 5.65 Å / 0.843 |

Refinement from each start (cryoSPARC homogeneous refinement, the published symmetry, csbench_score with the set's
recorded homogeneous refinement in one common mask; band mean map-model FSC, common mask):

| Set | from cryoSPARC C1 K1 | from C1 K3 | from Celeris InitialModel | recorded homogeneous refinement (same pairs) |
|---|---|---|---|---|
| β-gal (4.0-3.0 Å) | 0.618 / 0.600 / 0.604 | 0.630 / 0.604 / 0.620 | 0.603 / 0.602 / 0.603 | 0.602-0.618 |
| T20S (3.6-2.9 Å) | 0.289 / 0.287 / 0.286 | 0.288 / 0.291 / 0.287 | not run | 0.284-0.285 |

Every start reaches the known structure (refinement map-model FSC 0.5 equal to the reference's: 4.25 / 4.16 Å). HCN1
E3 was not run; its C1 ab initio is timed in window 2 (part A).

## 5. Window 2 (2026-11-27 19:55 - 11-28 07:53): RELION vs Celeris Refine3D, Celeris 2D rows

Celeris tag bench-2026-11-27 (348ada74, the frozen benchmark version); RELION 5.0.1; one RTX PRO 4000 Blackwell for
every run; the GPUs not timed on held in the machine GPU ledger; nothing else on any GPU during the window.

Refine3D defaults of both programs on the same particles, half split and 30 Å start (scripts/relion_compare.py;
RELION: GUI defaults, 3 MPI ranks × 6 threads, one GPU). Job seconds, the first attempt of each planned repeat:

| Set | Celeris | RELION | Ratio of medians |
|---|---|---|--:|
| β-gal EMPIAR-10204, 4,452 | 31.3 / 31.7 / 32.0 (median 31.7) | 345.3 / 344.1 / 380.4 (median 345.3) | 10.9 |
| T20S EMPIAR-10025, 10,074 | 64.6 / 63.8 / 64.7 (median 64.6) | 1,308.9 / 1,305.0 (n = 2; repeat 3 dropped under the one-run rule of 11-28) | - |
| HCN1 EMPIAR-10081, 39,352 | 106.1 / 106.0 / 106.5 (median 106.1) | window 3 | - |

- RELION's MPI ranks are started by the MPI launcher outside the harness's process tree: the gate counted them as other
  programs and repeated every RELION run up to three times. Judged again from the stored samples with the RELION
  build's processes as the run's own (scripts/idle_gate.py `run` does so since), every attempt keeps the rule (load
  peaks 8.7-11.9 from RELION's own 18 threads; other processes <= 0.70 cores). All valid β-gal attempts: 342.2-387.1 s
  (9 runs); T20S 1,284.8-1,324.8 s (4 runs).
- The published Celeris times of these rows (45.5 / 76.0 s) predate the 2026-11-25 mask fix.
- Quality of the same runs (scripts/relion_compare.py score: one common mask per set; corrected masked FSC 0.143 by
  RELION's shell rule; map-model FSC band mean to the deposited model, model mask / common mask). β-gal (6CVM, 4.0-3.0
  Å): Celeris 3.154 Å, 0.673 / 0.638 (all three runs alike); RELION 3.19-3.22 Å, 0.633-0.634 / 0.592-0.594. T20S (3J9I,
  3.6-2.9 Å): Celeris 3.13 Å, 0.375 / 0.309; RELION 3.18 / 3.21 Å, 0.342-0.350 / 0.273-0.280. HCN1 39,352 (5U6O,
  4.5-3.6 Å; the RELION run of window 3): Celeris 3.78-3.83 Å, 0.667-0.669 / 0.580-0.581; RELION 4.27 Å, 0.429 / 0.300.

Celeris 2D rows (scripts/class2d_rows_timing.py, the corrected-rows settings), median of 3 valid repeats:

| Case | Particles | Median s | Runs s |
|---|---|--:|---|
| v3 | β-gal 4,452 | 27.7 | 37.9 / 27.7 / 25.4 |
| v1 | HCN1 39,352 | 105.0 | 105.4 / 105.0 / 105.0 |
| v2 | T20S 10,113 | 164.2 | 165.0 / 163.7 / 164.2 |

The HeteroRefine / Class3D timings of the class-separation work ran first in this window (19 + 18 runs, recorded in
hetero-junk-2026-11 and the HeteroRefine default's record). Not reached in window 2: the cryoSPARC 153k rows, motion /
CTF and C1 ab initio, the Celeris preset / ab initio / post-fix rows, RELION HCN1 39k (window 3) and T20S repeat 3
(dropped).

## 6. Window 3 (2026-11-28 19:55 - 11-29 06:24): heterogeneity, cryoSPARC rows, RELION HCN1, Celeris rows

From this window on, one run per row (n = 1), except the heterogeneity seeds. The repeated rows of windows 1-2 give
the run-to-run spread a single run carries: 1-2 % for most Celeris rows (31.3 / 31.7 / 32.0 s, 105.0 / 105.4 / 105.0
s), but 25.4-37.9 s on the 2D row v3 (its first repeat after the warm-up); RELION β-gal 342.2-387.1 s over 9 runs (13 %)
and T20S 1,284.8-1,324.8 s over 4 runs (3 %); cryoSPARC within 1-2 % on most rows but CB1 NU 302.9-364.6 s (20 %), HCN1
homogeneous 203.0-226.8 s (12 %) and T20S ab initio 380-1,029 s. Same card, gate and tag as window 2; every run below
kept the rule.

Heterogeneity (record heterogeneity-2026-11 for the cases and arms; Celeris defaults of the tag, which include the
new HeteroRefine default; cryoSPARC v5.0.6 defaults; RELION 5.0.1 Class3D with its GUI defaults, alignment on one GPU,
without alignment on 6 CPU threads). Job seconds, median of 3 seeds (runs), except RELION on the EMPIAR-10076 subset
(one seed):

| Case | Celeris Class3D | cryoSPARC 3D Classification | RELION Class3D, no alignment | Celeris HeteroRefine | cryoSPARC Heterogeneous Refinement | RELION Class3D, alignment |
|---|--:|--:|--:|--:|--:|--:|
| m1 (40,000, K 2) | 29.2 (30.5 / 28.3 / 29.2) | 42.9 (43.0 / 42.3 / 42.9) | 168.3 (167.6 / 168.3 / 168.4) | 67.4 (69.3 / 66.5 / 67.4) | 347.9 (246.1 / 349.5 / 347.9) | 947.8 (967.1 / 936.6 / 947.8) |
| EMPIAR-10076 subset (80,509, K 5) | 143.1 (144.7 / 142.4 / 143.1) | 83.7 (84.3 / 83.0 / 83.7) | 789.3 (n = 1) | 300.7 (302.5 / 298.1 / 300.7) | 575.8 (575.8 / 750.6 / 566.8) | 2,325.9 (n = 1) |

cryoSPARC rows (once each; window 1 gives the medians of the others):

| Row | Idle s | Recorded s |
|---|--:|--:|
| REF-5-NU, β-gal 153k NU D2 | 1,608.4 | 1,456.4 |
| REF-5, β-gal 153k homogeneous D2 | 392.5 | 373.8 |
| MC-1, T20S 20 movies: patch motion + patch CTF | 180.5 + 50.0 = 230.5 | 181.3 + 54.1 = 235.4 |
| ab initio C1, one class: β-gal 4,452 / T20S 10,113 / HCN1 39,352 | 202.7 / 244.5 / 212.8 | - |

The cryoSPARC ab initio row starts from the particles; the Celeris InitialModel rows below start from a Class2D
(Class2D + InitialModel: β-gal 32.3 + 87.7 = 120.0 s, T20S 135.1 + 149.7 = 284.8 s, HCN1 103.8 + 135.5 = 239.3 s).
Celeris InitialModel from the particles was timed on β-gal only (76.0 s, D2; the RELION comparison row), and the
Celeris maps use the published symmetry, cryoSPARC's C1: the rows are not like for like.

RELION Refine3D on HCN1 39,352 (same particles and half split as Celeris, one run): 2,464.2 s, against Celeris 106.1 s
(window 2; ratio 23.2).

Celeris rows at the tag (once each; job seconds; the published pre-mask-fix value in brackets):

| Row | s | Resolution |
|---|--:|---|
| β-gal 4,452 Refine3D High resolution | 52.8 (52.7) | 2.98 Å |
| T20S Refine3D High resolution | 101.6 (100.0) | 2.96 Å |
| HCN1 39,352 Refine3D Membrane or flexible | 224.8 (220.6) | 3.70 Å |
| CB1-Gi 90,992 Membrane or flexible / defaults | 386.1 (378.7) / 201.6 (190.9) | 3.59 / 3.75 Å |
| β-gal 153,345 Refine3D defaults, large_set auto / off | 415.8 (406.7) / 456.2 (449.8) | 2.67 / 2.67 Å |
| Table refine defaults: β-gal / T20S / HCN1 | 39.4 (44.5) / 74.7 (67.5) / 113.1 (108.1) | 3.06 / 2.96 / 3.78 Å |
| Class2D (the table's K): β-gal / T20S / HCN1 | 32.3 / 135.1 / 103.8 | - |
| InitialModel from that Class2D: β-gal / T20S / HCN1 | 87.7 (87.6) / 149.7 (153.2) / 135.5 (136.9) | 5.79 / 5.83 / 5.94 Å |
| RELION comparison: HCN1 8,000 Refine3D / β-gal InitialModel / β-gal Class2D | 44.4 (43.3) / 76.0 (83.5) / 32.8 (26.2) | 4.56 / 5.79 Å / - |

## 7. One-machine chain on the RTX 5090 workstation (2026-11-28 / 29)

Record speed-controlled (E2E-4), tag bench-2026-11-27, the movies evicted from the page cache before each run, the
idle gate with the desktop session's GPU programs not counted. The chain, two valid runs: summed job time 285.9 /
284.7 s, summed wall 301.8 / 301.5 s, first map 180.0 / 185.7 s, final map 2.92 Å (published 281 / 300 / 180 s). A
third chain and its retry broke the rule (another program's CPU: test jobs). The matched-particle Refine3D: 19.6-35.2 s
over three runs that kept the idle rule; particle load 0.9-8.9 s (26.2 s / load 2.2 s and 19.6 s / 0.9 s on 11-28;
35.2 s / 8.9 s on 11-29, after another program's job on the card); 2.90 Å each (published 18.6 s). For a job of this
length the cache state at its start is a large share of the time.

## 8. Window 4 (2026-11-29 19:55 - 11-30 02:31): e2e run, InitialModel speed-up A/B

e2e (tag bench-2026-11-27, the 2026-11-19 "run 2 again" configuration, n = 1): 482.5 s job time, 553.6 s wall, final map
2.99 Å (2026-11-19, nine runs: median 482.9 / 531.9 s, 2.95-2.99 Å).

InitialModel speed-up A/B (scripts/gpu_scaling_bench.py series on the RTX PRO 4000 with its own idle gate; base
69eb2d53, head 9ac7c59a "cache-free sizing only in global_search"; one warm-up pass per arm, then 3 passes alternating;
all 24 runs clean). Job seconds:

| Job | Base | Head | Resolution | Peak reserved GPU memory |
|---|---|---|---|---|
| class2d_B | 30.2 / 29.1 / 29.1 | 29.0 / 26.3 / 25.8 | - | 2.41 / 2.41 GiB |
| initmodel_B | 84.5 / 83.5 / 83.7 | 85.2 / 84.2 / 84.9 | 5.79 / 5.79 Å | 7.59 / 9.51 GiB |
| refine_C | 423.6 / 415.7 / 417.6 | 417.7 / 415.8 / 418.4 | 2.67 / 2.67 Å | 10.91 / 11.13 GiB |

refine_C map-model FSC to 6CVM (csbench_score --dock-once, 3.2-2.6 Å band mean, model mask / common mask): 0.6139 /
0.5791 in both arms. The
head is not faster on this card. A diagnostic profile (not a timing) shows the change does what it says: the cache
releases drop from 312 calls / 7.6 s to 25 / 0.2 s per InitialModel. The idle time does not move, most likely because a
release there mostly waits for GPU work already queued (paid either way when the run is GPU-bound; not measured
separately), while the cached blocks now counted as free give global_search larger chunks: more reserved memory, no
time saved. The commit's
expected gain (an RTX A5000 at 103 vs 125 s) came from diagnostic runs, not the idle protocol.

## 9. Pending

None for windows 1-4. Dropped: the step-chain A/B and RELION T20S repeat 3 (the one-run rule of 11-28). The A/B on
the RTX PRO 6000 is section 10.

## 10. InitialModel speed-up A/B on the RTX PRO 6000 (2026-11-30 06:07 - 10:50)

9ac7c59a (global_search sized with PyTorch's cached blocks counted as free, second attempt after a release on out of
memory) against its parent 69eb2d53. RTX PRO 6000 Blackwell Max-Q (96 GB), scripts/gpu_scaling_bench.py series --gate
--index 1, the same harness copy in both trees; gate relaxed to: no other process on this card for 5 min before and
during the run (other cards in use by other work), the 1-min load recorded per run. One warm-up per arm, 3 passes
alternating base / head (class2d_B, initmodel_B, refine_C), then class2d_B alone in the order head, base, base, head.
No run had another process on the card. Both arms read the same stack files.

InitialModel D2, 4,452 particles (s; "after load" = job time minus its start to the end of the particle load):

| Pair | Total base / head | Start to load end | After load base / head | Change | 1-min load mean base / head |
|---|---|---|---|---|---|
| 1 | 47.7 / 49.8 | 2 / 14 | 45.7 / 35.8 | -22 % | 6.1 / 3.3 |
| 2 | 49.0 / 50.0 | 1 / 12 | 48.0 / 38.0 | -21 % | 5.0 / 6.8 |
| 3 | 55.4 / 38.7 | 3 / 1 | 52.4 / 37.7 | -28 % | 11.9 / 8.7 |

- In pairs 1 and 2 the head runs spent 12-14 s before the particle load ended (stacks read at 114 MB/s against 492
  MB/s; the code up to there is the same in both commits; other cards ran other users' jobs): the total job times of
  these pairs are not comparable. After the load the head is faster in every pair; the SGD stage alone (round 1 to the
  final map) 38.6 / 39.5 / 38.0 s base against 28.5 / 29.3 / 28.4 s head.
- Confirmation of the totals (InitialModel alone, 3 pairs in the orders base-head, head-base, base-head): one base run,
  44.5 s (load 1-min mean 6.7, 2 s to load end); stopped at 10:50 - the card was taken by other jobs from 09:46 on.
  Totals with a fast load (<= 3 s to load end): base 47.7 / 49.0 / 44.5 s, head 38.7 s (n = 1).
- Same map in both arms (5.79 A). PyTorch peak reserved 11.22 -> 13.16 GiB.
- Refine3D (refine_C) base 210.6 / 234.7 / 219.6 s, head 221.5 / 285.7 / 252.3 s at 1-min load means 5.8 / 7.3 /
  16.3 against 7.4 / 33.2 / 15.3 (head pass 2 load peak 109): not comparable; 2.67 A in all.
- Class2D: passes 1-2 (load 4.9-5.0 / 2.7-4.3) base 20.4 / 20.0 s, head 19.4 / 20.5 s; order check head, base, base,
  head 17.1 / 26.6 / 26.7 / 22.3 s at 1-min load 4.1 / 10.8 / 8.5 / 9.9 (time follows the load, not the arm). The ~10
  % class2d_B gap of the RTX PRO 4000 A/B (section 8) is not reproduced; Class2D does not call global_search.
- RTX PRO 4000 (section 8) after the load: base 82.6 / 81.6 / 81.7 s, head 83.4 / 82.2 / 83.0 s (+1 %).

Verdict: 9ac7c59a kept. InitialModel -21 to -28 % after the particle load on the 96 GB card, no change on the 24 GB
card, +1.9 GiB reserved.

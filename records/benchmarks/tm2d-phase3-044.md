# M29 Phase 3 at gate58 (b3a7e33d5): the cascade with the low-rank and with the exact sieve on 30 lamella images (EMPIAR-11544)

Rerun of record tm2d-audit's Phase 3 comparison (low-rank against exact sieve over the whole cascade) and of its
section 6 analyses (where the cascade loses the particles of the exhaustive set; recall by depth tercile) at the 0.4.4
release code: gate58 (b3a7e33d5 = c569a561f + TemplateMatch near_misses off and EXPECT_SCALED_SHARE 0.75). No micrograph
of any arm ran the near-miss step (no 'near' stage time in the run logs). Data file: records/data/tm2d-phase3-044.json (no paths).

- Code: commit b3a7e33d57ca85359c32adf0f5e515d2a9a6d32e (gate58, accepted release code), clean detached checkout made
  by the cluster's code.sh; scripts/tm2d_audit.py of that commit.
- Hardware: one node of the GPU cluster (LSF job 97364, job name agent:m29p3; 2026-12-27 20:01-22:07), two NVIDIA RTX 4500 Ada (24 GB)
  in shared mode, one arm per GPU at a time; 8 CPU slots. Times are not reported from this run (shared node).
- Date: 2026-12-27.
- Data: record tm2d-audit-044's meta.json (the same 30 micrographs, image order, CTF table, 6Q8Y 60S template
  j003_map.mrc at 1.06 A/px, settings_audit diameter 341.7 A, mode fast), the deposited peaks mip_peaks.npz (10,082
  peaks >= 7.85) and the 30 truth_<stem>.npz of the exhaustive statistic at the deposited peaks (10,070 entries, 9,604
  at or above the threshold = the exhaustive set; md5 equal to the files of record tm2d-audit-044's eval_real_truth).
- Arms: low-rank sieve = TemplateMatchSettings defaults of the commit (sieve_energy 0.98); exact sieve = `--set
  sieve_energy=0` (every sieve template by FFT, search_full). Each on the 30 images and on their phase-randomised
  copies with seeds 0, 1 and 2 (the same seeds per image as tm2d-audit-044).
- Scoring (CPU): `tm2d_audit.py eval --mip --radius 20 --truth` (one to one within 20 A), `tm2d_audit.py nulls`,
  `stage_loss.py` (each missed peak of the exhaustive set assigned to the first stage with no site within 20 A of it:
  sieve, screen, middle-stage threshold; then refined below the threshold / removed by the deduplication / taken by
  another peak's match - the classification of the section 6 analysis loss.py), `eval30.py` (recall by depth tercile:
  each deposited peak's depth = the exhaustive statistic's refined defocus offset there, about the plane fitted to the
  image's exhaustive detections; terciles of all 10,070 entries; any pick within 20 A - the section 6 script, copied
  verbatim), `compare.py` (the two arms' picks matched one to one within 20 A). Scripts:
  <paper campaign>/bundles/amc/M29P3/.
- Validation of the analysis scripts: on the cluster's earlier 30-image run of the audit (tmrun.py tag f30, exact
  sieve, code of 2026-11-01), eval30.py gives 0.900 / 0.944 / 0.928 of the deposited peaks and 0.953 / 0.978 / 0.973
  of the exhaustive set by depth (edges -156 / +156 A), and stage_loss.py 308 missed: 0 sieve, 0 screen, 242 middle,
  44 below, 22 removed (middle-stage losses' z median 8.65) - the numbers record tm2d-audit section 6 quotes for its
  run (305: 236 / 46 / 23; 0.900 / 0.945 / 0.928), within the difference of the two runs.

## Results

| | exact sieve (sieve_energy 0) | low-rank sieve (default, 0.98) |
| :-- | --: | --: |
| Picks, 30 images | 10,790 | 10,773 |
| Recall of the 10,082 deposited peaks (one to one, 20 A) | 0.9238 (9,314) | 0.9233 (9,309) |
| Recall of the exhaustive set (9,604) | 0.9589 (9,209) | 0.9584 (9,204) |
| Phase-randomised images, picks at the threshold (seeds 0 / 1 / 2) | 14 / 15 / 14; mean 14.3 (0.48 per image) | 13 / 15 / 14; mean 14.0 (0.47 per image) |
| Missed peaks of the exhaustive set | 395 | 400 |
| lost at the sieve (A) / screen (B0) / middle-stage threshold (B) | 0 / 0 / 230 | 0 / 2 / 224 |
| scored below z* after refinement / removed as duplicates / taken by another peak's match | 135 / 30 / 0 | 145 / 29 / 0 |
| z median (exhaustive statistic) of the peaks lost at B / below / removed | 8.68 / 8.03 / 9.57 | 8.65 / 8.03 / 9.59 |
| Recall of the deposited peaks by depth tercile (10,070 with an entry; edges -156 / +156 A), any pick within 20 A | 0.900 / 0.943 / 0.931 (edges [-156.0, 156.0]) | 0.898 / 0.943 / 0.931 (edges [-156.0, 156.0]) |
| Recall of the exhaustive set by depth tercile | 0.941 / 0.970 / 0.965 | 0.938 / 0.971 / 0.965 |
| Time per image, median (shared node, not a timing) | 72.1 s | 50.150000000000006 s |

The two arms' picks, matched one to one within 20 A: 10,699 common (99.2 % of the exact sieve's 10,790, 99.3 % of the low-rank sieve's 10,773); 90.4 % of the common picks at the same position; their final z differs by less than 0.001 for all but 3 (1 by 0.01 or more; largest 0.22), median difference 0.

Near-miss step (stage time 'near' in the run logs): 0 micrograph runs of the 8 arms ([]).

First run of this job at 44a067e5b (cluster job 97324, the same two-card protocol; superseded because images 140 and 144 ran the near-miss step there in every arm, which gate58 turns off): exact / low-rank picks 10,793 / 10,776, common 10,703, recall 0.9239 / 0.9235, nulls [14, 16, 14] / [13, 15, 14], exact-sieve losses 394 = 0 / 0 / 230 / 135 / 29, depth 0.900 / 0.943 / 0.931.

Against record tm2d-audit (Phase 3: both arms 10,751 picks, 99.1 % the same, recall 0.9231 / 0.9232, nulls 9 / 10 on one
seed; section 6: 305 missed = 0 / 0 / 236 / 46 / 23, depth 0.900 / 0.945 / 0.928): at the release code the cascade misses
more peaks of the exhaustive set (395 with the exact sieve against 305), mostly peaks that the refinement scores below
the threshold (135 against 46; their exhaustive z median 8.03, within 0.31 of z* = 7.724); the recall of the deposited
peaks and the depth profile are unchanged; the z of common picks agrees to the third decimal for all but 3 picks
rather than being identical; the exact sieve made 17 more picks than the low-rank sieve (the earlier record: equal
counts).

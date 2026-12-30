# Subtomogram averaging from movies on a set without gold, and the per-particle refinement against M

This page holds the two measurements that the release notes cite for the known issue "Subtomogram averaging end to end
from movies": the whole Celeris chain from movies on EMPIAR-10499 against the deposited M map (case B of a
pre-registered comparison; its case A, the RELION 5 tutorial data, is in records/benchmarks/sta-hiv-gap.md), and the
per-particle refinement alone against M on EMPIAR-11983 with the same particles and starting poses. The full records
are kept with the project's internal records.

## 1. EMPIAR-10499, movies to map (pre-registered; verdict "behind")

Data: 65 tilt series of chloramphenicol-treated *M. pneumoniae* cells, 70S ribosome, 1.7005 Å/px, 12-frame TIFF movies,
3.25 e/Å² per tilt, ±60° in 3° steps, no gold. No Celeris subtomogram average had been made on it before (held out).
Published: M 3.5 Å, 17,890 of 24,202 picks, C1, EMD-11650 (Tegunov et al. 2021, 10.1038/s41592-020-01054-7); "Warp and
RELION alone" 10 Å (same paper). Independent model: PDB 8P7X (EMD-17132, 3.0 Å; Xue et al. 2024,
10.1038/s41594-024-01441-0), not built into any map scored here.

Celeris arm C-def (two replicates): TomoImport (mdoc, TIFF movies, the deposited gain, `dose_per_tilt` 3.25) ->
TomoMotionCtf -> TomoAlign -> TomoReconstruct (preset *For looking and picking*) -> TomoPick template matching with
EMD-10683 (Cm-treated *M. pneumoniae* 70S, 6.5 Å, O'Reilly et al. 2020, 10.1126/science.abb3758: other data than
EMPIAR-10499), settings default -> the built-in workflow *Picks to a refined map* (`sym` C1, `diameter_a` 280). No other
setting had to be supplied. RELION was not run on this case.

Scoring, one scorer for every map: all maps on a 1.7005 Å grid, box 190 (Nyquist 3.40 Å for every map); frame = the
half maps of EMD-11650 Fourier-cropped to 1.7005 Å and mirrored (8P7X docks into EMD-11650 only as its mirror); one
mask (the frame's average low-passed to 15 Å, binarised at the level enclosing 2.96e6 Å³, extended 3 px, soft edge 6
px); 8P7X docked once into the frame. Primary metric: map-model mean FSC 6-4.5 Å; secondary: corrected half-map FSC
0.143 in the common mask. Reading rule: behind when the gap exceeds max(2 x the replicates' spread, 0.005).

| Map | Particles | Job (Å) | Scorer FSC 0.143, interpolated / shell (Å) | Map-model FSC 0.5 (Å) | Map-model mean FSC 8-6 / 6-4.5 / 4.5-3.5 | relion_postprocess (Å) | Local resolution median (p10-p90) |
|---|---|---|---|---|---|---|---|
| EMD-11650 (M, deposited) | 17,890 | 3.5 (paper) | 3.501 / 3.512 | 3.674 | 0.789 / 0.746 / 0.583 | 3.512 | 4.03 (3.42-5.73) |
| C-def s0 | 18,255 of 22,834 (25,898 template picks) | 5.36 | 5.322 / 5.385 | 5.838 | 0.625 / 0.355 / 0.068 | 5.385 | 6.09 (5.03-7.79) |
| C-def s1 | 18,258 of 22,836 (25,895 template picks) | 5.36 | 5.348 / 5.385 | 5.882 | 0.614 / 0.346 / 0.062 | 5.385 | 6.03 (5.06-7.70) |

Reading: C-def 0.350 (spread 0.009) against EMD-11650 0.746 in the primary band: **behind**; secondary 5.335 Å against
3.501 Å: **behind**. Ahead of the published "Warp and RELION alone" 10 Å, descriptively only (that map is not deposited).

Per step (both replicates nearly identical):
- TomoMotionCtf: CTF fit median 8.15 Å (2,210 of 2,665 tilts used for the per-series fit); drift median 4.4 Å.
- TomoAlign (no gold): mean residual 5.5 Å, 8,097 landmarks, 42 tilts rejected, all 65 series aligned.
- TomoPick (EMD-10683 template): 25,898 / 25,895 picks of 27,930 candidates; TomoExtract drops 3,062 near the edges.
- Refinements (job, own masks): bin 6 20.41 Å (its Nyquist), bin 2 10.6 / 10.4 Å, bin 1 after the first CtfRefine +
  Polish 9.33 Å, final after the second cycle 5.36 Å.
- TomoCtfRefine fits 574-652 of 2,665 tilts (the rest not confirmed by its held-out test or outside the fit); TomoPolish
  shifts 1,040 tilts, of which 900-933 are not confirmed by the half-set test. Nothing in the chain reaches the
  4.5-3.5 Å band (map-model FSC 0.06-0.07 there).

Times on one RTX PRO 4000 Blackwell: 50,576 s (s0; TomoAlign 10,788 s, final refinement 7,523 s, TomoPick 6,930 s);
s1 67,530 s on a GPU shared with other jobs.

### Section 1 at the release code (0.4.4; records/data/sta-movies-to-map-caseb-044.json, -044-r1.json and -044-r3.json)

Three replicates of arm C-def run from the movies with the same workflow and settings as above. Replicate r2 ran at
1cfcef747 (an accepted commit for this chain: it has no Class2D or RefineModel step) on the cluster (one RTX 4500 Ada, sum of
job times 31,905 s); replicates r1 and r3 ran at 44a067e5b, one after the other, on the same RTX A6000 (48 GB; wall
29,131 and 29,596 s, peak resident memory 38.4 and 38.8 GB). All final maps were scored with the scorer above at
44a067e5b (r2 in cluster job 97315, r1 and r3 on their own machine; the frame, mask and docked model files are identical).
r2 differs from r1 and r3 in code commit as well as in run, so the range of the three contains both.

| Map | Particles | Job (Å) | Scorer FSC 0.143, interpolated / shell (Å) | Map-model FSC 0.5 (Å) | Map-model mean FSC 8-6 / 6-4.5 / 4.5-3.5 |
|---|---|---|---|---|---|
| EMD-11650 (M, deposited) | 17,890 | 3.5 (paper) | 3.501 / 3.512 | 3.674 | 0.789 / 0.746 / 0.583 |
| C-def r1 (44a067e5b) | 18,218 of 22,784 (25,838 template picks) | 4.70 | 4.584 / 4.616 | 4.93 | 0.695 / 0.535 / 0.227 |
| C-def r3 (44a067e5b) | 18,218 of 22,784 (25,838 template picks) | 4.59 | 4.548 / 4.551 | 4.90 | 0.697 / 0.541 / 0.235 |
| C-def r2 (1cfcef747) | 18,196 of 22,755 (25,776 template picks) | 5.01 | 4.732 / 4.751 | 5.20 | 0.658 / 0.484 / 0.188 |

Reading: C-def 0.520 (mean of three; range 0.058, r1 and r3 alone 0.006) against EMD-11650 0.746 in the primary band:
**behind** (gap 0.23, more than twice the range); secondary 4.548-4.732 Å against 3.501 Å: **behind**.

Old -> new for the numbers quoted from section 1: scorer FSC 0.143 5.322-5.348 / 5.385 Å -> 4.548-4.732 /
4.551-4.751 Å; map-model mean FSC 6-4.5 Å 0.350 (C-def mean) -> 0.520 (0.484-0.541); 4.5-3.5 Å 0.06-0.07 ->
0.19-0.23 (the chain now reaches that band); verdict behind -> behind.

Per step, r1: TomoMotionCtf CTF fit median 8.15 Å, 2,210 of 2,665 tilts, drift 4.4 Å; TomoAlign mean residual 5.97 Å,
8,157 landmarks, 42 tilts rejected, 65 series aligned; TomoPick 25,838 picks of 27,967 candidates, TomoExtract drops
3,054; refinements bin 6 20.41 Å, bin 2 10.36 Å, bin 1 after the first CtfRefine + Polish 6.80 Å, final 4.70 Å (4,566
particles removed by the low-fit rule). TomoCtfRefine fits 585 (first cycle) and 855 (second cycle) of 2,665 tilts;
TomoPolish shifts 1,040 tilts in each cycle, 916 / 939 of them not confirmed by the half-set test.

Per step, r3: identical to r1 up to TomoExtract (the same template picks: 25,838 of 27,967 candidates, 3,054 dropped;
TomoAlign mean residual 5.97 Å, 8,157 landmarks, 42 tilts rejected); refinements bin 6 20.41 Å, bin 2 10.36 Å, bin 1
after the first CtfRefine + Polish 6.80 Å, final 4.59 Å (4,566 particles removed by the low-fit rule). TomoCtfRefine
fits 594 (first cycle) and 867 (second cycle) of 2,665 tilts; TomoPolish shifts 1,040 tilts in each cycle, 912 / 940 of
them not confirmed by the half-set test.

Per step, r2: TomoMotionCtf unchanged (CTF fit median 8.15 Å, 2,210 of 2,665 tilts, drift 4.4 Å); TomoAlign mean
residual 6.18 Å, 8,873 landmarks, 41 tilts rejected, 65 series aligned; TomoPick 25,776 picks of 27,913 candidates,
TomoExtract drops 3,020; refinements bin 6 20.41 Å, bin 2 10.36 Å, bin 1 after the first CtfRefine + Polish 6.95 Å,
final 5.01 Å (4,559 particles removed by the low-fit rule). TomoCtfRefine fits 574-652 -> 546 (first cycle) and 852
(second cycle) of 2,665 tilts; TomoPolish shifts 1,040 tilts in each cycle, 934 / 952 of them not confirmed by the
half-set test (was 900-933).

## 2. EMPIAR-11983, the per-particle refinement against M (same particles and starts)

Question: with the same particles, poses and tilt-series alignments, does the Celeris per-particle chain (TomoCtfRefine
-> TomoPolish with per-particle motion, the default -> TomoExtract -> TomoRefine3D) give a map as good as M's? Each step
ran with the settings of the earlier per-particle chain of this project (jobs 297-300; the refinement: `res_start_a` 8 Å,
10 iterations, C1, automatic mask, both half sets started from the start refinement's map), not at the defaults.

Starts: two Celeris refinements of 12,703 / 12,702 particles at bin 2 (2.736 Å/px), one from an AreTomo2 alignment
(start 355), one from Celeris's own (start 353). M: Warp 2.0.0dev34 with MTools / MCore, the same particles, poses and
alignments (exported in IMOD .xf convention; checked on 200 particles), species from the start's half maps and mask;
four MCore rounds: (1) image warp 6 x 4, particle poses, exhaustive defocus; (2) the same without the exhaustive
search; (3) + stage angles; (4) + magnification, Cs, defocus and 3rd-order Zernike terms. Every map scored in one mask,
half maps as each program wrote them; map-model FSC against PDB 7K00 (docked).

| Map | Start | FSC 0.143, corrected (Å) | FSC 0.143, RELION-style (Å) | Band FSC 12-8 Å | Band FSC 8-6 Å | Map-model FSC 0.5 (Å) | Map-model band 12-8 / 8-6 | GPU hours |
|---|---|---|---|---|---|---|---|---|
| start | 355 | 7.47 | 7.46 | 0.451 | 0.107 | 9.53 | 0.520 / 0.223 | - |
| M, round 4 | 355 | 5.553 | 5.553 | 0.754 | 0.432 | 9.18 | 0.557 / 0.342 | 5.39 (4 RTX A5000) |
| Celeris | 355 | 5.591 | 5.591 | 0.771 | 0.443 | 8.05 | 0.601 / 0.388 | 2.70 (4 RTX 2080 Ti class) |
| start | 353 | 6.84 | 6.84 | 0.470 | 0.127 | 9.34 | 0.534 / 0.231 | - |
| M, round 4 | 353 | 5.543 | 5.542 | 0.770 | 0.454 | 9.25 | 0.555 / 0.342 | 5.55 (4 RTX A5000) |
| Celeris | 353 | 5.579 | 5.579 | 0.783 | 0.460 | 8.05 | 0.600 / 0.390 | 2.88 (4 RTX 2080 Ti class) |

Reading: M's half maps cross 0.143 0.04 Å finer than Celeris's from both starts, under half a shell (about 0.09 Å at
5.55 Å in this box): a tie. Celeris's half maps correlate more below 6 Å (band FSC 12-8 +0.017 / +0.013, 8-6 +0.011 /
+0.006), and against the model Celeris is ahead (map-model FSC 0.5 8.05 Å against 9.18 / 9.25 Å). Per-series
magnification, which M fits in its round 4, is not in the Celeris chain.

### Section 2 at the release code (0.4.4; records/data/sta-movies-to-map-row98-044.json)

The Celeris arm rerun at 44a067e5b from the same starts (355 / 353, 12,703 / 12,702 particles) with the settings of
the earlier chain (TomoCtfRefine's `dose_bfactor_model` "tilt", which the release code refuses, left at its default),
on the cluster (LSF 97164, one RTX 4500 Ada on a shared node); the M round-4 maps scored again beside them with the same
scorer.

| Map | Start | FSC 0.143, corrected (Å) | FSC 0.143, RELION-style (Å) | Band FSC 12-8 Å | Band FSC 8-6 Å | Map-model FSC 0.5 (Å) | Map-model band 12-8 / 8-6 | GPU hours |
|---|---|---|---|---|---|---|---|---|
| M, round 4 | 355 | 5.553 | 5.553 | 0.754 | 0.432 | 9.18 | 0.557 / 0.342 | 5.39 (4 RTX A5000) |
| Celeris | 355 | 5.594 | 5.594 | 0.770 | 0.443 | 8.05 | 0.601 / 0.387 | 0.72 (1 RTX 4500 Ada) |
| M, round 4 | 353 | 5.543 | 5.542 | 0.770 | 0.454 | 9.25 | 0.555 / 0.342 | 5.55 (4 RTX A5000) |
| Celeris | 353 | 5.585 | 5.585 | 0.782 | 0.460 | 8.04 | 0.600 / 0.390 | 0.74 (1 RTX 4500 Ada) |

Old -> new (Celeris): FSC 0.143 5.591 / 5.579 -> 5.594 / 5.585 Å; map-model FSC 0.5 8.05 / 8.05 -> 8.05 / 8.04 Å;
map-model mean FSC 12-8 Å 0.601 / 0.600 -> 0.601 / 0.600; band FSC 12-8 0.771 / 0.783 -> 0.770 / 0.782, 8-6 0.443 /
0.460 -> 0.443 / 0.460; GPU hours 2.70 / 2.88 (4 RTX 2080 Ti class) -> 0.72 / 0.74 (one RTX 4500 Ada; chain wall
2,583 / 2,682 s). M's numbers are unchanged. The reading (a tie at FSC 0.143, Celeris ahead against the model) holds.

### Section 2 with each half set started from its own half map (records/data/sta-11983-halfstart-044.json)

The refinements above start both half sets from the start refinement's merged map low-passed to 8 Å, which is within
1.5 x of the 5.59 Å they report: a start the two halves share can raise their FSC. The two refinements were run again
with `half_start` on (each half set from its own half map of start 355 / 353, the maps M built its species from) and
every other setting of the published refinements 373 / 377, on the same stacks (the release-code rerun's extractions
372 / 376, used as they are), at 44a067e5b (torch 2.12.0+cu130), on the cluster (jobs 98263 / 98264, one RTX 4500 Ada
each on a shared node; 564 / 561 s per refinement). `half_start`'s check found 12,703 of 12,703 and 12,702 of 12,702
particles in the start's poses, none in the other half set. Scored by the same scorer in one pass with the published
refinements, which it reproduces (5.594 / 5.585 Å).

| Map | Start | FSC 0.143, corrected (Å) | FSC 0.143, RELION-style (Å) | Band FSC 12-8 Å | Band FSC 8-6 Å | Map-model FSC 0.5 (Å) | Map-model band 12-8 / 8-6 |
|---|---|---|---|---|---|---|---|
| Celeris, both halves from the start's map (published) | 355 | 5.594 | 5.594 | 0.770 | 0.443 | 8.05 | 0.601 / 0.387 |
| Celeris, each half from its own half map | 355 | 5.597 | 5.597 | 0.761 | 0.434 | 8.05 | 0.601 / 0.387 |
| M, round 4 | 355 | 5.553 | 5.553 | 0.754 | 0.432 | 9.18 | 0.557 / 0.342 |
| Celeris, both halves from the start's map (published) | 353 | 5.585 | 5.585 | 0.782 | 0.460 | 8.04 | 0.600 / 0.390 |
| Celeris, each half from its own half map | 353 | 5.589 | 5.589 | 0.776 | 0.454 | 8.05 | 0.600 / 0.390 |
| M, round 4 | 353 | 5.543 | 5.542 | 0.770 | 0.454 | 9.25 | 0.555 / 0.342 |

Reading: with each half set from its own half map the half-map bands are lower by 0.006-0.010 (12-8 Å 0.7702 ->
0.7614 and 0.7821 -> 0.7758; 8-6 Å 0.4433 -> 0.4335 and 0.4596 -> 0.4541) and the map against the model is effectively unchanged
(map-model FSC 0.5 8.052 -> 8.054 and 8.042 -> 8.051 Å; bands equal to the third decimal). The shared start raised the
half-map agreement slightly; the map against the model did not measurably change. The crossings move by 0.003 / 0.004 Å
(5.597 / 5.589 Å); every map here crosses close to the 5.47 Å Nyquist (about 1.02 x). Against M the reading holds: FSC 0.143 within half a shell
(5.60 / 5.59 against 5.55 / 5.54 Å), half-map bands equal or higher by at most 0.007 (12-8 Å +0.007 / +0.006, 8-6 Å
+0.002 / 0.000 at three decimals), and Celeris ahead against the model (8.05 / 8.05 against 9.18 / 9.25 Å). The starts 355 / 353 were
themselves refined from one map at 8 Å (7.47 / 6.84 Å), so their half maps, the starting point of both programs here,
share that start.

Addendum (scale of a start of two half maps): the two `half_start` refinements above scaled both half maps by one
factor fitted from half 1's map on particles of both half sets, so half 2's images reached half 1's start. Run again
with each half map scaled on its own half set (records/benchmarks/half-start-scale.md section 5,
records/data/sta-11983-halfstart-fix.json; same stacks, settings, scorer and card type), the crossings are unchanged
(5.597 / 5.589 Å), no half-map band moves by more than 0.0006 and the map-model FSC 0.5 by 0.002 Å (8.052 / 8.049 Å):
the numbers in the table above stand.

## Conclusion for the known issue

On the same particles and starting poses the Celeris per-particle refinement ties M (section 2); from movies on
EMPIAR-10499 the whole chain reaches 4.55-4.73 Å at the release code (three replicates; section 1) against M's 3.5 Å. They use
different data sets; together they place the gap upstream of the per-particle refinement (on EMPIAR-10499 the CTF and
image-shift fits confirm few tilts), which has not been tested on EMPIAR-10499 itself.

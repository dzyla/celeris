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

## 2. EMPIAR-11983, the per-particle refinement against M (same particles and starts)

Question: with the same particles, poses and tilt-series alignments, does the Celeris per-particle chain (TomoCtfRefine
-> TomoPolish with per-particle motion, the default -> TomoExtract -> TomoRefine3D, defaults) give a map as good as M's?

Starts: two Celeris refinements of 12,703 / 12,702 particles at bin 2 (2.736 Å/px), one from an AreTomo2 alignment
(start 355), one from Celeris's own (start 353). M: Warp 2.0.0dev34 with MTools / MCore, the same particles, poses and
alignments (exported in IMOD .xf convention; checked on 200 particles), species from the start's half maps and mask;
four MCore rounds: (1) image warp 6 x 4, particle poses, exhaustive defocus; (2) the same without the exhaustive
search; (3) + stage angles; (4) + magnification, Cs, defocus and 3rd-order Zernike terms. Every map scored in one mask,
half maps as each program wrote them; map-model FSC against PDB 7K00 (docked).

| Map | Start | FSC 0.143, corrected (Å) | FSC 0.143, phase randomisation only (Å) | Band FSC 12-8 Å | Band FSC 8-6 Å | Map-model FSC 0.5 (Å) | Map-model band 12-8 / 8-6 | GPU hours |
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

## Conclusion for the known issue

On the same particles and starting poses the Celeris per-particle refinement ties M (section 2); from movies on
EMPIAR-10499 the whole chain stops at 5.3-5.4 Å against M's deposited 3.5 Å (section 1). The two measurements use
different data sets; together they place the gap upstream of the per-particle refinement (on EMPIAR-10499 the CTF and
image-shift fits confirm few tilts), which has not been tested on EMPIAR-10499 itself.

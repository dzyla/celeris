# Movie motion correction and per-micrograph CTF against cryoSPARC, RELION 5 and CTFFIND (EMPIAR-10025, EMPIAR-10204)

This page holds the measurements behind two rows of the capability chart, "Motion correction (local, dose-weighted)"
and "CTF estimation". It collects the values itself (no data file): the comparison of Celeris MotionCtf with
cryoSPARC on EMPIAR-10025 (sections 1-3), the β-galactosidase chain from movies against RELION 5 (section 4) and a
per-micrograph CTF comparison with CTFFIND 4 / 5 on EMPIAR-10204 (section 5). Every data set is public.

Code: `celeris/preprocess.py` (motion correction, dose weighting, CTF), `celeris/plots_preprocess.py` (control
figures). Scripts: `scripts/preprocess_eval.py` (sections 1-2), `scripts/extract_eval.py` and
`scripts/abinitio_truth.py` (section 2), `scripts/spa_ctf_bench.py` (section 5).

## Methods measured

- Whole-frame (rigid) motion correction: gain (orientation chosen by the flattest frame sum), hot pixels, Fourier
  binning of super-resolution frames, each frame aligned to the sum of the others on a ~4 Å copy, dose weighting
  (Grant & Grigorieff 2015). Commit 056174211.
- Local (patch) motion, the default since commit b37021d9b: 5 x 5 patches of the globally aligned frames, each aligned
  as a whole frame (leave-one-out, ~2.6 Å, B-factor 500 Å²); a smooth model (quadratic in x, y times cubic in time,
  robust least squares; fit rms ~0.4-0.5 Å); sums from overlapping 512-pixel tiles that each follow the model. Cost
  +0.2 s per movie (0.6 s for motion correction in total).
- Per-micrograph CTF: background + envelope x CTF² fitted by least squares for every candidate (1D defocus scan,
  astigmatism grid, local refinement). Fit resolution = the finest ring to which the fitted CTF correlates
  significantly with the Thon rings (ring by ring, z > 3).

## 1. EMPIAR-10025: Celeris micrographs and CTF against cryoSPARC (commit 056174211)

Data: 20 movies of EMPIAR-10025 (T20S proteasome; K2 super-resolution, 38 frames, 0.6575 Å/px, 53 e/Å²), one RTX
5090. Reference: the same movies processed by cryoSPARC (Patch Motion, Patch CTF; its micrographs and the per-particle
defocus of its non-uniform refinement). The cryoSPARC version of this reference run was not recorded.

| Quantity | Result |
|---|---|
| Mean defocus against cryoSPARC (median defocus of the particles on each micrograph; 19 movies) | median 11 Å, largest 43 Å, mean -10 Å |
| Astigmatism against cryoSPARC (astigmatism ~180 Å) | magnitude 16 Å, angle 3° (medians) |
| Thon-ring fit resolution of the Celeris dose-weighted sum minus that of cryoSPARC's micrograph, both fitted by the Celeris fitter | median 0.00 Å (range -0.27 to +0.07 Å); fit resolutions 3.1-4.3 Å |
| FRC of the Celeris dose-weighted sum against cryoSPARC's micrograph | 0.87-0.97 at 10 Å; at 3 Å median 0.80 (0.37-0.86) |
| Time per movie | read 3.8 s (LZW TIFF, 16 threads), motion 0.4 s, CTF 0.9 s |

The FRC against cryoSPARC's micrograph shares the shot noise of the same frames: it measures how close the two sets of
shifts are, not which is better (patch motion lowers it to 0.26 at 4.7 Å while it improves the image, section 2).

## 2. EMPIAR-10025: micrograph sets compared by reconstruction (commit b37021d9b)

The 10,000 particles of the cryoSPARC refinement were cut identically from each micrograph set
(`scripts/extract_eval.py`) and reconstructed at that refinement's poses (D7) by `scripts/abinitio_truth.py ref`;
resolution = half-map FSC 0.143.

| Micrographs | As extracted | Positions registered to cryoSPARC's (smooth field per micrograph) |
|---|---|---|
| cryoSPARC Patch Motion (its own frame of reference) | 3.43 Å | - |
| Celeris, whole-frame | 3.51 Å | 3.47 Å |
| Celeris, patch 5 x 5 | 3.68 Å | 3.27 Å (curve at or slightly above cryoSPARC's from 4 to 3.3 Å) |

The two local-motion models place the same particle ~1.1 Å apart (rms, smooth over the micrograph), and the cryoSPARC
refinement's poses belong to cryoSPARC's micrographs: without registration that offset alone costs 0.25 Å. Per-particle
registration is too noisy (~1 Å per particle at 10 Å) and made the result worse (rigid 3.59 Å). Particles picked on
Celeris's own micrographs carry no such offset. The even / odd-frame FRC agrees (patch above rigid on every movie
checked) but the difference is small; the Thon-ring fit resolution does not separate the methods.

Synthetic check (`tests/test_preprocess.py`): a smooth local motion field of 4 Å lowers the 6-3.5 Å even / odd FRC by
more than 0.1 under whole-frame alignment; the patch model brings it back to the no-motion level.

## 3. EMPIAR-10025: CTF and time against cryoSPARC v5.0.6

From [docs/benchmark-vs-cryosparc.md](../../docs/benchmark-vs-cryosparc.md), section "Motion correction and CTF,
EMPIAR-10025 (20 movies)": the same 20 movies binned to 1.315 Å/px by both programs, cryoSPARC v5.0.6 Patch Motion +
Patch CTF, Celeris one MotionCtf job (commit 5443bdc1).

| Quantity | Result |
|---|---|
| Mean defocus, Celeris - cryoSPARC, per micrograph | median +5 Å, median absolute 9 Å, largest 27 Å (defocus 12,000-22,000 Å) |
| Astigmatism | median 193 Å (Celeris) vs 192 Å (cryoSPARC); median absolute difference 12 Å |
| Time, process boundary, idle machine (commit 02a07ebf) | Celeris 66.8 s, cryoSPARC 235.4 s |

## 4. EMPIAR-10204: the chain from movies against RELION 5

From [docs/results.md](../../docs/results.md) and [docs/benchmark-bgal-movies.md](../../docs/benchmark-bgal-movies.md):
the 24 movies of the RELION 5 β-galactosidase tutorial (EMPIAR-10204) processed to a final map, with CTF refinement and
polishing, by each program. Celeris 2.92 Å (2.90 Å interpolated), RELION 5 2.92 Å (2.91 Å interpolated), each in its
own solvent mask and read with RELION's FSC rule. Scored by one tool in one common mask (Celeris at the benchmark tag
bench-2026-11-27, commit 348ada74): Celeris 2.95 Å, RELION 2.92 Å; mean map-model FSC 4.0-3.0 Å 0.701 (Celeris) and
0.702 (RELION). This compares whole chains, motion correction among their steps, not motion correction alone.

## 5. EMPIAR-10204: per-micrograph CTF against CTFFIND 4 / 5 (commit c2ce4b9d2)

The 24 micrographs of section 4 (0.885 Å/px) with a Celeris MotionCtf job and a particle CtfRefine job;
`scripts/spa_ctf_bench.py`. Reference: per micrograph the median defocus of the particles the CtfRefine job refined. That
job started from the MotionCtf values, so the reference leans towards them by up to its 23 Å median move. Precision =
|even - odd| / √2 on the sums of the even and of the odd frames.

| Arm | Median \|arm - reference\| / 90th percentile / share > 300 Å | Even / odd precision (median) | Mean of the even and odd fits against the reference |
|---|---|---|---|
| Celeris MotionCtf (its own fit) | 23 / 27 Å / 0.00 | - | - |
| Celeris on the dose-weighted micrograph | 19 / 33 Å / 0.00 | 7 Å | 18 Å |
| Celeris RefitCtf job on the dose-weighted micrographs | 19 / 33 Å / 0.00 | - | - |
| CTFFIND 4.1.14 (as RELION's CtfFind runs it: box 512, 30-5 Å, step 500 Å) | 22 / 38 Å / 0.00 | 16 Å | 16 Å |
| CTFFIND 5.0.2 (same) | 24 / 41 Å / 0.00 | 15 Å | 19 Å |

Agreement with the particle reference is on par; the Celeris fits are about twice as precise on the even / odd sums.

## 6. Repeat of sections 2 and 3 at the 0.4.4 release candidate (commit bd66951354)

Sections 2 and 3 were run again with the same scripts, data and cryoSPARC reference (its Patch CTF
fits, micrographs and refinement reused). MotionCtf's gain check found that no orientation of the entry's gain reference describes the
movies' fixed pattern, and the gain was not applied in any Celeris arm (on these movies the reference adds fixed
pattern: record gain-vs-relion). Section 3: one MotionCtf job on the 20 movies (bin 2, dose as cryoSPARC's import),
timed on the process boundary on an idle RTX PRO 4000 Blackwell (load 0.55 at the start). Section 2: half-map FSC
0.143 of the 10,000 cryoSPARC-refined particles reconstructed at cryoSPARC's poses (D7, box 208 at 1.4162 Å/px).

| Quantity | Result |
|---|---|
| Micrographs matched by name | 20 |
| Mean defocus, Celeris - cryoSPARC, per micrograph | median +1 Å, median absolute 10 Å, largest 28 Å |
| Astigmatism | median 186 Å (Celeris) vs 192 Å (cryoSPARC); median absolute difference 16 Å |
| MotionCtf time, 20 movies | 77.3 s (idle RTX PRO 4000 Blackwell) |
| Reconstruction from cryoSPARC's micrographs | 3.47 Å (3.465) |
| Celeris whole-frame, as extracted / registered | 3.59 Å (3.592) / 3.55 Å (3.549) |
| Celeris patch 5 x 5, as extracted / registered | 3.83 Å (3.825) / 3.31 Å |

## Reading for the capability chart

- Motion correction, graded "match" against cryoSPARC and RELION 5: on EMPIAR-10025 the reconstruction from Celeris
  patch-motion micrographs reaches 3.27 Å against 3.43 Å from cryoSPARC's (positions registered; 3.68 Å without
  registration, because the cryoSPARC poses belong to cryoSPARC's micrographs); on EMPIAR-10204 the chain from movies
  ties RELION 5's (2.92 Å each). One data set per comparison.
- CTF estimation, graded "match" against cryoSPARC: per-micrograph defocus within 9-11 Å (median) of cryoSPARC Patch
  CTF on EMPIAR-10025, astigmatism within 12-16 Å; on EMPIAR-10204 equal agreement with a particle reference and twice
  the even / odd precision of CTFFIND 4 / 5.

## Limits

- Sections 1-2 were measured at the commits named and not repeated; MotionCtf changed since (frame consistency at
  5443bdc1, the CTF fit band 30-4.2 Å with sharp spectral peaks left out, flagged untrusted fits, the region map).
  Section 3 is the later measurement of the defocus and astigmatism agreement; the reconstruction test of section 2
  was not repeated on current code.
- The cryoSPARC version of the section 1-2 reference is not recorded.
- Defocus agreement with cryoSPARC says the two estimators agree, not which is closer to the truth; per-tilt CTF on
  simulated tilt series with known defocus is in [tomo-ctf-align-2026-12](tomo-ctf-align-2026-12.md).

## 7. Repeat of sections 2, 3 and 5 at 1cfcef747 (0.4.4; records/data/preprocess-motion-ctf-044.json)

Campaign row 39, cluster job 96957, RTX A5000 GPUs of a cluster node shared with other jobs (no timing is read from this
run; the section-3 time above stays the idle measurement). Sections 2 and 3: same scripts, data and cryoSPARC
reference as section 6. Section 5: the chain from movies run again at this commit (MotionCtf, picking, Class2D,
InitialModel, Refine3D, CtfRefine; the reference is the new CtfRefine job's per-micrograph median particle defocus, 24
micrographs, 5,338 particles, median move from MotionCtf 23 Å); arms Celeris on the dose-weighted micrographs, MotionCtf's
own fit and CTFFIND 4.1.14 (box 512, 30-5 Å, step 500 Å). CTFFIND 5.0.2 was not run here; its section-5 values belong to
the earlier run with that run's micrographs and reference.

| Quantity | Result |
|---|---|
| Section 3: mean defocus, Celeris - cryoSPARC (20 micrographs) | median +1 Å, median absolute 10 Å, largest 28 Å (unchanged) |
| Section 3: astigmatism | 186 Å vs 192 Å; median absolute difference 16 Å (unchanged) |
| Section 2: cryoSPARC's micrographs / whole frame / whole frame registered / patch 5 x 5 / patch registered | 3.47 / 3.59 / 3.55 / 3.83 / 3.31 Å (unchanged) |
| Section 5: median \|arm - reference\| / 90th percentile, Celeris (dose-weighted) | 18 / 30 Å (section 5: 19 / 33) |
| Section 5: MotionCtf's own fit | 23 / 29 Å (23 / 27) |
| Section 5: CTFFIND 4.1.14 | 20 / 37 Å (22 / 38) |
| Section 5: even / odd precision \|even - odd\| / √2, median: Celeris / CTFFIND 4.1.14 | 10 / 15 Å (7 / 16) |

No fit of either program was more than 300 Å from the reference. Celeris's fits are about 1.5 times as repeatable as
CTFFIND 4's on the even / odd sums in this run (twice in section 5).

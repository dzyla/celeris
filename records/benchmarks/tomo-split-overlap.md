# Subtomogram half sets: shared tilt-image pixels and half-map noise (referee item 13, 2026-11-17)

Question (a referee report on the preprint, item 13): particles of different half sets can share pixels of
the same tilt images; does that correlate the half maps' noise? Script `scripts/tomo_split_overlap.py`; record
`records/data/tomo-split-overlap-2026-11-17.json` (case `case_01`). Code: `celeris` at 8f5234ab. Nothing tuned,
no code or default changed.

Data `case_01`: the preprint's subtomogram data set (Fig. sta: capsid lattice, C6, 5 tilt series, 85 tilts kept at
max_dose 50), its bin-1 chain: TomoExtract bin 1, box 384, crop 192 at 1.35 A/px (crop circle 259 A, box 518 A), picks
= a TomoRefine3D's refined positions, its TomoPolish tilts; 20,795 particles after the duplicate rule (34 A, diameter
230 A), 351,515 particle images (16.9 per particle). Project copies; tilt images copied between workstations only.

## Which split the chain used

Not the median-x fallback. The chain's picks are a TomoPick `star` import of RELION's refinement table, so every later
job kept RELION's `rlnRandomSubset`: a random split per particle (share of half 1 below the series' median x: 0.49-0.51
in every series). `_subsets` keeps the picks' own halves; the fallback (median x) runs only when the picks have none
(the workflow chain from the same picks too). The preprint's "half sets are assigned spatially within each
tilt series" (celeris.tex Subtomogram averaging, Table halves) does not hold for the reported result.

## Overlap (footprints in the tilt images, at the positions the stacks were cut at)

Pairs = particle pairs of different halves whose footprints intersect in at least one tilt image both are seen in.
Pixel share = fraction of all particle-image crop-circle pixels inside a crop circle of the other half in that tilt image
(raster 2 px). Components = connected components of the overlap graph (edge = box squares intersect in a shared tilt
image): 10, the largest 4,345 particles = one whole tilt series (crop circles: 14).

| split (halves) | opposite pairs, crop circle | particles with a partner (crop / box) | shared tilts per pair | pixel share |
|---|---|---|---|---|
| used = RELION random (10,308 / 10,487) | 850,598 | 100 % / 100 % | 10.4 | 99.7 % |
| median x, the fallback (10,396 / 10,399) | 97,999 | 24.2 % / 42.6 % | 6.9 | 9.0 % |
| whole tilt series (12,033 / 8,762) | 0 | 0 / 0 | - | 0 |
| components (10,352 / 10,443) | 0 | 0 / 0 | - | 0 |

Each particle's crop circle meets ~164 others in some tilt (82 of the other half under the used split): the lattice
(hexamers ~95 A apart) under a 259 A crop. The preprint's first chain (extraction from the bin-2 refinement, 20,903
particles): the same (used 100 % / 99.7 %; median x 24.1 % / 9.0 %).

## Noise test (Chen et al. 2013 substitution at the image level)

Every tilt image's phases past the cut replaced by white-noise phases (amplitudes kept; one image checked: phase
correlation 1.000 to 9 A, |r| < 0.002 past 8 A; particle stacks cut from them vs the real ones: r 0.999 at 40-10 A,
|r| < 0.015 past 7 A). Overlapping footprints share the substituted noise exactly as they shared the recorded noise.
Same extraction settings; halves reconstructed at fixed poses (the chain's refined poses; `backproject` + the solve of
`reconstruct_halves`, C6, to Nyquist 2.7 A) for each split; plain FSC (no correction) unmasked, in the 230 A sphere, the
reconstruction's own solvent mask and RELION's mask_fsc.mrc. Replicates: 10 random per-particle splits (as RELION's) and
10 component splits (components shuffled, each to the smaller half; they share the 10 components, so their sd
understates the spread). Mean FSC per band (record: `band_table`).

Cut 8 A, unmasked (sphere and own mask agree within 0.005 past 7.2 A):

| band (A) | used | median x | series | components | random x10 (mean, sd) | components x10 |
|---|---|---|---|---|---|---|
| 8-7.2 | 0.127 | 0.121 | 0.086 | 0.104 | 0.121, 0.007 | 0.099, 0.007 |
| 7.2-6 | 0.025 | 0.016 | 0.019 | 0.024 | 0.022, 0.006 | 0.021, 0.004 |
| 6-5 | 0.008 | 0.003 | 0.003 | -0.003 | 0.007, 0.003 | 0.004, 0.003 |
| 5-4 | -0.004 | -0.002 | -0.003 | 0.000 | 0.001, 0.003 | 0.000, 0.002 |
| 4-3.5 | 0.007 | 0.003 | 0.002 | 0.007 | 0.006, 0.002 | 0.004, 0.002 |
| 3.5-3 | 0.003 | 0.003 | 0.003 | 0.003 | 0.002, 0.002 | 0.002, 0.002 |
| 3-2.7 | 0.003 | 0.001 | -0.001 | 0.000 | 0.001, 0.001 | 0.000, 0.001 |

Cut 20 A, unmasked:

| band (A) | used | median x | series | components | random x10 | components x10 |
|---|---|---|---|---|---|---|
| 20-15 | 0.710 | 0.713 | 0.580 | 0.567 | 0.718, 0.006 | 0.590, 0.040 |
| 15-12 | 0.365 | 0.345 | 0.371 | 0.330 | 0.378, 0.010 | 0.346, 0.030 |
| 12-10 | 0.204 | 0.184 | 0.174 | 0.179 | 0.185, 0.009 | 0.175, 0.010 |
| 10-8 | 0.079 | 0.075 | 0.070 | 0.074 | 0.081, 0.006 | 0.074, 0.006 |
| 8-6 | 0.013 | 0.013 | 0.018 | 0.019 | 0.012, 0.005 | 0.014, 0.003 |
| 6-4 | -0.003 | -0.005 | -0.004 | 0.001 | -0.002, 0.002 | -0.002, 0.002 |
| 4-2.7 | -0.002 | -0.002 | -0.002 | -0.001 | 0.000, 0.001 | -0.002, 0.000 |

Within ~12 A of the cut every split, those with no shared pixel included (series, components), reads well above 0
(0.57-0.72 at 20-15 A, 0.07-0.08 at 10-8 A): the unsubstituted low band leaks past the cut through the extraction's
windows (box cut, crop circle) and the reconstruction - a property of image-level substitution, not of the split. In
that band the splits order by tilt-series composition, not by shared pixels: median x (9 % shared, every series in both
halves) reads like the random splits (100 % shared), the series and component splits (0 % shared, halves from different
tomograms) lower. In the bands from 6 A outward (wholly past the leak for both cuts; the 7.2-6 A band of the 8 A cut and the 8-6 A band
of the 20 A cut still read above zero: 0.012-0.029 and 0.002-0.019 over all 24 splits taken singly) every split read
-0.006 to +0.014 (the tables' single splits and replicate means: -0.005 to +0.008); random minus components there
(replicate means): -0.0005 to +0.0031 (8 A cut), -0.000 to +0.001 (20 A cut). The single-split ranges are recomputed
from the data file's curves with `band_table`'s bands; this paragraph first gave 0.012-0.025 and -0.005 to +0.008 for
"every split", which holds only for the tables' entries.

Refinement on the 8 A data (TomoRefine3D with the chain's settings - RefineX, res_start 6 A, 8 iterations, RELION
mask_align.mrc, the chain's map as reference - on the substituted stacks; the extraction's subset column replaced in
process for the components split): both reported 7.85 A corrected (tight 7.20 / 7.41, loose 7.62 / 7.86, unmasked 7.85 /
7.85; used / components); the insertion limit stayed at 7.62 A + 2 shells in every iteration, so no substituted band was
ever aligned on. Reported corrected FSC at 7.85 / 7.62 / 7.41 / 7.20 A: used 0.622 / 0.055 / 0.035 / 0.006, components
0.628 / 0.050 / 0.033 / 0.006.

Real data at fixed poses (same stacks, not substituted; sphere / RELION mask): used 3.76 / 3.41 A, median x 3.60 / 3.32,
series 3.60 / 3.37, components 3.60 / 3.28. Not an independence test: the poses were refined under the used split, so any
other split puts particles aligned against an old half's reference (whose noise includes particles now in the other new
half) into both new halves - re-split FSCs carry the poses' history, which is why the test uses fresh noise.

## Verdict

The referee's premise holds and is stronger than stated: under the split actually used (RELION's random subsets,
inherited from the star picks, not the median-x fallback) every particle shares pixels with the other half in ~10 tilts,
99.7 % of all particle-image pixels. The measured consequence is nil within this test's resolution: past the
substitution leak (from 6 A outward) the band-mean half-map FSC is -0.006 to +0.014 for every split taken singly, random (shared) vs component (no shared pixel) splits
differ by <= 0.0031 (replicate means), and refinement on the 8 A data stops at the cut for both. Shared pixels enter the two half maps at
different positions and orientations (neighbours are 95 A or more apart once duplicates within 34 A are removed), which
is why they do not correlate the maps at the same voxel. Not measurable here: the ~12 A band right past a cut, where the
substitution itself leaks the low band and split composition dominates; an overlap effect smaller than the composition
effect there (<= 0.03 at 15-12 A, random vs median x) cannot be excluded. Preprint: say the STA halves are RELION's
random subsets (not spatial), give the overlap numbers and this control.

## Proposed fix (not made)

Not required by these numbers; the smallest change that removes the question. Group overlapping particles into one half
when the split is first made, in TomoExtract (the only job with every particle's projected position in every tilt):

- `tomo_extract.footprint_halves(P_cols, T_cols, side_px)`: per tilt series, connected components of the graph "box
  squares (box x bin tilt pixels) intersect in a tilt image both are seen in" (cKDTree `query_pairs(p=inf)` per tilt
  row + scipy `connected_components`; 33 s on CPU for 351,515 particle images here), whole components to halves, largest
  first to the smaller half (`tomo_pick.sphere_halves`' rule). Applied in `run_tomo_extract` after the series are
  gathered, before the tables are written; it replaces both the picks' own halves (`_subsets`: RELION `rlnRandomSubset`
  of `star` picks) and the median-x fallback.
- New setting `halves: footprint | as_picked` (TomoExtractSettings version bump; `migrate`: older jobs `as_picked`), so
  old extractions and reruns keep their halves; summary: components, largest share, particles moved; a warning when the
  largest component holds more than half the particles (no balanced split: only whole tilt series remain).
- A refinement whose poses come from a pose job keeps that job's halves (TomoSet.load, `q["half"]`), so no regrouping
  there; TomoRefine3D / TomoReconstructParticle report `cross_half_footprints` (opposite-half pairs sharing pixels, from
  the extraction's ptilts) next to `cross_half_close` and warn when it is non-zero.
On this set: 10,352 / 10,443 particles, 0 shared pixels, 10 components (the largest one whole tilt series).

## Side finding

On the substituted data both refinements' reported corrected curves (summary `fsc_solvent`) rise again from ~0.1 at 4 A
to 0.73 at Nyquist, identically for both splits; the written half maps hold ~1e-6 of the mid-band power there (no data
past the insertion limit, 7.2 A): a deterministic residue of the shared low band. The reported resolution (first
crossing, 7.85 A) is unaffected. `write_outputs` computes `fsc_solvent` with `corrected_masked_fsc` on the final halves
without zeroing shells past the last insertion limit (the in-loop `half_fsc(..., kmax_used)` does); the FSC figure and the
summary curve show the rise.

## Commands

```bash
# a workstation, GPU through the machine ledger; project copies PRJ_REAL / PRJ_RAND / PRJ_RAND20 (catalog +
# jobs of the chain's project, data/002 -> the real or substituted tilt images). Job numbers are the copies'.
S=scripts/tomo_split_overlap.py
python $S overlap PRJ_REAL --job 112 --diameter 230 --out out/overlap_112.json          # the chain's stacks
python $S overlap CHAIN_PROJECT --job 032 --diameter 230 --out out/overlap_032.json     # the first bin-1 chain
python $S extract PRJ_REAL --like 112 --label real_like112                               # -> 171 (same picks / tilts)
python $S overlap PRJ_REAL --job 171 --diameter 230 --out out/overlap_171.json          # splits npz for the fsc steps
python $S fsc PRJ_REAL --job 171 --like-recon 113 --splits out/overlap_171_splits.npz --mask mask_fsc.mrc --cut 8 \
    --condition real --out out/fsc_real_171.json
python $S randomise TILTS_REAL/Tilts TILTS_RAND8/Tilts --beyond 8 --seed 0
python $S extract PRJ_RAND --like 112 --label rand8_like112                              # -> 172
python $S fsc PRJ_RAND --job 172 --like-recon 113 --splits out/overlap_171_splits.npz --mask mask_fsc.mrc --cut 8 \
    --condition randomised_8A --splits-list used,median_x,series,components,random:10,components:10 \
    --out out/fsc_rand8_reps_v2.json
python $S refine PRJ_RAND --stacks 172 --like 114 --split used --mask mask_align.mrc --label rand8_used        # 173
python $S refine PRJ_RAND --stacks 172 --like 114 --split components --splits out/overlap_171_splits.npz \
    --mask mask_align.mrc --label rand8_components                                                                # 174
python $S fscmaps PRJ_RAND --job 173 --diameter 230 --mask mask_fsc.mrc --cuts 8 7 --split used \
    --condition randomised_8A_refined --out out/fscmaps_173.json                          # and 174, --split components
python $S randomise TILTS_REAL/Tilts TILTS_RAND20/Tilts --beyond 20 --seed 1
python $S extract PRJ_RAND20 --like 112 --label rand20_like112                           # -> 172
python $S fsc PRJ_RAND20 --job 172 --like-recon 113 --splits out/overlap_171_splits.npz --mask mask_fsc.mrc --cut 20 \
    --condition randomised_20A --splits-list used,median_x,series,components,random:10,components:10 \
    --out out/fsc_rand20_reps_v2.json
python $S collect out/overlap_032.json out/overlap_171.json out/fsc_real_171.json out/fsc_rand8_reps_v2.json \
    out/fsc_rand20_reps_v2.json out/fscmaps_173.json out/fscmaps_174.json \
    --out records/data/tomo-split-overlap-2026-11-17.json
```
Times (RTX PRO 6000): extraction 2.5 min, image load 35 s, one split's two reconstructions ~10 s, refinement 3 min;
substitution 9-11 min on the CPU for 203 tilt images.

## Rerun at 44a067e5b (0.4.4; records/data/tomo-split-overlap-044.json)

The whole measurement above, on the record's own data, at the release code 44a067e5b: the case_01 bin-1 chain
re-extracted in project copies (nothing written into the chain's project) with job 112's settings from the picks of
refinement 089 and the tilts of TomoPolish 111, reconstructions with 113's settings, refinements with 114's (RefineX,
res_start 6 Å, 8 iterations, RELION's mask_align.mrc), scoring in RELION's mask_fsc.mrc; phases randomised past 8 Å
(seed 0) and 20 Å (seed 1) as above. Bundle <development scripts>/tomo044/split.sh (the Commands section, scripted); cluster job
97160 and 97179, one RTX 4500 Ada each on shared nodes. The components-split refinement uses this branch's
tomo_split_overlap.py, whose split patch passes TomoParticles.load's keywords through (the release added `hold=`).

Overlap (job 112's settings, 20,795 particles after the duplicate rule, 351,515 particle images; RELION random
halves 10,308 / 10,487): every particle has an opposite-half partner, 10.35 shared tilts per pair, 99.67 % of the
crop-circle pixels inside a crop circle of the other half; median x 24.15 % of particles / 8.97 % of pixels; series and
components splits 0; 10 components. Real data at fixed poses (sphere / RELION mask): used 3.76 / 3.41 Å, median x
3.60 / 3.32, series 3.60 / 3.37, components 3.60 / 3.28.

Noise test, unmasked: the band tables of the 8 Å and 20 Å cuts equal those above to three decimals (same images, same
seeds, same splits). Quoted ranges recomputed from the curves (`<development scripts>/tomo044/split_quoted.py`, every split
taken singly, 24 per condition): 7.2-6 Å of the 8 Å cut 0.012-0.029; 8-6 Å of the 20 Å cut 0.002-0.019; every band
from 6 Å outward -0.006 to +0.014 (8 Å cut -0.0056 to +0.0139; 20 Å cut -0.0057 to +0.0029); random minus components
(replicate means) per band from 6 Å outward -0.0005 to +0.0031 (8 Å cut), +0.0001 to +0.0011 (20 Å cut); 15-12 Å of the
20 Å cut, random replicates minus median x 0.033 (0.378 - 0.345), random minus components 0.032.

Refinement on the 8 Å data, used and components splits: both report 7.85 Å (corrected, solvent mask; unmasked 7.85 /
7.85, tight 7.20 / 7.41, loose 7.62 / 7.86). Reported corrected FSC at 7.85 / 7.62 / 7.41 / 7.20 Å: used 0.621 / 0.055 /
0.032 / 0.006, components 0.631 / 0.100 / 0.030 / 0.010; mean over 7.0-5.2 Å 0.018 / 0.008, past 5.2 Å 0.003 / 0.001.
Start of both refinements (job 114's settings): `res_start_a` 6 from refinement 089's map (the chain's map of the
data before randomisation), one map for both half sets; 6 A is finer than the 7.85 A crossing, so the crossing can
carry start content. Start content can only raise the FSC in the randomised band, so the reading below (no split's
resolution moved into it) holds.
Unlike the run above, the bands at this commit reach into the randomised data: the alignment band was 4.9 Å (iteration
1), 5.8-6.0 Å (2) and 6.2 Å (3-8), the reconstruction band 1.3 x box / resolution + 6 shells (5.2 Å at 7.62 Å);
iteration resolutions 7.20 / 7.41 Å (1), 7.62 Å (2-8). Neither split's resolution moved into the randomised band
although both aligned on it. The side finding above (the reported curve rising to 0.73 at Nyquist) is gone: the
reported curve past 5.2 Å averages 0.003 / 0.001.

Neighbour distance at the release code (records/data/tomo-split-overlap-nn-044.json; <development scripts>/tomo044/split_nn.py,
CPU on the cluster's login node, the real-data extraction above): of the 20,795 particles the overlap step keeps (551
duplicates within 34.5 Å left out), the nearest neighbour in the same tilt series lies 34.5 Å away at least, 39.5 Å at the
5th percentile, 68.3 Å at the median and 73.0 Å at the 90th percentile; 99.4 % of the particles have a neighbour closer
than 95 Å. The Verdict's "neighbours are 95 A or more apart" does not hold for this set; the reading (shared pixels
enter the two half maps at different positions) rests on the neighbours being 34.5 Å or more apart, not on 95 Å.

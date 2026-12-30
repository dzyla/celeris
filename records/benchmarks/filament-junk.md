# Filament traces at contamination (Pick with a filament width, FilamentNet), 2026-12-11

Record `records/data/filament-junk.json` (no paths). Change: `filament.cut_at_junk` cuts each traced filament where it
lies on contamination of the micrograph's region map (`regions.py`, about 17 Å per map pixel) and drops pieces shorter
than the tracer's minimum length; setting `region_filter` of Pick (filaments) and FilamentNet, on by default, off on
negative stain. Extract `junk_mask` auto now gives filament segments the `junk_box` / `junk_dist_a` columns. A region
map that calls more than 75 % of a micrograph junk (thick ice, edges or contamination) is not believed and leaves the
traces whole, and Extract gives its particles no junk values (NaN). The pieces of one cut trace stay one filament (one
filament number and score, track lengths along the trace), so a gold-standard split keeps them in one half; each trace
is checked every eighth of a map pixel. GPU: RTX PRO 6000 Blackwell Max-Q, one per job (the review rerun: RTX PRO
4000 Blackwell).

Case IDs (public data): H3 = EMPIAR-13411 (type IVb pilus), H1 = EMPIAR-13339 (TMV).

## Question

The filament tracer drew traces through ice contamination (the release movie's micrograph of H3). Does cutting the
traces at junk of the region map remove the segments on junk without losing segments that a full processing chain
keeps?

## Protocol

H3: 128 micrographs (the release view's micrograph and 127 drawn at random, seed 411, from the 899 with picks of the
reference project), 0.752 Å/px, filament width 75 Å, step 15 Å, threshold and every other Pick setting as the reference
project's filament Pick job. Arms on the same micrographs: old (`region_filter` off), the rule first specified (all junk
classes, cut one filament width before junk), and the shipped rule (contamination only, no margin). Each arm: Pick,
Extract (box 320 px binned to 80 px, `junk_mask` columns), Class2D (K 30, min 250 per class, same settings), Select
auto; the 2D classes were also judged by eye (filament classes good).

Two labels: (1) the arm's own 2D classes; (2) the reference project's chain: of its extracted segments on the same
micrographs (475,175), 127,978 (26.9 %) passed three rounds of 2D selection by the user and 116,799 (24.6 %) reached the
final helical Refine3D (2.57 Å at those poses, below). Arm segments were matched to the chain's segments within half a
step. Fixed-pose reconstructions (Reconstruct, C1, the refinement's poses and mask) test whether the chain-kept segments
on junk carry signal.

H1: 242 micrographs of a finished project, width 180 Å; old and shipped rule, then the same Extract, Class2D, Select.

## Results

### Where the chain kept segments (H3, label 2)

| distance of the segment centre | junk (thick, edge, contamination): segments, share in refinement | contamination only |
|---|---|---|
| on it | 110,235, 11.7 % | 55,221, 8.8 % |
| 0-75 Å | 53,488, 25.1 % | 50,397, 15.2 % |
| 75-150 Å | 60,909, 28.5 % | 63,711, 23.3 % |
| 150-300 Å | 110,627, 29.3 % | 117,879, 29.1 % |
| > 300 Å | 139,916, 29.2 % | 187,967, 29.4 % |

Segments within one filament width of junk were kept nearly as often as segments far from it, and segments on the
map's edge class (the bright halo around contamination, where real filaments lie) were kept at about 15 % (12,898 kept
on any junk less 4,865 on contamination, of 55,014). Segments on contamination were kept at 8.8 %. In the old arm's
own 2D classes (label 1, by eye) the share in filament classes was 0.98 for segments on ice, 0.71 on the edge class and
0.59 on contamination. Distance from a trace end (segments at least 150 Å from junk): 23.8 % kept within
37.5 Å of the end, 27.6 % at 75-150 Å, 31.5 % beyond 300 Å, so traces do not run far past the visible filament ends;
no trimming by score was added.

### Rules applied to the chain's segments (H3, label 2)

| rule | segments removed | refinement segments lost | segments outside the 2D selection removed |
|---|---|---|---|
| junk, margin 0 | 23.2 % | 11.1 % | 27.6 % |
| junk, margin 1 width (75 Å) | 34.5 % | 22.5 % | 38.8 % |
| contamination, margin 0 | 11.6 % | 4.2 % | 14.3 % |
| contamination, margin 75 Å | 22.2 % | 10.7 % | 26.4 % |
| `junk_box` ≥ 0.2 | 29.8 % | 17.7 % | 34.2 % |
| `junk_box` ≥ 0.75 | 15.8 % | 5.3 % | 19.7 % |

### Pick arms (H3)

| arm | segments picked | on contamination | extracted | good 2D share, auto / eye | refinement segments lost | segments outside the refinement removed |
|---|---|---|---|---|---|---|
| reference Pick job | 526,631 | (23.7 % on any junk) | | | | |
| old (`region_filter` off) | 525,372 | 61,740 | 513,733 | 0.940 / 0.901 | | |
| all junk, margin 1 width | 322,101 | 0 | 316,293 | 0.991 / 0.991 | 26.5 % | 41.1 % |
| contamination, no margin (first version) | 427,323 | 265 | 419,667 | 0.971 / 0.930 | 6.9 % | 20.9 % |
| old, rerun | 525,372 | 61,740 | 513,733 | 0.888 / 0.847 | | |
| contamination, no margin (shipped) | 428,205 | 255 | 420,537 | 0.947 / 0.942 | 6.8 % | 20.7 % |

The first version gave each piece of a cut trace its own filament number and score and checked the traces at their
vertices; the shipped version (after review) keeps the pieces one filament, scores the filament once over all its
pieces and checks each trace every eighth of a map pixel. Both were run on the same micrographs with a rerun of the old
arm (the 2D shares of the old arm differ between Class2D runs: 0.940 / 0.901 and 0.888 / 0.847). The shipped rule
leaves 255 segments on contamination, all on the one micrograph whose map calls all of it junk (not believed, traces
kept whole); the first version left 10 more, single segments one map pixel inside the boundary. Filaments: 10,416 in
the old arm, 7,784 in the shipped one. The shipped rule removed 93,874 of the old arm's 513,733 extracted segments;
10.0 % of them were in the refinement, against 28.5 % of the segments it kept. Of the 7,744 refinement segments it
lost, 4,575 lay on contamination, 1,960 within 75 Å of it (cut points are set on the 17 Å map) and 1,209 farther
(pieces shorter than the minimum length, or filaments whose score fell below the threshold once the part on
contamination was gone). By the rerun old arm's own 2D classes (Select auto), the shipped rule removed 72.8 % of the
segments in junk classes and 11.4 % of those in filament classes (first version, first old-arm run: 72 % and 12.6 %;
the rule first specified: 91.6 % and 32.7 %).

### Fixed poses (H3, the refinement's poses and mask; corrected masked FSC 0.143; mean FSC per band)

| set | segments | resolution | FSC 4-3 Å | FSC 3-2.6 Å |
|---|---|---|---|---|
| all refinement segments | 116,799 | 2.57 Å | 0.791 | 0.351 |
| without those on any junk | 103,897 | 2.62 Å | 0.773 | 0.329 |
| without as many random others (≥ 150 Å from junk) | 103,897 | 2.57 Å | 0.771 | 0.333 |
| without those on contamination | 111,933 | 2.59 Å | 0.784 | 0.344 |
| without as many random others | 111,933 | 2.59 Å | 0.783 | 0.341 |
| only those on any junk | 12,901 | 3.10 Å | 0.322 | 0.055 |
| as many random others | 12,901 | 3.10 Å | 0.345 | 0.067 |
| only those on contamination | 4,865 | 3.54 Å | 0.140 | 0.012 |
| as many random others | 4,865 | 3.50 Å | 0.165 | 0.026 |

The chain-kept segments on junk are slightly weaker than random others at fixed poses, and removing those on
contamination is neutral (2.59 Å either way). Removing all chain-kept segments on any junk cost 0.05 Å (FSC noise is
about 0.05 Å), consistent with the loss of real filaments beside contamination.

### H1

The region maps of all 242 H1 micrographs call 100 % of each micrograph junk (88 % edge, 12 % contamination; the maps
fail on these micrographs). Without the trust limit, the cut removed every filament (Pick found none). With it the
maps are not believed: 19,506 segments in both arms, extracted 19,471, good 2D share 0.963 in both (run with the first
version; the review changes do not touch a map that is not believed, except that Extract now gives these segments
NaN junk columns instead of `junk_box` 1).

## Decision

Shipped: cut at contamination, no margin, map not believed above 75 % junk; on by default for cryo-EM, off on negative
stain. Extract gives filament segments the junk columns (on the old arm, `junk_box` separates segments of the junk 2D
classes from those of the filament classes with AUC 0.88, the tracer's segment score with 0.59), so a stricter rule can be applied afterwards as a filter.
The rule first specified (all junk classes, one width margin) was not shipped: it lost 26.5 % of the refinement's
segments.

## Rerun at 0.4.4 (c1b648145), 2026-12-28

The numbers SN 16 quotes from this record (campaign row 41: the junk share AUC on H3, the region maps of H1), measured
again with the code of release 0.4.4 (c1b648145). Data file `records/data/filament-junk-044.json`; the 2026-12-11 data
file is unchanged. GPU: one RTX A6000 (quality numbers only). The scripts that ran (`run_filjunk.sh` and the Python
scripts beside it, kept with the campaign's scripts in the development repository) have their paths replaced by
environment variables; `build_record.py` wrote the data file from their outputs.

**Protocol.** H3: the 128 micrographs of the 2026-12-11 run, reconstructed with seed 411: the release view's micrograph
(movie 76 of the reference project) and `numpy.random.default_rng(411).choice` of the other 898 picked movie ids (in
increasing order, 127, without replacement) give 526,631 segments and 10,456 filaments of the reference Pick job, both
totals of the first run (whose record keeps no list of the micrographs; other draws with seed 411 give other totals). A
copy of the reference project's catalog and Motion & CTF job held these 128 micrographs; they were starred and made a
Starred set, then the old arm only (`region_filter` off): Pick with the reference Pick job's settings (0.4.4's
`noise_floor` and `min_score` at their defaults), Extract (box 320 px binned to 80 px, particle 80 Å, `junk_mask` auto,
which gives the `junk_box` / `junk_dist_a` columns), Class2D (K 30, min 250 per class) run three times, Select auto
after each. The region maps were made by this code from the micrographs: the stored maps of the reference Motion & CTF
job (2026-11-10) were left out of the copy; made again, their class areas agree with the stored ones to 0.0001 on all
128 micrographs (128 stored maps compared). Label (1), mechanical: a segment is in a filament class when Select auto
keeps its class and in a junk class when it does not (the labels by eye of the first run were not repeated). AUC:
Mann-Whitney, ties counted half, `junk_box` higher on junk, the tracer's segment score `seg_score` higher on filaments
(taken from the picks table by micrograph and position to 0.1 Å: all 513,710 segments found one; the 525,336 picks hold
525,334 distinct positions, 2 of them held by two picks with different scores), over the 512,667 segments with a junk
value (the 1,043 segments of the one micrograph whose map is not believed have NaN columns). H1: the region map of each
of the 242 micrographs made by this code from the micrograph (the project's stored maps left out, then compared).

| quantity | 2026-12-11 | 0.4.4 |
|---|---|---|
| H3 old arm: segments picked | 525,372 | 525,336 |
| filaments | 10,416 | 10,413 |
| segments extracted | 513,733 | 513,710 |
| filament classes (Select auto), share of segments | 25 of 30, 0.940 (rerun 0.888) | 24 of 30, 0.871 |
| AUC of `junk_box`, junk vs filament classes | 0.88 | 0.853 |
| AUC of the segment score | 0.59 | 0.603 |
| H1: share of each micrograph's map that is junk | 100 % (88 % edge, 12 % contamination) | mean 2.3 % (2.29 % edge, 0.02 % contamination), none above 75 % |

H3. After each of the three Class2D runs Select auto kept the same 24 classes (4, 8, 9, 14, 17 and 19 left out) and the
same segments (identical particle lists), so the AUCs are the same. Share of segments in filament classes by `junk_box`:
0.973 at 0 (278,770 segments), 0.945 at 0-0.2 (80,958), 0.648 at 0.2 or more (152,939). AUC of `junk_dist_a` 0.832; with
NaN read as `junk_box` 1 (all junk) 0.854. The 2026-12-11 data file holds no AUC and does not say which labels gave
0.88. The AUC depends on two classes of this classification: class 14 (36,578 segments of filaments lying over
contamination, left out by Select auto) and class 24 (3,443 segments of a blob, kept). Counting class 14 as filament and
class 24 as junk gives 0.911 for `junk_box` and 0.567 for the segment score; counting both as junk gives 0.862 and 0.601
(our reading of the class gallery, not the record's labels by eye).

H1. At 0.4.4 the maps of these 242 micrographs do not mark them as junk: mean area 97.7 % ice, 2.29 % edge, 0.02 %
contamination; median junk share 0.27 %, 90th percentile 6.2 %, highest 27.7 %; no map is above the trust limit of 75 %.
The stored maps of the project's Motion & CTF job (made 2026-11-07) mark 88.4 % edge and 11.6 % contamination, the
numbers of the first run, which read those stored maps (Pick and Extract use a Motion & CTF job's stored map when it has
one). These micrographs are mean-subtracted (|mean| / sd of the binned micrograph, the region network's input:
0.00002-0.010 on all 242, below the guard of 0.1; on the 128 H3 micrographs 1.6-60, median 31): until 2026-11-20 the
region network's input treated such a micrograph as a transmission image, and with that zero-mean guard
(`regions.ZERO_MEAN` 1e-6 instead of 0.1) the maps made now are again 85-94 % edge and 6-15 % contamination (the first
four micrographs checked; the first one's class areas equal those of its stored map; the two H3 micrographs checked give
the same class areas with either guard). The trust limit itself is unchanged at 0.4.4; on H3 it still applies to one of
the 128 maps (all junk).

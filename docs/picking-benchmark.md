# Particle picking benchmark

The protocol below was fixed before any picker was changed. The data were copied from their projects first; no
project was written to. Our own sets are unpublished data and appear only by label: set C (D2), the label of
[benchmark-vs-cryosparc.md](benchmark-vs-cryosparc.md), set E and the C3 set.

Scope. The sections before "The general network" are development measurements: they ran with the picker code of
the time and, for DeepPick without labels, with the cross-entropy network, which the general network of the last
section replaces. The comparisons with cryoSPARC's Blob and Template Pickers and with Topaz whose protocols were
written before their runs, and the test of the general network, are in Supplementary Note 12 of the manuscript and in
the records [picking-vs-cryosparc.md](../records/benchmarks/picking-vs-cryosparc.md),
[picking-vs-topaz-3d.md](../records/benchmarks/picking-vs-topaz-3d.md) and
[picknet-general-044b.md](../records/benchmarks/picknet-general-044b.md). In the pre-registered comparison of DeepPick
and Topaz trained on the same particles, the three sets refined after 2D classification favoured DeepPick on one and
were level on the other two.

## Claim to test

A rebuilt learned picker that, on data it was not trained or tuned on, is at least as good as Topaz downstream
(fraction of particles in good 2D classes after one Class2D; map from one fixed Refine3D protocol) and a blob /
template picker with an automatic threshold that does not pick empty ice at a high rate. A better AP with
a worse map does not count. Where Topaz is better, this file says so.

## Data sets

Tuning sets may be looked at freely. Held-out sets are scored only with frozen code / weights (leave-one-dataset-out
weights for the pretrained model: a held-out set and any set of the same protein are out of its training).

| set | sample / situation | micrographs | truth | truth's bias | role |
|---|---|---|---|---|---|
| cryoppp_10017 | beta-gal, dense, Falcon, carbon corners, padded borders | 84 | CryoPPP curated | manual + 2D | tune |
| cryoppp_10005 | TRPV1, small, sparse | 300 (those with truth) | CryoPPP curated | manual + 2D | tune |
| t20s (EMPIAR-10025) | T20S, dense | 20 | cryoSPARC NU-refined | cryoSPARC blob / template + 2D | tune |
| set C (tuning) | D2 | 100 of 1000 | positions of a Celeris Refine3D | Celeris template picks + 2D | tune |
| cryoppp_10081 | HCN1 | 300 | CryoPPP curated | manual + 2D | held out |
| cryoppp_10345 | see table of results | 300 | CryoPPP curated | manual + 2D | held out |
| bgal (EMPIAR-10204) | beta-gal, tutorial | 24 | RELION tutorial refined set | **Topaz picks** + 2D: favours Topaz | held out |
| set C (held out) | the same data, not in the region network's training | 300 of 1000 | positions of the same Refine3D; second truth: a Celeris Select | Celeris picks + 2D | held out |
| the C3 set | C3 | 200 | none reliable: 6.6 Å C1 only | - | held out, downstream only |

Strata reported where the set allows: defocus terciles (low-defocus case), thick ice (ice ring / exposure),
carbon-rich (region map, CryoPPP `false_positives` / `excluded`). Negative stain: no stain data with truth were
available (only automated tests on simulated stain images); the region filter stays off there. Filament picking is not touched.

## Comparators (run on the same micrographs)

- Topaz (topaz-em, own environment, not a dependency): pretrained `resnet16` / `resnet8` general model; and trained
  from scratch on ~500-1000 picks, its usual route.
- cryoSPARC Blob Picker + Inspect Picks, via cryosparc-tools. Reported as not run if it cannot run.
- Baselines, unchanged code: Pick (blob), Pick (templates), DeepPick.

## Metrics

Per micrograph, pooled by set; match radius 0.25 x diameter (greedy one-to-one):

- AP over all candidates, recall at 1.0 x / 1.5 x the truth's count, recall / precision of the picks as kept by the
  picker's own automatic threshold (the number a user gets).
- Rate of picks on junk: on the region classes film / thick / edge / contamination, within a CryoPPP `excluded`
  particle, and off-truth picks in empty ice.
- Downstream, same protocol for every arm: Extract, Class2D K50, automatic class selection, fraction of picks in good
  classes, Refine3D from a low-passed known map (resolution, particles). The same micrographs, same seed.
- Speed per micrograph and peak GPU memory.

## Results

Test half = the odd micrographs of each set; training / tuning only on the even ones. Downstream: one A5000-class GPU
per arm. cryoSPARC Blob Picker was not run.

### Findings before any change

- **A trained picker's threshold did not transfer** between data sets: on set C a DeepPick network's 0.5
  threshold kept 456 picks (~0 per micrograph), and a re-threshold at 0.0199 was needed. Re-threshold labels say which
  picker they come from (learned / tmpl / blob).
- **CryoPPP coordinates and y.** Read with y mirrored, the region network's 10017 / 10005 labels are upside
  down; every number here uses correctly oriented sets.
- **2D contrast decision**: picks centred on a ring particle (T20S top views, from the automatic blob) have a dark centre.
  A test of the central 0.3 radius only inverts such a stack (classes and maps ruined, 7 - 21 Å);
  Celeris's contrast check compares 0.6 of the radius with the ring outside. Set C's Class2D jobs all read
  +0.08 to +0.47 with either.
- **DeepPick trained with every true particle as positives** scored well (AP 10017 .74, T20S .88, set C .67): it failed on
  real data through its threshold, noisy positives and no general model.

### Pick level (AP; kept = by the picker's own threshold, x truth, recall R, precision P)

Arms: baseline blob = Pick (blob) with the settings it had at the start of the benchmark; automatic blob = Pick (blob) with the
automatic threshold (null-peak ratio 0.75; on the 10345 row also the excess rule of "Automatic blob threshold"
below); DeepPick net = DeepPick's network, general or trained.

| set | baseline blob | automatic blob | Topaz pretrained | Topaz 1000 picks | general (no picks) | DeepPick net, 1000 picks | DeepPick net, route from 2D |
|---|---|---|---|---|---|---|---|
| t20s (tune) | .45 | .54 (1.0x R .60 P .58) | .35 | .68 (3.2x R .93 P .29) | .45 - .61 | .86 | .75 (1.1x R .79 P .72) |
| set C (tune) | .40 | .49 (1.0x R .55 P .53) | .51 | .64 (4.3x R .97 P .22) | .48 - .60 | .74 | .67 (1.3x R .75 P .56) |
| 10017 (tune) | .13 | .58 | .56 | .58 | train set | - | - |
| 10005 (tune) | .19 | .52 | .31 | .72 | train set | - | - |
| **bgal** (held out) | .49 | .50 (0.5x R .31 P .63) | .47 | .71 (2.4x R .99 P .42) | .66 (1.4x R .84 P .62) | .79 (1.5x R .95 P .63) | .52 |
| **set C** (held out) | .39 | .51 (0.9x R .54 P .61) | .53 | .69 (4.0x R .97 P .24) | .43 (0.8x R .46 P .54) | .72 (2.7x R .92 P .35) | .70 (1.3x R .78 P .60) |
| **10081** (HCN1) | .33 | .42 (1.5x R .77 P .51) | .56 | .58 (2.3x R .96 P .42) | .59 (1.4x R .85 P .60) | .78 (1.8x R .95 P .54) | .77 (1.1x R .86 P .76) |
| **10345** | .02 | .37 (3.3x R .80 P .24) | .44 | .67 (3.5x R .95 P .28) | **.26** (2.5x R .67 P .27) | .76 (1.3x R .85 P .64) | .66 (1.6x R .86 P .54) |
| the C3 set (weak truth) | .03 | .08 (0.13x) | .05 | - | .01 (0.17x) | - | - |

General = the cross-entropy network, the general model of DeepPick in these runs (trained on CryoPPP 10028 10075 10077 10093 10005 10240 10289 10017,
T20S, set C (tuning), 20k steps); on bgal a copy trained without 10017 (beta-gal), on the held-out set C micrographs a copy trained without the set C tuning micrographs. Its tuning-set
range is over training runs with different set mixes (6 - 12 sets): it varies by ~0.1 AP with the mix, and twelve sets
were no better than eight. Route from 2D = automatic blob on the even micrographs → Extract → Class2D K50 → the classes
whose particles are mostly true (standing in for the user's Select) → positives, other classes negatives → new
network (the DeepPick job's training and threshold rule).

The 10345 row is measured with the code this page describes (micrographs at 1.345 Å/px, a 200 Å particle, CTF fitted by
Celeris; the automatic blob with the excess rule of the section below, the general column with the shipped model at its
own scale, the trained columns from scratch with 3,000 steps).

Picks on CryoPPP's `excluded` particles (share of kept picks): 10081 automatic blob .17, Topaz 1000 .15, DeepPick net 1000
.17, route .04; 10345 .09 / .11 / .09 / .08.

**Correction.** The *general (no picks)* column above was measured at 16 working pixels per diameter instead of
the network's own 24, so the general models ran at the wrong scale. Measured again at the correct scale (same test halves, same
leave-one-dataset-out copies): bgal .72 (copy without 10017; .66 at the wrong scale), set C (held out) .30 (copy without set C (tuning); .43),
HCN1 10081 .69 (.59). The cross-entropy network is therefore better than reported on HCN1 and the leave-one-out model weaker
on set C (held out). 10345 (AP .26) is its weak case, and the cause is not established: its particle (200 Å at
1.345 Å/px) and defocus (1.2 - 2.4 µm, 5 - 95 %) lie inside the range of the training sets (143 - 255 Å), and every
scale from 16 to 40 pixels per diameter gives at most .28.
The automatic blob, LoG and the trained-network columns reproduced within .03 AP. Separately, the automatic blob's
null-peak ratio (a ratio of a phase-randomised copy's peaks to the real ones, not a false-discovery
rate) is 0.75; against 0.5, held-out recall is .55 instead of .31 on bgal (precision .61 instead of .63), .64 instead
of .55 on set C (held out) and .83 instead of .78 on 10081.

### Downstream (held out): Extract at 1.6 Å/px, Class2D, classes judged by the truth

Recall = true particles inside good classes / all true; purity = share of the picks in good classes; map = Refine3D of
the good classes from a 30 Å low-passed reference, 12 iterations (box-limited: T20S and bgal sit near Nyquist, so the
resolution separates arms little).

| set | arm | picks | recall | purity | map (A) |
|---|---|---|---|---|---|
| bgal | DeepPick net, 1000 picks | 3,407 | **.89** | .81 | 3.79 |
| | Topaz, same 1000 picks | 5,314 | .73 | .50 | 3.93 |
| | Topaz, same count (1.5x truth) | 3,367 | .89 | .85 | 3.84 |
| | general (no picks) | 3,039 | .77 | .79 | 3.89 |
| | Topaz pretrained | 4,103 | .40 | .38 | 4.31 |
| | route from 2D | 2,542 | .52 | .66 | 4.08 |
| | automatic blob / baseline blob | 1,086 / 2,286 | .28 / .52 | .78 / .72 | 6.64 / 4.25 |
| set C (held out) | DeepPick net, 1000 picks | 17,751 | .71 | .38 | 7.37 |
| | route from 2D | 8,730 | **.72** | .73 | 7.20 |
| | Topaz, same 1000 picks | 26,608 | .69 | .26 | 7.73 |
| | Topaz pretrained | 11,704 | .63 | .53 | 7.92 |
| | general (no picks) | 5,637 | .39 | .63 | 7.73 |
| | automatic blob / baseline blob | 5,978 / 33,655 | .51 / .60 | .74 / .18 | 7.73 / 7.04 |
| 10081 | DeepPick net, 1000 picks | 34,302 | **.89** | .66 | 5.67 |
| | Topaz, same 1000 picks | 44,867 | .87 | .53 | 5.67 |
| | route from 2D | 22,080 | .84 | **.97** | 5.89 |
| | general (no picks) | 27,909 | .79 | .70 | 5.67 |
| | Topaz pretrained | 40,218 | .78 | .58 | 5.89 |
| | automatic blob / baseline blob | 29,870 / 101,193 | .72 / .74 | .61 / .20 | 5.67 / 6.12 |

T20S (tune set): DeepPick net 1000 picks .90 / .95, route .77 / .95, Topaz 1000 picks .67 / .30, automatic blob .54 / .69,
Topaz pretrained .35 / .43, baseline blob .32 / .28; maps all 3.47 Å (Nyquist).

The automatic 2D selection (`autoselect`) is a noisy gauge on these small sets (T20S: 3 - 5 of 30 classes kept whatever
the picks), so the table uses classes judged by the truth; the automatic numbers are in the JSON files.

### Conclusions

- With picks to learn from, the DeepPick network is at least as good as Topaz trained on the same picks on the three
  held-out sets run downstream (bgal, set C, 10081): equal or higher recall in good classes, cleaner classes,
  the same or a better map; on 10345 its pick-level AP is higher (.76 against .67). At Topaz's own threshold it
  over-picks (2.3 - 4.0x the truth; on 10345 3.5x, at precision .28 against the DeepPick network's .64); at the same count
  (1.5x truth) Topaz ties on bgal.
- Without picks, the general model has higher recall than Topaz's pretrained model on bgal and 10081, lower on set C (.39 vs .63
  recall), and fails on 10345 (AP .26 against Topaz's pretrained .44; size and defocus are inside its training
  range, the cause is not known); Topaz's pretrained model does better there (AP .44). Run the route from 2D (or give hand picks) for real work.
- The automatic blob threshold keeps ~1x the truth with twice the baseline blob's precision (purity .61 - .78 vs .18 - .72); it is
  too strict on some sets (bgal 0.5x, the C3 set 0.13x) and recall in good classes is then lower than the
  baseline blob's. All pickers fail on the C3 set (weak truth: a 6.6 Å C1 set).
- Speed: the DeepPick net ~0.1 s per micrograph with reading (DeepPick 150 micrographs of set C 23 s), training 1-3 min on an
  RTX 5090 (peak 2 - 4 GB); Topaz extract 0.04 - 0.35 s per micrograph. Automatic blob 15 - 100 ms per micrograph.

### Region map (zone detection)

Trained on correctly oriented labels. Held out at the default P(ice) >= 0.05: true
particles kept 100 / 100 / 99.0 / 100 % (10081 / 10345 / set C (held out) / bgal), picks removed 0.0 / 0.0 / 2.5 / 0.1 %. Weights trained on mirrored labels,
on the same sets: 10081 94.9 % kept for 16 % removed (no better than chance against CryoPPP's excluded). On by default for Pick and DeepPick on cryo-EM, off on stain and filaments. Overlay and limit on the Pick /
DeepPick / TemplateMatch pages ("Show regions", "Lowest P(ice)", Apply to all keeps the limit).

### Laplacian of Gaussian (Pick `blob_shape` log)

Pick's `blob_shape` log follows RELION's LoG autopick: the binned, phase-flipped micrograph filtered with the
scale-normalised LoG at diameters `diameter_a` to `diameter_max_a` (default 1.25 x), best scale per pixel, score in
robust sd (median / MAD), peaks over position, default threshold 2.0, optional `upper_threshold`. Range and threshold
chosen on the tuning sets; arm `log` with the automatic blob arm's filters (inside, region map, local std / mean).

Pick level, test halves, match radius 0.25 x diameter (AP over all candidates; recall at 1 x / 1.5 x the truth's count
of the pooled ranking; kept = at the picker's own threshold):

| set | LoG AP | r@1x / r@1.5x | LoG kept | auto blob AP | r@1x / r@1.5x | auto blob kept | baseline blob AP |
|---|---|---|---|---|---|---|---|
| t20s (tune) | .21 | .38 / .47 | 0.91x R .36 P .40 | .54 | .58 / .76 | 1.04x R .60 P .58 | .45 |
| set C (tune) | .40 | .51 / .65 | 1.80x R .74 P .41 | .49 | .50 / .62 | 1.02x R .55 P .54 | .40 |
| 10017 (tune) | .48 | .65 / .78 | 0.95x R .64 P .68 | .58 | .67 / .82 | 0.65x R .49 P .75 | .13 |
| 10005 (tune) | .35 | .47 / .59 | 1.46x R .59 P .40 | .52 | .54 / .64 | 0.69x R .46 P .66 | .19 |
| **bgal** | **.58** | .68 / **.90** | 0.96x R .67 P .69 | .50 | .60 / .79 | 0.48x R .30 P .63 | .49 |
| **set C** (held out) | .40 | .53 / .67 | 1.74x R .74 P .42 | .51 | .52 / .64 | 0.89x R .54 P .61 | .39 |
| **10081** | **.49** | .61 / .86 | 2.13x R .91 P .43 | .42 | .52 / .75 | 1.53x R .77 P .51 | .33 |

The set C comparison project (the 150 test micrographs; a pick counts if a truth particle lies within 75 Å = half the diameter, not one-to-one): LoG 11,727 picks (78 per
micrograph), P .44 / R .78 (random positions at the same count .09); auto blob 6,501, P .60 / R .58 (.11); at
matched counts (best k x truth per micrograph) LoG / auto blob / general DeepPick / Topaz trained: 1x .63 / .62 / .67 /
.70 recall, 1.5x .79 / .75 / .82 / .86. bgal at 75 Å: LoG P .71 R .68 (random .29), auto blob P .68 R .33; 1.5x
recall .92 vs .87 (DeepPick general .92, Topaz trained .95).

- LoG has a higher AP than the automatic blob on bgal and HCN1 (AP +.08 / +.07) and at matched counts on set C (held out) within 75 Å, and is worse
  on T20S (AP .21 vs .54: dense, ring-like top views and elongated side views; candidates reach only 48 % of the truth),
  10017 / 10005 and set C at 0.25 x diameter (its centres are coarser: AP on set C .40 vs .51 at
  37.5 Å, the same at 75 Å). The trained networks have a higher AP than LoG on every set where both were run. LoG is not the default.
- Scales below the diameter fire on the particle's edge (the phase-flipped image has little low-frequency contrast):
  0.6 - 1.0 x AP .01 - .58 on the tuning sets; 1.0 - 1.25 x and 1.0 - 1.5 x tie (mean .367 / .368).
- The automatic blob's null (a phase-randomised copy) does not set a LoG threshold: a linear filter's peaks on the copy
  are as tall as the particles' (thresholds at 50 % false peaks z 4.6 - 14 on set C (held out), 0.05 x truth kept). A fixed z
  of 2 keeps 0.9 - 1.8 x the truth on the tuning sets, but it also picks empty ice (white noise: peak median z 2.1).
- `upper_threshold` (RELION's upper threshold) changed nothing measurable once the region map and the local std / mean
  filters run (upper z 6 - 15: kept -0 - 3 %, precision +-0.01 on all eight sets; z 6 cut recall on 10081 from .91 to .69).
- Speed (RTX 5090, 40 test micrographs already on the GPU at <= 4 Å/px, warm): LoG 2.8 / 3.5 / 4.7 / 7.6 ms per
  micrograph on set C (held out) / bgal / 10081 / T20S (4 scales, binned to diameter / 16), the automatic blob with its shape
  chosen 9.4 / 9.3 / 21 / 26 ms; peak GPU memory 46 - 269 MB (the micrograph included). CPU 17 - 65 ms; 0.6 s per micrograph for the whole Pick job on the CPU with the region map.

### Automatic blob threshold: the excess rule

The automatic blob kept 0.85 - 1.4 x the truth on the tuning sets, and on the β-galactosidase tutorial (EMPIAR-10204,
24 movies) 3,980 picks found about half of the particles a disk pick had refined. Raising the null-peak ratio does not
work: at a ratio >= 1 the rule keeps every peak of an empty micrograph (2.5 - 9.6 x the truth on phase-randomised
copies). The threshold is the lower of the ratio rule (0.75) and an excess rule: E = the largest margin by which the real peaks above a score outnumber the null copy's,
counted only where that margin is at least 3 x sqrt(R + N); the best k x E peaks are kept (the keep factor k,
4). E is a lower bound
on the particle count (about 0.35 x the truth on 10017: the null keeps the particles' power), so it is scaled up. On an
empty or sparse micrograph E is not significant and the ratio rule decides alone. Shape vote unchanged.

The keep factor was chosen on the tuning sets (3, 3.5, 4, 5) and frozen before the held-out sets were scored. Test halves
(odd micrographs), match radius 0.25 x diameter, kept = after the region and local-statistics filters. Empty = the same
micrographs phase-randomised (picks per truth, micrographs with any pick):

| set | ratio 0.75 alone: kept, R, P | keep 4: kept, R, P | empty, both |
|---|---|---|---|
| t20s (tune) | 1.42x .745 .526 | 2.20x .886 .403 | 0.007x, 5 / 9 |
| 10017 (tune) | 0.85x .615 .725 | 1.43x .799 .559 | 0.044x, 38 / 42 |
| 10005 (tune) | 1.02x .560 .548 | 1.61x .656 .407 | 0.070x, 11 / 14 |
| set C (tune) | 1.41x .624 .443 | 2.66x .783 .294 | 0.43 / 0.47x, 37 / 50 |
| **bgal** | 0.90x .554 .613 | 1.16x .664 .572 | 0.098x, 10 / 12 |
| **set C** (held out) | 1.24x .635 .512 | 2.66x .784 .294 | 0.29 / 0.30x, 116 / 150 |
| **10081** | 1.71x .826 .484 | 4.05x .904 .223 | 0.18x, 134 / 150 |

AP is unchanged (same ranking). The empty-micrograph numbers are those of the ratio rule (identical but for our
own sets, where the excess rule adds 1 - 10 %): the change does not pick more on empty ice. Keep 3 / 3.5 / 5 on the tuning
sets: recall .61 - .80 / .63 - .86 / .69 - .92 at 1.1 - 2.1 / 1.3 - 2.4 / 1.8 - 3.3 x the truth.

Downstream (Extract at 1.6 Å/px, Class2D K50, one seed; a class is good when >= 50 %
of its particles lie on the truth). Recall = true particles in good classes / all true; purity = share of the picks in
good classes; the truth share inside good classes stayed .65 - .83 in every arm. T20S was not run (its full-size
micrographs are gone).

| set | ratio 0.75: picks, recall, purity | keep 3 | keep 4 | keep 5 |
|---|---|---|---|---|
| 10017 (tune) | 19,937 .572 .822 | 24,995 .639 .753 | 33,269 .701 .626 | 41,640 .750 .552 |
| 10005 (tune) | 2,628 .402 .517 | 3,173 .461 .510 | 4,142 .461 .364 | 5,167 .379 .221 |
| set C (tune) | 3,178 .531 .505 | 4,681 .533 .352 | 6,008 .626 .312 | 7,336 .618 .254 |
| **bgal** | 2,031 .469 .733 | 2,089 .515 .790 | 2,605 **.611** .805 | - |
| **set C** (held out) | 8,319 .560 .587 | 13,708 .629 .405 | 17,859 **.712** .369 | - |
| **10081** | 33,430 .753 .569 | 59,284 .820 .361 | 79,185 **.840** .279 | - |

Keep 4 raises the good-class recall on all three held-out sets (+.09 to +.15). Held-out mean: ratio rule .594, keep 3
.655, keep 4 .721. The purity falls (2D classification has to remove more junk), and on 10081 the pick count exceeds
2.5 x the truth (4.05 x): there E is close
to the true count and the factor 4 over-shoots. `autoselect` kept every class on bgal and 10081, so its selection does
not remove the extra junk on those sets.

β-galactosidase tutorial (24 movies of EMPIAR-10204, the chain Pick → Extract → Class2D K50 → Select auto ->
InitialModel D2 → Refine3D D2, same settings and GPU; against the 4,452 particles of the RELION tutorial's refined set,
within 37.5 Å):

| arm | picks | recall / precision | good-class recall, purity | Refine3D |
|---|---|---|---|---|
| automatic, ratio 0.75 | 3,980 | .532 / .595 | .447 .716 | 3.16 Å (3,944 particles) |
| automatic, keep 4 | 5,100 | .632 / .552 | .518 .675 | **3.09 Å** (5,028) |
| disk (`blob_shape` disk) | 5,191 | .621 / .532 | .530 .659 | 3.11 Å (3,707) |

The shape vote chose disk 0.4 there (5 of 8 micrographs); the disk arm and keep 4 reach the same recall against the
RELION set, so the threshold, not the shape, was the tutorial's loss. The vote does cost recall elsewhere (recall of the
pooled ranking at 1.5 x the truth, 0.25 x diameter, voted vs best shape): bgal disk 0.4 .78 vs disk 0.6 .89, 10081
disk 0.4 .75 vs disk 0.8 .86, 10017 disk 0.4 vs disk 0.6 AP .58 vs .63 (at 0.5 x diameter .90 vs .91); 10345 and set C
tie. The shape vote is the same in both arms. Speed: one more
sort per micrograph, no measurable change (t20s 115 ms, 10017 30 ms per micrograph including the shape scores).

### Empty micrographs: a noise-copy check, a warning

On set E the automatic blob kept 350 - 460 picks on each of 41 micrographs without particles, whose CTF fit
failed (5,433 picks); on these micrographs the real peak count is ~15 % above the copy's, which the excess rule reads
as particles. Rule tried: K phase-randomised copies, and when fewer than M of the micrograph's peaks lie above
every copy's highest peak, keep only those. Picks after the Pick job's region and contrast filters; true hits within
0.25 x the diameter (one RTX PRO 4000 Blackwell). Synthetic noise (white and
low-frequency, 120 micrographs at 100 / 160 / 250 Å) had 0 picks with the filters before and after.

| set (micrographs) | before: picks, true | K4 M1 | K4 M3 | K8 M3 |
|---|---|---|---|---|
| set E empty (41) | 5,433, - | 1,799 | 179 | 63 |
| bgal (24) | 5,060, 2,845 | 5,060, 2,845 | 4,461, 2,487 | 4,210, 2,319 |
| set C, held-out micrographs (300) | 37,626, 10,713 | 36,125, 10,235 | 33,255, 9,579 | 31,184, 8,867 |
| set C, tuning micrographs (100) | 11,475, 3,616 | 10,789, 3,409 | 9,355, 3,110 | 8,784, 2,958 |
| 10017 (84) | 69,409, 39,438 | unchanged | 68,371, 38,733 | 67,234, 37,959 |
| 10005 / 10345 / 10081 / T20S | | unchanged | -2 / -3 / 0 / 0 true | |

The removed picks were true as often as the kept ones (set C, held out, K4 M3: 26 % vs 28 %; bgal 60 % vs 56 %), and
the rule emptied micrographs with real particles (bgal: 2 micrographs of ~200; set C: flagged micrographs had 5 -
160 curated particles, median 14). It is therefore a per-micrograph warning, not a threshold: K4 M1 (no candidate
above every copy) flags 25 of 41 empty micrographs of set E, 0 of bgal / T20S / 10005 / 10017 / 10081 / 10345, 21 of 300
and 7 of the 100 tuning micrographs of set C (median 9 and 19 curated particles), and ~80 % of noise micrographs (the chance
1 - 1/5). Restricting both counts to the region filter's pickable area did not help (set E's empty micrographs: 806 picks at K4 M3).

### The noise draw: 8 copies per micrograph

The automatic threshold compares each micrograph's peaks with those of a phase-randomised copy. When
every micrograph's copy is drawn from the same seed, the same random phases give nearly the same copy of every
micrograph, so one draw moves every threshold of a job the same way. Measured over 20 draws on six sets with reference
particles (first <= 60 micrographs, binned to <= 4 Å/px; a Pick job's shape vote, filters and floors): the half range
of the job's picks, (max - min) / 2 / median, with one or 8 copies drawn with the same seed for every micrograph, and
with 1, 4 or 8 copies drawn per micrograph (seed from the micrograph's name). Picks and F1 at d/2: mean of the 20 draws,
one shared copy / 8 copies per micrograph. One RTX PRO 4000 Blackwell; scripts/blob_null_copies_eval.py,
records/data/blob-null-copies.json.

| set (micrographs) | shared 1 | shared 8 | own 1 | own 4 | own 8 | picks | F1 |
|---|---|---|---|---|---|---|---|
| EMPIAR-10204 (24) | 14.8 % | 10.8 % | 4.4 % | 9.6 % | 1.9 % | 5,027 / 4,651 | 0.677 / 0.653 |
| EMPIAR-10005, CryoPPP (29) | 14.4 % | 2.8 % | 2.4 % | 1.6 % | 0.8 % | 8,884 / 8,779 | 0.567 / 0.569 |
| EMPIAR-10017, CryoPPP (60) | 0.9 % | 0.4 % | 0.4 % | 0.3 % | 0.2 % | 44,183 / 44,155 | 0.798 / 0.798 |
| EMPIAR-10081, CryoPPP (60) | 0.5 % | 0.3 % | 0.4 % | 0.2 % | 0.2 % | 20,398 / 20,330 | 0.379 / 0.380 |
| EMPIAR-10345, CryoPPP at 1.345 Å/px (60) | 7.8 % | 2.2 % | 1.9 % | 1.7 % | 1.3 % | 11,176 / 10,858 | 0.455 / 0.463 |
| set C (60) | 9.6 % | 3.7 % | 3.8 % | 2.2 % | 2.4 % | 4,543 / 4,372 | 0.597 / 0.608 |

On beta-galactosidase the vote between the disks of 0.4 and 0.6 of the radius is close: with one shared copy it chose
0.6 in 5 of 20 draws (F1 0.733 against 0.659 with 0.4), with 4 copies per micrograph in 2 of 20, with 8 per micrograph
in none (and in none of 40 draws of the first 8 micrographs alone). Its F1 at 8 copies, 0.653, is against 0.659 for the
earlier draws that chose 0.4: the pooled copies keep 4 % fewer picks, because one copy's random excess raised $E$. A
vote by the summed per-shape counts of the 8 micrographs instead of the majority flipped more often (10 of 40 draws at
one copy). Time per micrograph of the blob step (RTX PRO 6000 Blackwell Max-Q, one copy / 8;
scripts/blob_null_copies_time.py): after the vote 13 - 38 / 22 - 65 ms, on the 8 voting micrographs (six shapes) 34 - 97
/ 110 - 323 ms: a job takes 9 - 27 ms longer per micrograph, plus 0.6 - 1.8 s for the 8 voting micrographs together. The
default is 8 copies drawn per micrograph (`picking.BLOB_NULL_COPIES`); the noise-copy warning uses the first 4 of
them.

### The shape vote: summed evidence

The automatic blob chooses one of six shapes from a job's first 8 micrographs. A majority vote, each micrograph voting
for the shape with the most peaks, one diameter apart, above the score at which the noise copies' peaks are a quarter
of the real ones, on the beta-galactosidase tutorial (EMPIAR-10204, 24 micrographs)
chose the disk of 0.4 of the diameter, whose picks sit on the lobes of the particle.

`scripts/blob_shape_eval.py` (record: records/data/blob-shape-vote.json): 35 EMPIAR entries with deposited particle positions (the first 40 micrographs with
deposited particles of each, fewer where the entry has fewer; 10204 with the RELION tutorial's particles). Every shape
is picked alone, as a Pick job would with that shape (noise floor, score floor, region map, contamination filters, the
automatic threshold); the first 8 micrographs vote, the others are scored: recall of the deposited particles within a
quarter and a half of the diameter (one-to-one, greedy by distance) and the median distance of the matched picks.
Loss = the recall of each entry's best shape less that of the chosen one.

| vote | mean loss, d/4 | mean loss, d/2 | largest loss, d/4 | entries losing > 0.05 |
|---|---|---|---|---|
| count, majority | 0.026 | 0.028 | 0.27 (10204) | 5 |
| evidence, summed (the job's rule) | 0.009 | 0.008 | 0.09 (11183) | 2 |

Evidence of a shape on a micrograph: the largest, over score levels, of (real peaks - noise peaks per copy) /
sqrt(real + noise + 1). The sums over the 8 micrographs choose. Entries whose shape changed (recall d/4, d/2, median
distance; 28 entries keep their shape):

| entry | count, majority | evidence, summed |
|---|---|---|
| 10204 | disk 0.4: 0.551, 0.617, 24.5 Å | disk 0.6: 0.819, 0.827, 10.1 Å |
| 10184 | ring 0.5: 0.285, 0.432, 13.2 Å | disk 0.6: 0.454, 0.691, 12.9 Å |
| 10387 | disk 1.0: 0.143, 0.271, 34.4 Å | ring 0.5: 0.284, 0.470, 30.1 Å |
| 10590 | ring 0.5: 0.624, 0.788, 29.4 Å | disk 0.4: 0.665, 0.820, 33.3 Å |
| 10081 | disk 0.4: 0.951, 0.979, 16.4 Å | disk 0.6: 0.954, 0.977, 11.2 Å |
| 11057 | ring 0.5: 0.470, 0.530, 11.6 Å | disk 0.8: 0.470, 0.503, 11.7 Å |
| 10028 | disk 0.8: 0.996, 0.996, 24.8 Å | ring 0.5: 0.992, 0.997, 26.3 Å |

Noise draws (`scripts/blob_null_copies_eval.py --rule`, 12 of the entries, 40 micrographs, 10 draws of the noise
copies, all micrographs scored): within one shape the recall's standard deviation over draws is 0.000 to 0.005. The
count vote changed its shape with the draw on 10081 (5 : 5), 10387 (2 : 4 : 4), 10590 (8 : 2) and 11057 (8 : 1 : 1);
the summed evidence chose one shape in 10 of 10 draws on 10081, 10387 and 10590 and in 9 of 10 on 11057, 10216, 11183
and 10204. Means over the draws, count then evidence, recall d/2 and d/4: 10204 0.668 / 0.599 -> 0.807 / 0.790; 10184
0.437 / 0.289 -> 0.692 / 0.454; 10387 0.430 / 0.270 -> 0.456 / 0.278; 10590 0.786 / 0.627 -> 0.810 / 0.655; 11057
0.481 / 0.430 -> 0.500 / 0.467; 10081 0.978 / 0.954 -> 0.976 / 0.956; 11183 0.576 / 0.474 -> 0.582 / 0.482; 10028 0.995
/ 0.995 -> 0.996 / 0.991; 10216, 10240, 10737, 11056 the same within 0.003. The one entry below its earlier result by
more than the draw spread is 10028 at d/4 (-0.004, with +0.001 at d/2 and 1.5 Å in the median distance of a 280 Å
particle).

Limits. On 10204 the sums of disk 0.6 and disk 0.4 differ by 1.5 %: one draw of ten chose disk 0.4, and no variant
tried separated them further (peaks counted one diameter apart, other exponents of the spread, a floor under each
micrograph's evidence, the majority of the micrographs' evidence, the count above the noise floor, the picks the
threshold keeps, peaks confirmed by another shape). A Pick job's draw is seeded by the micrograph names, so the
tutorial's job chooses disk 0.6 every time. The remaining losses above 0.05 (11183: ring 0.5 for disk 0.8, 0.09;
10387: ring 0.5 for disk 0.4, 0.06) are the same as or smaller than with the majority count. A micrograph of noise alone picked with its
own best shape keeps more noise picks with the summed evidence than with the majority count (one synthetic micrograph: 19 against 8), because the shape with
the largest chance excess is taken; in a job the sums choose, and micrographs with particles carry them. The panel
has none of our own sets and the vote was chosen on this panel: there is no held-out panel for it.

Downstream on the tutorial chain (a cluster node, one RTX 4500 Ada, classes chosen by eye in both runs): disk 0.4 4,744 picks,
18 classes, 3,685 particles kept, Refine3D 3.11 Å from 3,679; disk 0.6 5,774 picks, 23 classes, 4,783 kept, 2.95 Å from
4,774. Any shape can also be set for a job (`blob_shape`).

### Does 2D separate the extra picks? Keep factor 3 - 8

The question was whether 2D classification removes junk cleanly enough to pick more than the truth. Each
level ran the same arm as above (Class2D with the chain's defaults: K 50, `min_per_class` 250). Columns:

- picks R / P: recall and precision of the extracted picks.
- Oracle: the classes whose particles are at least 50 % on the truth (0.25 x diameter). R = true particles kept / all
  true, P = true particles kept / kept.
- Auto: the automatic class selection (kept / all classes). AUC: how well its class score ranks good above junk classes,
  pairs weighted by particles.
- Round 2: a second Class2D (defaults) on round 1's oracle selection, judged by the oracle, and on round 1's automatic
  selection, judged by autoselect.

Precision is bounded by the truth: CryoPPP and refined sets leave out real particles, so the ratio rule's P is the scale.

| set | keep | picks / truth | picks R / P | oracle R / P | auto R / P | AUC | auto classes | round 2 oracle R / P | round 2 auto R / P |
|---|---|---|---|---|---|---|---|---|---|
| **bgal** | ratio | 0.90x | 0.55 / 0.61 | 0.47 / 0.71 | 0.55 / 0.61 | 0.72 | 8 / 8 | 0.47 / 0.71 | 0.55 / 0.61 |
| **bgal** | 3 | 0.93x | 0.57 / 0.61 | 0.52 / 0.70 | 0.57 / 0.61 | 1.00 | 8 / 8 | 0.49 / 0.73 | 0.57 / 0.61 |
| **bgal** | 4 | 1.16x | 0.66 / 0.57 | 0.61 / 0.65 | 0.66 / 0.57 | 0.76 | 10 / 10 | 0.57 / 0.69 | 0.66 / 0.57 |
| **bgal** | 6 | 1.71x | 0.80 / 0.47 | 0.67 / 0.65 | 0.40 / 0.62 | 1.00 | 4 / 15 | 0.64 / 0.66 | 0.37 / 0.64 |
| **bgal** | 8 | 2.18x | 0.85 / 0.39 | 0.63 / 0.65 | 0.25 / 0.68 | 1.00 | 3 / 19 | 0.60 / 0.67 | 0.25 / 0.68 |
| **set C** (held out) | ratio | 1.24x | 0.64 / 0.51 | 0.56 / 0.77 | 0.63 / 0.55 | 0.92 | 30 / 33 | 0.55 / 0.78 | 0.63 / 0.56 |
| **set C** (held out) | 3 | 2.04x | 0.74 / 0.36 | 0.63 / 0.76 | 0.74 / 0.51 | 0.85 | 33 / 50 | 0.62 / 0.78 | 0.74 / 0.52 |
| **set C** (held out) | 4 | 2.66x | 0.78 / 0.29 | 0.71 / 0.73 | 0.78 / 0.40 | 0.82 | 32 / 50 | 0.68 / 0.77 | 0.77 / 0.46 |
| **set C** (held out) | 6 | 3.84x | 0.84 / 0.22 | 0.72 / 0.73 | 0.83 / 0.29 | 0.96 | 34 / 50 | 0.69 / 0.77 | 0.82 / 0.36 |
| **set C** (held out) | 8 | 4.81x | 0.86 / 0.18 | 0.68 / 0.72 | 0.85 / 0.24 | 0.97 | 34 / 50 | 0.66 / 0.74 | 0.84 / 0.33 |
| **10081** | ratio | 1.71x | 0.83 / 0.48 | 0.75 / 0.78 | 0.83 / 0.48 | 0.74 | 50 / 50 | 0.75 / 0.78 | 0.83 / 0.48 |
| **10081** | 3 | 3.03x | 0.90 / 0.30 | 0.82 / 0.75 | 0.90 / 0.30 | 0.97 | 50 / 50 | 0.81 / 0.76 | 0.90 / 0.30 |
| **10081** | 4 | 4.05x | 0.90 / 0.22 | 0.84 / 0.74 | 0.90 / 0.22 | 0.99 | 50 / 50 | 0.82 / 0.76 | 0.90 / 0.22 |
| **10081** | 6 | 6.08x | 0.91 / 0.15 | 0.77 / 0.77 | 0.90 / 0.15 | 1.00 | 48 / 50 | 0.76 / 0.78 | 0.90 / 0.15 |
| **10081** | 8 | 7.87x | 0.91 / 0.12 | 0.75 / 0.77 | 0.75 / 0.73 | 1.00 | 7 / 50 | 0.75 / 0.77 | 0.75 / 0.73 |
| 10017 (tune) | ratio | 0.80x | 0.60 / 0.75 | 0.57 / 0.86 | 0.56 / 0.82 | 0.79 | 35 / 50 | 0.57 / 0.87 | 0.53 / 0.85 |
| 10017 (tune) | 3 | 1.01x | 0.69 / 0.69 | 0.64 / 0.84 | 0.63 / 0.81 | 0.97 | 22 / 50 | 0.64 / 0.86 | 0.56 / 0.84 |
| 10017 (tune) | 4 | 1.34x | 0.78 / 0.58 | 0.70 / 0.83 | 0.72 / 0.80 | 0.95 | 25 / 50 | 0.70 / 0.86 | 0.69 / 0.82 |
| 10017 (tune) | 6 | 2.01x | 0.84 / 0.42 | 0.75 / 0.81 | 0.77 / 0.77 | 0.99 | 22 / 50 | 0.74 / 0.82 | 0.74 / 0.81 |
| 10017 (tune) | 8 | 2.48x | 0.86 / 0.35 | 0.78 / 0.80 | 0.79 / 0.77 | 1.00 | 17 / 50 | 0.76 / 0.83 | 0.75 / 0.81 |
| set C (tune) | ratio | 1.41x | 0.62 / 0.44 | 0.53 / 0.75 | 0.61 / 0.50 | 0.92 | 10 / 12 | 0.53 / 0.75 | 0.61 / 0.50 |
| set C (tune) | 3 | 2.08x | 0.72 / 0.35 | 0.53 / 0.73 | 0.72 / 0.45 | 0.67 | 14 / 18 | 0.51 / 0.76 | 0.71 / 0.50 |
| set C (tune) | 4 | 2.66x | 0.78 / 0.29 | 0.63 / 0.75 | 0.76 / 0.44 | 0.71 | 16 / 24 | 0.63 / 0.75 | 0.76 / 0.47 |
| set C (tune) | 6 | 3.80x | 0.83 / 0.22 | 0.66 / 0.71 | 0.82 / 0.30 | 0.67 | 24 / 34 | 0.65 / 0.74 | 0.81 / 0.34 |
| set C (tune) | 8 | 4.80x | 0.85 / 0.18 | 0.68 / 0.67 | 0.83 / 0.26 | 0.82 | 25 / 43 | 0.66 / 0.71 | 0.82 / 0.33 |

Reading the table:

- **2D separates.** The oracle's precision stays within .06 of the ratio rule's at every keep, while the picks' precision
  falls 3 - 6 fold (10081 keep 8: picks .12, oracle classes .77). The oracle's recall peaks at keep 4 - 6 on bgal,
  held-out set C and 10081, and falls at keep 8: with K fixed at 50, the junk takes classes from the
  particles. On the two tuning sets it still rises at keep 8 (10017 .78 at
  2.5 x the truth, set C (tune) .68). Held-out mean oracle recall, ratio rule / 3 / 4 / 6 / 8:
  .59 / .66 / .72 / .72 / .69.
- **A second round adds nothing.** Round-2 oracle recall is .00 - .06 lower and its precision .00 - .04 higher than
  round 1's.
- **Autoselect is the weak link.** Its score ranks the classes well (AUC .67 - 1.00, median .95 over 25 runs), but its Otsu split
  often finds no junk group:
  - On 10081 it keeps 48 - 50 of 50 classes from the ratio rule to keep 6, so its precision is the picks' (.48 down to
    .15).
  - Where the junk is a large group the split works: 10081 keep 8 kept 7 of 50 classes, R .75 / P .73 (the oracle
    gives .75 / .77), and 10017 kept 22 - 35 classes at P .77 - .82.
  - On bgal it does the opposite at keep 6 - 8: it keeps 3 - 4 of 15 - 19 classes, R .25 - .40.
  - A second automatic round does not repair any of these.

Maps: Refine3D from the reference map alone (30 Å start, 12 iterations, pad 2, symmetry D2 / C4), from the oracle
selection (round 1) and the automatic route (round 2). Map-model FSC is measured against 6CVM / 5U6O docked into each
job's half-map average, with the band mean taken over 6 - 3.6 Å for bgal and 8 - 4.5 Å for 10081. bgal sits near
Nyquist at 1.6 Å/px (3.2 Å).

| set | keep | selection | particles | FSC 0.143 (Å) | map-model FSC 0.5 (Å) | map-model band |
|---|---|---|---|---|---|---|
| **bgal** | ratio | oracle (round 1) | 1,489 | 3.35 | 3.40 | 0.813 |
| **bgal** | ratio | auto (round 2) | 2,031 | 3.34 | 3.35 | 0.834 |
| **bgal** | 4 | oracle (round 1) | 2,097 | 3.29 | 3.32 | 0.846 |
| **bgal** | 4 | auto (round 2) | 2,605 | 3.25 | 3.32 | 0.851 |
| **bgal** | 6 | oracle (round 1) | 2,297 | 3.27 | 3.32 | 0.851 |
| **bgal** | 6 | auto (round 2) | 1,291 | 3.47 | 3.52 | 0.782 |
| **bgal** | 8 | oracle (round 1) | 2,182 | 3.33 | 3.34 | 0.844 |
| **10081** | ratio | oracle (round 1) | 19,016 | 5.84 | 4.32 | 0.651 |
| **10081** | ratio | auto (round 2) | 33,430 | 6.32 | 5.75 | 0.545 |
| **10081** | 4 | oracle (round 1) | 22,104 | 4.94 | 4.32 | 0.665 |
| **10081** | 4 | auto (round 2) | 79,185 | 7.08 | 6.70 | 0.433 |
| **10081** | 6 | oracle (round 1) | 19,375 | 4.63 | 4.33 | 0.658 |
| **10081** | 6 | auto (round 2) | 117,450 | 8.50 | 7.22 | 0.368 |
| **10081** | 8 | oracle (round 1) | 19,095 | 5.30 | 4.32 | 0.665 |
| **10081** | 8 | auto (round 2) | 20,161 | 5.45 | 4.38 | 0.644 |

With a good class selection the extra picks help: compared with the ratio rule, the band rises .813 → .844 - .851 on
bgal and .651 → .658 - .665 on 10081. With autoselect they hurt wherever it keeps every class: on 10081 the band falls
.545 → .433 (keep 4, 79,185 particles, 22 % on the truth) and .368 (keep 6). On bgal keep 4 still gains (.834 → .851),
and keep 6 loses (.782: autoselect kept 4 classes).

Conclusion: 2D classification separates the extra picks cleanly up to keep 4 - 6 (2 - 6 x the truth). Keep 8 loses
recall on three of the five sets, and keep 6 is no better than keep 4 on the held-out mean, so the keep factor is 4. Overpicking pays only with a good
class selection, and Select's default mode (wait) leaves that choice to the user. The automatic selection is not good
enough for it: on 10081 the ratio rule's automatic route (map-model band .545) beats keep 4's (.433). The next section describes the automatic selection's split.

### Autoselect's split

The class score was left as it is: it ranks the classes well, and only the split failed. The split has two parts:


- **The minority rule.** When the classes above Otsu's split hold a minority u of the particles, the split needs a
  separation of only 4 x (0.4 + 0.6 u) instead of 4, with at least 3 classes above it. In a clean round the classes
  below the split are a tail (u .88 - .96 on the clean second rounds). In an overpicked round the junk holds most of the
  particles (u .13 - .45) and lies only 2.6 - 3.8 from the good classes: on 10081 its resolution is worse but its
  contrast is the same.
- **The join.** Classes below the split join the kept group when they lie nearer it in (log resolution / 0.15,
  contrast / 0.5), with a margin of 0.5 and at most 3 passes. Distance is a linear discriminant (pooled variances, the
  particle shares as priors) or, while the kept group has 5 or fewer classes, the plain distance. Classes are only
  added, and the kept group must keep the higher mean score. On bgal at keep 6 - 8 Otsu kept the 3 - 4 classes with
  the best resolution and left below the split views at the junk's resolution that have the top classes' contrast.

Tuning used 10017, set C (tuning) and 10081; bgal and set C (held out) were held out. Gaussian
mixtures on the score (≤ .834), Otsu always (.876 round 1, but .867 on clean rounds) and other margins were tried. The
plateau is wide on the tuning sets: slope 0.2 - 0.45, 3 - 6 classes, and margins 0 - 0.5 all score within .005. The
held-out strips were seen while the form of the join was chosen, so the held-out numbers are not fully blind.

F1 of the kept particles relative to the oracle's on the tuning sets, mean (worst run):

| round | Otsu alone | with the split |
|---|---|---|
| 1 (picks) | .792 (.34) | .889 (.59) |
| 2, on the oracle's selection (a clean round) | .990 | .989 |
| 2, on the automatic selection | .799 | .894 |

Round 1, runs whose selection changed (classes kept, R / P; the oracle's R / P in brackets):

| set | keep | Otsu alone | with the split |
|---|---|---|---|
| bgal | 6 | 4 / 15, .40 / .62 | 7 / 15, .66 / .65 (.66 / .65) |
| bgal | 8 | 3 / 19, .25 / .68 | 7 / 19, .55 / .65 (.63 / .65) |
| 10081 | 3 | 50 / 50, .90 / .30 | 7 / 50, .43 / .78 (.82 / .75) |
| 10081 | 4 | 50 / 50, .90 / .22 | 14 / 50, .84 / .69 (.84 / .74) |
| 10081 | 6 | 48 / 50, .90 / .15 | 8 / 50, .77 / .73 (.77 / .77) |
| set C (held out) | 3 | 33 / 50, .74 / .51 | 14 / 50, .50 / .67 (.63 / .76) |
| set C (held out) | 4 | 32 / 50, .78 / .40 | 14 / 50, .59 / .60 (.71 / .73) |
| set C (held out) | 6 | 34 / 50, .83 / .29 | 7 / 50, .44 / .74 (.72 / .73) |
| set C (held out) | 8 | 34 / 50, .85 / .24 | 8 / 50, .51 / .67 (.67 / .72) |
| set C (tuning) | 3 | 14 / 18, .72 / .45 | 9 / 18, .66 / .65 (.53 / .73) |

Other runs keep the same classes, or 2 - 3 more (10017 at the ratio rule). The ratio-rule runs of 10081, bgal
and our own sets are unchanged. The split trades recall for precision where Otsu alone kept everything. On
set C (held out) it ends nearer the oracle's precision than its recall. 10081 keep 3 keeps only 7 classes
(R .43).

Maps on the automatic route (round-1 auto, then Class2D with defaults, then round-2 auto), with the Refine3D and
map-model settings above:

| set | keep | Otsu alone: particles, FSC 0.143, band | with the split: particles, FSC 0.143, band | oracle band |
|---|---|---|---|---|
| bgal | 6 | 1,291, 3.47 Å, .782 | 1,818, 3.36 Å, .830 | .851 |
| bgal | 8 | 820, 3.77 Å, .669 | 1,703, 3.36 Å, .817 | .844 |
| 10081 | 4 | 79,185, 7.08 Å, .433 | 23,933, 5.41 Å, .636 | .665 |
| 10081 | 6 | 117,450, 8.50 Å, .368 | 19,521, 6.04 Å, .636 | .658 |
| 10081 | 3 | 59,284, 6.96 Å, .490 | 10,888, 6.16 Å, .560 | not run |

On 10081 the automatic routes at keep 3 - 6 with this split beat the ratio rule's (.545), and keep 4 - 6 come within .03 of the
oracle. The second automatic round of 10081 keep 4 keeps all 50 classes, which is right for a clean round.

Seventeen Select jobs with classes chosen by hand, in projects of our own sets, served as a check. Their mean
F1 is .930 with the split against .924 without it (worst .735 for both rules). The largest change is a Select of
set C: it keeps 23 instead of 48 classes, with P .755 → .982, R 1.0 → .778 and F1 .861 → .868. F1 also rises
on the C3 set (.958 → .990) and on two other Selects of set C (.939 → .943, .888 → .900); the other Selects are
unchanged.

### Not validated

cryoSPARC Blob Picker (not run, above); negative stain only on simulated images (no stain set with truth); the dashboard overlay was checked in one browser (Chromium) on one project; the route from 2D used
truth-judged classes as the user's selection; maps at 1.6 Å/px with a short refinement are a coarse gauge.

## Trained-picker experiments

Question: when DeepPick is trained on a data set's own particles (the route a user takes; the shipped general model is
not the subject here), does any of six changes give better picks? Each arm changes one thing and is compared with the
trained DeepPick on the same positives, the same training budget and the same held-out scoring. DeepPick's code and
defaults were not changed for these experiments.

**Protocol.** Training on the even micrographs of a set, scoring on the odd ones (same metrics as above: AP over all
candidates, match radius 0.25 x diameter; recall R and precision P of the picks kept at the network's own threshold).
Positives = n particles drawn at random from the curated truth of the even micrographs, n = 50, 200, 1000 or all; two
draws per level (draw d also seeds the training), so every cell is the mean of two networks with the min - max range
in brackets. Baseline = DeepPick's training as the job runs it: a new U-Net, 3000 steps, batch 16, crop
128, AdamW 1e-3 one-cycle, BCE with unlabelled pixels as background, 10 % of the positives held back to set the
threshold (95 % of their scores). The script repeats that code with hooks; with the hooks at their defaults it gives
the same numbers (calling `fine_tune` itself at n = 1000, draw 0: AP .782 / .770 / .814 / .732 on bgal /
10017 / 10081 / set C, equal to the script's baseline). Retraining one network on another GPU of the
same model moved AP by at most 0.002. Sets: set C (held-out part, 300 micrographs), EMPIAR-10017 (beta-gal, dense,
84), and as controls bgal (EMPIAR-10204, 24; its truth comes from Topaz picks) and EMPIAR-10081 (HCN1, 300). Truth
particles on the scored (odd) micrographs: 6,707 / 24,794 / 2,245 / 19,572.

**Hardware and time.** One GPU per process, four processes per machine. Training a network took 90 - 120 s (mean
111 s for the baseline; no arm changed it by more than the run-to-run spread); picking 27 - 44 ms per
micrograph for one network, 54 / 78 ms for 2- / 3-network ensembles, 195 ms with 8-fold test-time augmentation.
Self-training adds per round Extract + Class2D: 13 - 21 s on bgal (12 micrographs), 72 - 142 s on the 150-micrograph
sets, then a new network.

**Arms.**

- *pu*: the loss. nnpu = non-negative PU risk (Kiryo et al. 2017) with the class prior = expected
  particles per micrograph (the truth's mean count on the training micrographs, standing in for a user's estimate) x
  positive-disk pixels / usable pixels; ge_bin = Topaz's GE-binomial (1024 unlabelled pixels per batch, slack 1);
  ge_kl = Topaz's GE-KL (slack 10); bce_pu = the baseline's balanced BCE with an nnPU-corrected background whose prior
  counts only the particles not labelled on each micrograph (equal to bce when every particle is labelled).
- *self*: self-training through 2D classes. Round 0 = the baseline on 200 positives; each round picks the training
  micrographs at the network's own threshold, extracts them (4 Å/px micrographs, box from the diameter), runs Class2D
  (K = picks / 200 within 10 - 50), judges the classes by the truth (good: at least half of a class's particles are on
  curated ones; a stand-in for the user's selection), and trains a new network with the good classes' particles as
  positives and the other classes' as negatives. *selfacc* keeps every earlier round's negatives.
- *arch*: center = a heat map of the particle centres as in CenterNet (Zhou et al. 2019; Gaussian sigma 2.4 px at the centres, penalty-reduced focal loss; no
  offset head: the output is at the working pixel, 1/24 of the diameter, finer than the 0.25 x diameter match);
  attn = a 4-head self-attention block (with a depthwise-convolution position term) at the U-Net's 1/16 level, output
  initialised to zero.
- *ens*: 2 or 3 networks on the same positives and held-back split with other training seeds, probabilities averaged.
- *tta*: the 8 rotations / mirrors of each micrograph through the baseline network, probabilities averaged.
- *dn*: the micrograph denoised by Celeris's general Noise2Noise network (3 Å, on the full-size micrograph) as a
  second input channel.

### Results: AP (min - max over the two draws) / kept R / kept P

Loss (pu arm):

| set | positives | bce | nnpu | bce_pu | ge_bin | ge_kl |
|---|---|---|---|---|---|---|
| set C | 50 | 0.610 (0.57-0.65) / 0.89 / 0.31 | 0.542 (0.52-0.57) / 0.79 / 0.43 | 0.609 (0.58-0.64) / 0.89 / 0.30 | 0.556 (0.55-0.56) / 0.81 / 0.40 | 0.611 (0.58-0.65) / 0.86 / 0.41 |
| set C | 200 | 0.694 (0.69-0.70) / 0.92 / 0.32 | 0.710 (0.71-0.71) / 0.87 / 0.47 | 0.697 (0.69-0.71) / 0.92 / 0.32 | 0.653 (0.64-0.66) / 0.90 / 0.36 | 0.699 (0.70-0.70) / 0.90 / 0.42 |
| set C | 1000 | 0.732 (0.73-0.73) / 0.93 / 0.36 | 0.750 (0.74-0.76) / 0.91 / 0.42 | 0.740 (0.74-0.74) / 0.93 / 0.36 | 0.710 (0.70-0.72) / 0.92 / 0.35 | 0.712 (0.71-0.71) / 0.91 / 0.41 |
| set C | all | 0.758 (0.75-0.76) / 0.94 / 0.40 | 0.744 (0.74-0.75) / 0.91 / 0.36 | 0.762 (0.76-0.76) / 0.93 / 0.41 | 0.711 (0.70-0.72) / 0.91 / 0.31 | 0.677 (0.68-0.68) / 0.91 / 0.42 |
| 10017 (dense) | 50 | 0.676 (0.66-0.69) / 0.87 / 0.71 | 0.685 (0.67-0.70) / 0.60 / 0.77 | 0.669 (0.65-0.69) / 0.87 / 0.71 | 0.653 (0.65-0.66) / 0.67 / 0.75 | 0.674 (0.64-0.71) / 0.80 / 0.74 |
| 10017 (dense) | 200 | 0.734 (0.71-0.76) / 0.91 / 0.66 | 0.749 (0.73-0.76) / 0.86 / 0.75 | 0.733 (0.72-0.75) / 0.91 / 0.67 | 0.743 (0.73-0.76) / 0.86 / 0.76 | 0.719 (0.68-0.75) / 0.89 / 0.73 |
| 10017 (dense) | 1000 | 0.770 (0.77-0.77) / 0.91 / 0.69 | 0.767 (0.76-0.78) / 0.87 / 0.76 | 0.772 (0.77-0.77) / 0.92 / 0.69 | 0.761 (0.76-0.76) / 0.88 / 0.76 | 0.765 (0.76-0.77) / 0.90 / 0.73 |
| 10017 (dense) | all | 0.851 (0.85-0.85) / 0.92 / 0.71 | 0.757 (0.76-0.76) / 0.88 / 0.75 | 0.839 (0.84-0.84) / 0.92 / 0.70 | 0.760 (0.75-0.77) / 0.87 / 0.76 | 0.702 (0.70-0.71) / 0.87 / 0.68 |
| bgal | 50 | 0.736 (0.72-0.75) / 0.90 / 0.63 | 0.716 (0.70-0.73) / 0.82 / 0.65 | 0.724 (0.71-0.73) / 0.90 / 0.60 | 0.700 (0.69-0.71) / 0.83 / 0.63 | 0.700 (0.70-0.70) / 0.87 / 0.66 |
| bgal | 200 | 0.738 (0.72-0.76) / 0.93 / 0.59 | 0.752 (0.74-0.77) / 0.87 / 0.67 | 0.707 (0.70-0.71) / 0.92 / 0.59 | 0.782 (0.78-0.79) / 0.86 / 0.69 | 0.716 (0.71-0.72) / 0.91 / 0.61 |
| bgal | 1000 | 0.760 (0.74-0.78) / 0.94 / 0.61 | 0.792 (0.77-0.81) / 0.91 / 0.65 | 0.717 (0.69-0.74) / 0.95 / 0.60 | 0.814 (0.81-0.82) / 0.89 / 0.70 | 0.718 (0.71-0.72) / 0.93 / 0.64 |
| bgal | all | 0.806 (0.80-0.81) / 0.95 / 0.61 | 0.815 (0.81-0.82) / 0.95 / 0.63 | 0.806 (0.80-0.81) / 0.94 / 0.61 | 0.806 (0.81-0.81) / 0.90 / 0.69 | 0.724 (0.72-0.73) / 0.95 / 0.62 |
| 10081 (HCN1) | 50 | 0.604 (0.55-0.66) / 0.92 / 0.49 | 0.649 (0.65-0.65) / 0.69 / 0.64 | 0.606 (0.56-0.65) / 0.92 / 0.50 | 0.641 (0.61-0.67) / 0.77 / 0.62 | 0.634 (0.60-0.66) / 0.92 / 0.55 |
| 10081 (HCN1) | 200 | 0.666 (0.64-0.69) / 0.94 / 0.53 | 0.738 (0.71-0.76) / 0.87 / 0.69 | 0.660 (0.63-0.69) / 0.93 / 0.52 | 0.713 (0.70-0.72) / 0.88 / 0.67 | 0.643 (0.62-0.67) / 0.94 / 0.56 |
| 10081 (HCN1) | 1000 | 0.798 (0.78-0.81) / 0.95 / 0.52 | 0.823 (0.82-0.83) / 0.93 / 0.73 | 0.803 (0.79-0.81) / 0.95 / 0.52 | 0.754 (0.74-0.77) / 0.93 / 0.67 | 0.685 (0.65-0.72) / 0.94 / 0.55 |
| 10081 (HCN1) | all | 0.849 (0.85-0.85) / 0.96 / 0.64 | 0.814 (0.81-0.82) / 0.94 / 0.61 | 0.770 (0.72-0.82) / 0.93 / 0.62 | 0.810 (0.81-0.81) / 0.92 / 0.72 | 0.402 (0.39-0.41) / 0.76 / 0.47 |

training s (mean): bce 111, nnpu 106, bce_pu 90, ge_bin 112, ge_kl 110
picking ms per micrograph (mean): bce 37, nnpu 31, bce_pu 32, ge_bin 31, ge_kl 33


Self-training (r0 = the baseline at 200 positives; one network per draw and round):

| set | positives | r0 | r1 | r2 | r3 |
|---|---|---|---|---|---|
| set C | 200 | 0.694 (0.69-0.70) / 0.92 / 0.32 | 0.750 (0.74-0.76) / 0.91 / 0.45 | 0.738 (0.73-0.75) / 0.89 / 0.46 | 0.754 (0.75-0.76) / 0.89 / 0.50 |
| 10017 (dense) | 200 | 0.734 (0.71-0.76) / 0.91 / 0.66 | 0.786 (0.78-0.80) / 0.86 / 0.79 | 0.703 (0.70-0.70) / 0.81 / 0.75 | 0.722 (0.70-0.75) / 0.80 / 0.78 |
| bgal | 200 | 0.738 (0.72-0.76) / 0.93 / 0.59 | 0.750 (0.72-0.77) / 0.87 / 0.63 | 0.676 (0.66-0.69) / 0.85 / 0.55 | 0.669 (0.66-0.68) / 0.85 / 0.57 |
| 10081 (HCN1) | 200 | 0.666 (0.64-0.69) / 0.94 / 0.53 | 0.809 (0.80-0.82) / 0.90 / 0.77 | 0.655 (0.63-0.68) / 0.87 / 0.66 | 0.807 (0.80-0.82) / 0.89 / 0.78 |
training s (mean): r0 118, r1 117, r2 117, r3 117
picking ms per micrograph (mean): r0 44, r1 34, r2 34, r3 33

Self-training with the negatives of every earlier round kept:

| set | positives | r0 | r1 | r2 | r3 |
|---|---|---|---|---|---|
| set C | 200 | 0.694 (0.69-0.70) / 0.92 / 0.32 | 0.756 (0.75-0.76) / 0.91 / 0.46 | 0.753 (0.74-0.77) / 0.89 / 0.50 | 0.733 (0.72-0.75) / 0.86 / 0.50 |
| 10017 (dense) | 200 | 0.734 (0.71-0.76) / 0.91 / 0.66 | 0.794 (0.79-0.80) / 0.86 / 0.79 | 0.777 (0.76-0.79) / 0.82 / 0.82 | 0.775 (0.76-0.79) / 0.79 / 0.83 |
| bgal | 200 | 0.738 (0.72-0.76) / 0.93 / 0.59 | 0.721 (0.68-0.76) / 0.87 / 0.60 | 0.651 (0.64-0.66) / 0.80 / 0.57 | 0.643 (0.63-0.65) / 0.79 / 0.56 |
| 10081 (HCN1) | 200 | 0.666 (0.64-0.69) / 0.94 / 0.53 | 0.806 (0.80-0.81) / 0.91 / 0.77 | 0.811 (0.81-0.81) / 0.88 / 0.78 | 0.808 (0.81-0.81) / 0.85 / 0.79 |
training s (mean): r0 118, r1 89, r2 88, r3 89
picking ms per micrograph (mean): r0 44, r1 28, r2 27, r3 27

Self-training rounds in numbers (self arm, mean of the two draws): picks on the 150 / 42 / 12 training micrographs,
classes judged good of K, precision / recall of the new positives against the truth, negatives, and the agreement of
Celeris's automatic class selection (`autoselect`) with the truth-judged classes (share of classes on which they agree).

| set | round | picks | good / K | positives P / R | negatives | autoselect agreement |
|---|---|---|---|---|---|---|
| set C | 1 / 2 / 3 | 19,856 / 13,846 / 13,064 | 16 / 26 / 24 of 50 | .76 / .73, .73 / .77, .72 / .73 | 13,380 / 6,767 / 6,253 | .84 / .65 / .58 |
| 10017 (dense) | 1 / 2 / 3 | 30,648 / 24,480 / 24,037 | 30 / 43 / 43 of 50 | .85 / .83, .86 / .80, .85 / .76 | 6,751 / 1,560 / 1,885 | .95 / .97 / .94 |
| bgal | 1 / 2 / 3 | 3,589 / 3,113 / 3,441 | 8 / 8 / 8 of 15 - 18 | .68 / .84, .69 / .76, .65 / .76 | 872 / 682 / 876 | .96 / .84 / .91 |
| 10081 (HCN1) | 1 / 2 / 3 | 34,955 / 23,288 / 26,544 | 25 / 44 / 34 of 50 | .78 / .87, .79 / .89, .80 / .85 | 12,905 / 1,060 / 5,403 | .70 / .94 / .82 |

Network and inference (arch, ens, tta, dn arms):


| set | positives | bce | center | attn |
|---|---|---|---|---|
| set C | 1000 | 0.732 (0.73-0.73) / 0.93 / 0.36 | 0.738 (0.72-0.76) / 0.92 / 0.37 | 0.732 (0.73-0.73) / 0.93 / 0.37 |
| set C | all | 0.758 (0.75-0.76) / 0.94 / 0.40 | 0.770 (0.76-0.78) / 0.93 / 0.43 | 0.751 (0.75-0.75) / 0.94 / 0.41 |
| 10017 (dense) | 1000 | 0.770 (0.77-0.77) / 0.91 / 0.69 | 0.766 (0.75-0.78) / 0.87 / 0.77 | 0.765 (0.76-0.77) / 0.91 / 0.70 |
| 10017 (dense) | all | 0.851 (0.85-0.85) / 0.92 / 0.71 | 0.851 (0.85-0.85) / 0.91 / 0.78 | 0.848 (0.84-0.85) / 0.92 / 0.70 |
| bgal | 1000 | 0.760 (0.74-0.78) / 0.94 / 0.61 | 0.754 (0.74-0.77) / 0.90 / 0.66 | 0.758 (0.74-0.78) / 0.94 / 0.61 |
| bgal | all | 0.806 (0.80-0.81) / 0.95 / 0.61 | 0.821 (0.82-0.82) / 0.91 / 0.67 | 0.809 (0.80-0.82) / 0.95 / 0.61 |
| 10081 (HCN1) | 1000 | 0.798 (0.78-0.81) / 0.95 / 0.52 | 0.821 (0.81-0.83) / 0.93 / 0.71 | 0.790 (0.78-0.80) / 0.94 / 0.53 |
| 10081 (HCN1) | all | 0.849 (0.85-0.85) / 0.96 / 0.64 | 0.831 (0.83-0.83) / 0.93 / 0.75 | 0.849 (0.84-0.86) / 0.96 / 0.64 |
training s (mean): center 105, attn 106
picking ms per micrograph (mean): center 31, attn 31

| set | positives | bce | ens2 | ens3 |
|---|---|---|---|---|
| set C | 1000 | 0.732 (0.73-0.73) / 0.93 / 0.36 | 0.732 (0.73-0.73) / 0.93 / 0.37 | 0.736 (0.73-0.74) / 0.93 / 0.36 |
| set C | all | 0.758 (0.75-0.76) / 0.94 / 0.40 | 0.764 (0.76-0.77) / 0.94 / 0.41 | 0.766 (0.77-0.77) / 0.94 / 0.42 |
| 10017 (dense) | 1000 | 0.770 (0.77-0.77) / 0.91 / 0.69 | 0.774 (0.77-0.78) / 0.92 / 0.69 | 0.778 (0.77-0.78) / 0.92 / 0.69 |
| 10017 (dense) | all | 0.851 (0.85-0.85) / 0.92 / 0.71 | 0.851 (0.85-0.85) / 0.92 / 0.71 | 0.851 (0.85-0.85) / 0.92 / 0.71 |
| bgal | 1000 | 0.760 (0.74-0.78) / 0.94 / 0.61 | 0.770 (0.76-0.79) / 0.95 / 0.61 | 0.769 (0.75-0.79) / 0.94 / 0.61 |
| bgal | all | 0.806 (0.80-0.81) / 0.95 / 0.61 | 0.814 (0.81-0.81) / 0.94 / 0.62 | 0.817 (0.82-0.82) / 0.95 / 0.62 |
| 10081 (HCN1) | 1000 | 0.798 (0.78-0.81) / 0.95 / 0.52 | 0.812 (0.81-0.82) / 0.95 / 0.53 | 0.816 (0.81-0.82) / 0.95 / 0.53 |
| 10081 (HCN1) | all | 0.849 (0.85-0.85) / 0.96 / 0.64 | 0.853 (0.85-0.86) / 0.96 / 0.65 | 0.854 (0.85-0.85) / 0.96 / 0.65 |
picking ms per micrograph (mean): ens2 54, ens3 78

| set | positives | bce | tta8 |
|---|---|---|---|
| set C | 1000 | 0.732 (0.73-0.73) / 0.93 / 0.36 | 0.736 (0.74-0.74) / 0.93 / 0.36 |
| set C | all | 0.758 (0.75-0.76) / 0.94 / 0.40 | 0.760 (0.76-0.76) / 0.94 / 0.41 |
| 10017 (dense) | 1000 | 0.770 (0.77-0.77) / 0.91 / 0.69 | 0.774 (0.77-0.77) / 0.92 / 0.70 |
| 10017 (dense) | all | 0.851 (0.85-0.85) / 0.92 / 0.71 | 0.853 (0.85-0.86) / 0.92 / 0.71 |
| bgal | 1000 | 0.760 (0.74-0.78) / 0.94 / 0.61 | 0.773 (0.76-0.79) / 0.94 / 0.61 |
| bgal | all | 0.806 (0.80-0.81) / 0.95 / 0.61 | 0.812 (0.81-0.81) / 0.95 / 0.62 |
| 10081 (HCN1) | 1000 | 0.798 (0.78-0.81) / 0.95 / 0.52 | 0.804 (0.79-0.82) / 0.95 / 0.53 |
| 10081 (HCN1) | all | 0.849 (0.85-0.85) / 0.96 / 0.64 | 0.853 (0.85-0.86) / 0.96 / 0.65 |
picking ms per micrograph (mean): tta8 195

| set | positives | bce | dn2ch |
|---|---|---|---|
| set C | 200 | 0.694 (0.69-0.70) / 0.92 / 0.32 | 0.658 (0.66-0.66) / 0.91 / 0.30 |
| set C | 1000 | 0.732 (0.73-0.73) / 0.93 / 0.36 | 0.722 (0.72-0.73) / 0.92 / 0.36 |
| set C | all | 0.758 (0.75-0.76) / 0.94 / 0.40 | 0.781 (0.78-0.78) / 0.94 / 0.40 |
| 10017 (dense) | 200 | 0.734 (0.71-0.76) / 0.91 / 0.66 | 0.724 (0.69-0.76) / 0.90 / 0.68 |
| 10017 (dense) | 1000 | 0.770 (0.77-0.77) / 0.91 / 0.69 | 0.770 (0.76-0.78) / 0.92 / 0.69 |
| 10017 (dense) | all | 0.851 (0.85-0.85) / 0.92 / 0.71 | 0.839 (0.84-0.84) / 0.91 / 0.72 |
| bgal | 200 | 0.738 (0.72-0.76) / 0.93 / 0.59 | 0.722 (0.69-0.75) / 0.89 / 0.65 |
| bgal | 1000 | 0.760 (0.74-0.78) / 0.94 / 0.61 | 0.754 (0.75-0.76) / 0.91 / 0.66 |
| bgal | all | 0.806 (0.80-0.81) / 0.95 / 0.61 | 0.817 (0.82-0.82) / 0.92 / 0.67 |
| 10081 (HCN1) | 200 | 0.666 (0.64-0.69) / 0.94 / 0.53 | 0.748 (0.74-0.75) / 0.93 / 0.52 |
| 10081 (HCN1) | 1000 | 0.798 (0.78-0.81) / 0.95 / 0.52 | 0.812 (0.81-0.82) / 0.94 / 0.51 |
| 10081 (HCN1) | all | 0.849 (0.85-0.85) / 0.96 / 0.64 | 0.846 (0.85-0.85) / 0.95 / 0.64 |
training s (mean): dn2ch 89
picking ms per micrograph (mean): dn2ch 27

### Paired differences

AP of each variant minus the baseline network of the same set, level and draw, mean over the two draws; the last
column counts sets with a gain / loss larger than 0.01.

| arm | variant | positives | set C | 10017 (dense) | bgal | 10081 (HCN1) | sets better / worse (> 0.01) |
|---|---|---|---|---|---|---|---|
| arch | attn | 1000 | -0.001 | -0.005 | -0.002 | -0.009 | 0 / 0 |
| arch | attn | all | -0.007 | -0.003 | +0.003 | -0.001 | 0 / 0 |
| arch | center | 1000 | +0.006 | -0.004 | -0.007 | +0.022 | 1 / 0 |
| arch | center | all | +0.012 | -0.001 | +0.015 | -0.019 | 2 / 1 |
| dn | dn2ch | 1000 | -0.010 | +0.000 | -0.007 | +0.014 | 1 / 0 |
| dn | dn2ch | 200 | -0.036 | -0.010 | -0.016 | +0.082 | 1 / 3 |
| dn | dn2ch | all | +0.024 | -0.012 | +0.011 | -0.003 | 2 / 1 |
| ens | ens2 | 1000 | -0.001 | +0.004 | +0.010 | +0.014 | 2 / 0 |
| ens | ens2 | all | +0.007 | -0.001 | +0.008 | +0.004 | 0 / 0 |
| ens | ens3 | 1000 | +0.004 | +0.009 | +0.009 | +0.017 | 1 / 0 |
| ens | ens3 | all | +0.009 | +0.001 | +0.011 | +0.005 | 1 / 0 |
| pu | bce_pu | 1000 | +0.009 | +0.002 | -0.044 | +0.005 | 0 / 1 |
| pu | bce_pu | 200 | +0.003 | -0.001 | -0.031 | -0.006 | 0 / 1 |
| pu | bce_pu | 50 | -0.002 | -0.007 | -0.012 | +0.002 | 0 / 1 |
| pu | bce_pu | all | +0.004 | -0.012 | +0.001 | -0.079 | 0 / 2 |
| pu | ge_bin | 1000 | -0.022 | -0.009 | +0.053 | -0.044 | 1 / 2 |
| pu | ge_bin | 200 | -0.041 | +0.009 | +0.045 | +0.047 | 2 / 1 |
| pu | ge_bin | 50 | -0.054 | -0.022 | -0.036 | +0.038 | 1 / 3 |
| pu | ge_bin | all | -0.047 | -0.091 | +0.001 | -0.038 | 0 / 3 |
| pu | ge_kl | 1000 | -0.021 | -0.005 | -0.043 | -0.113 | 0 / 3 |
| pu | ge_kl | 200 | +0.005 | -0.015 | -0.022 | -0.023 | 0 / 3 |
| pu | ge_kl | 50 | +0.002 | -0.002 | -0.035 | +0.030 | 1 / 1 |
| pu | ge_kl | all | -0.081 | -0.150 | -0.082 | -0.447 | 0 / 4 |
| pu | nnpu | 1000 | +0.018 | -0.003 | +0.032 | +0.024 | 3 / 0 |
| pu | nnpu | 200 | +0.016 | +0.015 | +0.014 | +0.072 | 4 / 0 |
| pu | nnpu | 50 | -0.068 | +0.009 | -0.019 | +0.046 | 1 / 2 |
| pu | nnpu | all | -0.014 | -0.094 | +0.010 | -0.035 | 0 / 3 |
| self | r1 | 200 | +0.055 | +0.053 | +0.012 | +0.143 | 4 / 0 |
| self | r2 | 200 | +0.044 | -0.031 | -0.062 | -0.011 | 1 / 3 |
| self | r3 | 200 | +0.060 | -0.012 | -0.068 | +0.141 | 2 / 2 |
| selfacc | r1 | 200 | +0.062 | +0.061 | -0.017 | +0.141 | 3 / 1 |
| selfacc | r2 | 200 | +0.059 | +0.043 | -0.087 | +0.145 | 3 / 1 |
| selfacc | r3 | 200 | +0.039 | +0.041 | -0.095 | +0.143 | 3 / 1 |
| tta | tta8 | 1000 | +0.004 | +0.004 | +0.013 | +0.006 | 1 / 0 |
| tta | tta8 | all | +0.003 | +0.003 | +0.007 | +0.004 | 0 / 0 |

### Reading

- **Self-training, one round, gained on every set**: +0.012 to +0.143 AP from 200 positives (set C +0.055,
  10017 +0.053, bgal +0.012, HCN1 +0.143). The gain is in precision: kept precision rose .32 → .45
  (set C), .53 → .77 (HCN1) while kept recall fell 0.01 - 0.06. Round 1 at 200 positives
  reached or passed the baseline at 1000 positives on set C (.750 vs .732), 10017 (.786 vs .770) and HCN1
  (.809 vs .798). Later rounds did not add: once a round's picks are clean, Class2D rejects few classes and the next
  network has few negatives (HCN1: 12,905 → 1,060), and AP fell (10017 .786 → .703, bgal .750 → .676, HCN1 .809 ->
  .655 in round 2). Keeping the earlier negatives (selfacc) held rounds 2 - 3 near round 1 on set C, 10017 and
  HCN1, but not on bgal (.721 → .651 → .643). Run twice with the same round-0 network, round 1 gave AP
  differing by up to 0.03 (self vs selfacc r1; Class2D and the picks it receives are not bit-reproducible), so
  differences below ~0.03 between rounds are not resolved. The classes were judged here by the truth;
  `autoselect` agreed with that judgment on .70 - .96 of the classes in round 1 (lowest on HCN1, .70),
  so with automatic selection the gain would be smaller there. bgal has 12 training micrographs and 15 - 18
  classes, the smallest test.
- **nnPU helps with sparse labels and hurts with complete ones.** At 200 positives +0.014 to +0.072 on all four sets,
  at 1000 +0.018 to +0.032 on three (10017 -0.003); at 50 mixed (set C -0.068, HCN1 +0.046); with every particle
  labelled -0.014 to -0.094 on three sets (the prior then counts particles that are already positives). It trades
  recall for precision at its own threshold (set C at 200: R .92 → .87, P .32 → .47). The prior was the
  truth's mean count, i.e. a correct estimate; a user's estimate would be less accurate (not tested).
- **Topaz's GE losses did not help** with this network and budget: GE-binomial mixed (bgal +0.045 / +0.053 at 200 /
  1000, set C -0.022 to -0.054), GE-KL worse almost everywhere (-0.08 to -0.45 with all labels). bce_pu stayed
  within noise of the baseline except bgal (-0.031 / -0.044 at 200 / 1000) and HCN1 with all labels (-0.079).
- **Small, consistent gains from averaging**: 8-fold TTA +0.003 to +0.013 on every set and level (4 of 4 sets
  positive at both levels) at 5 - 6x the picking time; a 3-network ensemble +0.004 to +0.017 at 1000 positives (4 of 4
  positive), smaller with all labels (+0.001 to +0.011), at 3x training and ~2x picking time.
- **No gain from the architecture changes**: the attention block changed AP by at most 0.009 either way. The
  CenterNet head gained at 1000 positives on HCN1 (+0.022), with all labels on set C (+0.012) and bgal (+0.015),
  and lost with all labels on HCN1 (-0.019); its kept precision is higher (HCN1 at 1000 positives .52 → .71) because
  its own threshold keeps fewer picks, AP being the like-for-like number.
- **The denoised channel** gained with all labels on set C (+0.024) and bgal (+0.011), lost on
  10017 (-0.012), and at 200 positives lost on three sets (-0.010 to -0.036) while gaining +0.082 on HCN1. Not a
  consistent gain at the label counts a user has.

Not tested: an offset head (moot at this output pixel), a denoiser-initialised encoder, nnPU and self-training
together, automatic class selection in the self-training loop (truth-judged classes were used), and the downstream
effect (2D / 3D) of any arm. This page reports the aggregate results per network.

## Published pretrained pickers vs DeepPick

Question: do published pretrained pickers, in particular a transformer (CryoTransformer, DETR; Dhakal et al. 2024,
doi:10.1093/bioinformatics/btae109) and a Segment Anything (SAM) based one (CryoSegNet; Gyawali et al. 2024,
doi:10.1093/bib/bbae282), pick better than DeepPick's general model on the held-out sets above, and enough to justify
building a pretrained transformer picker into Celeris? Comparison only: no code or weights of the other pickers are
part of Celeris. Same four held-out sets, same test halves (odd micrographs), same scoring (match radius 0.25 x
diameter, AP over all candidates by score, recall at 1.0 x and 1.5 x the truth's count, kept recall / precision at the
picker's own threshold).

**Where and how.** All arms ran on one NVIDIA A100-PCIE-40GB per job, the
pickers of a job one after another (no other process on the GPU). One environment per tool. Each picker was run with
its documented default or recommended settings and its released general weights; nothing was trained except the
DeepPick "trained" arm.

| picker | version, weights | settings |
|---|---|---|
| CryoTransformer (Dhakal et al. 2024) | github.com/jianlin-cheng/CryoTransformer a56f133 (2025-01-12), `CryoTransformer_pretrained_model.pth`; Python 3.7, torch 1.13.1 | its `predict.py` defaults: ResNet-152 backbone, 600 queries, its denoising, box-size quartile 0.25, NMS 0.7; every box written is a pick, score = its confidence |
| CryoSegNet (Gyawali et al. 2024) | github.com/jianlin-cheng/CryoSegNet 3ab08d5 (2026-01-06), `cryosegnet.pth` + SAM `sam_vit_h_4b8939.pth` (the default checkpoints; the archive also holds `small_protein_cryosegnet.pth`, which the README does not describe); torch 2.0.1 | its `generate_starfile_new_data_mrc.py` output step line for line; score = SAM's predicted IoU |
| crYOLO (Wagner et al. 2019) | cryolo 1.9.9, general model `gmodel_phosnet_202005_N63_c17.h5` (2020-05); nvidia-tensorflow 1.15.5 | box = particle diameter, low-pass filter 0.1 (the general model's documented setting), `cryolo_predict.py -t 0.1` to keep candidates for AP, picks kept at the default 0.3 |
| Topaz (Bepler et al. 2019) | topaz-em 0.3.20, pretrained `resnet16_u64`; torch 2.11.0 | preprocess to ~8 Å/px, extract radius 0.5 x diameter, kept at score >= 0 (as the earlier Topaz pretrained column) |
| DeepPick general | Celeris, the cross-entropy network (the general model of these runs) and the leave-one-dataset-out copies used above (bgal: without 10017; set C: without the set C tuning micrographs) | the DeepPick job's route: multiscale score map (16 / 20 / 24 / 28 px per diameter), threshold `GENERAL_THRESHOLD` 0.3, region filter |
| DeepPick trained | the same code, trained from a new network | 1000 truth particles drawn from the even micrographs (seed 0; 911 remained after the job's edge and duplicate rules), its own threshold, one scale |

Changes needed to run the published code, none of which changes its output: CryoTransformer read the float16 MRC files
as float32 (OpenCV's blur refuses float16) and built its three-channel input with `np.repeat` instead of a per-pixel
loop (checked identical; the loop alone took 1.8 - 4.5 s per micrograph and is left out of its time); CryoSegNet's
per-micrograph errors were caught (none occurred). Both read the MRC array in the frame the scoring uses; crYOLO's .cbox
centre = corner + half the box. Every arm was also scored with y mirrored: AP 0.001 - 0.014 for all of them, so the
frames are right.
Of these pickers only Topaz uses the pixel size (its downsampling to ~8 Å/px and its extraction radius). CryoTransformer
and CryoSegNet read the micrograph image alone (CryoSegNet resizes it to 1,024 x 1,024 pixels) and return pixel
coordinates; crYOLO's box is the diameter over the pixel size (149 pixels on 10345) and its low-pass filter is in
absolute frequency; DeepPick works at a fixed number of pixels per diameter.

**Training data overlap.** CryoTransformer and CryoSegNet were trained on 22 CryoPPP sets; EMPIAR-10081, -10345 and
-10017 are among their published test sets, bgal and set C data are in neither. crYOLO's general model lists
EMPIAR-10081 (HCN1) and EMPIAR-10017 (beta-galactosidase) among its training sets: its 10081 number is not held out,
and on bgal it has seen the same protein. Topaz's `resnet16_u64` training sets were not found documented. DeepPick's
cross-entropy network includes 10017 and the set C tuning micrographs, so its bgal numbers and those on set C are not held out
either; the leave-one-out copies are. Fully held out for every picker: 10345, and set C for all but the
cross-entropy network.

### Results (test halves: bgal 12 micrographs / 2,245 truth, set C 150 / 6,707, 10081 150 / 19,572, 10345 147 / 7,870)

AP / recall at 1.0 x the truth's count (= precision at that count) / kept x truth, kept recall R, kept precision P.

| picker | bgal | set C (held out) | 10081 (HCN1) | 10345 |
|---|---|---|---|---|
| CryoTransformer | .282 / .370 / 2.2x R .75 P .35 | .167 / .214 / 6.9x R .91 P .13 | .426 / .488 / 2.0x R .87 P .44 | .193 / .251 / 5.5x R .87 P .16 |
| CryoSegNet | .386 / .523 / 1.8x R .78 P .45 | .016 / .068 / 3.5x R .24 P .07 | .330 / .469 / 1.5x R .76 P .50 | .165 / .364 / 1.7x R .49 P .30 |
| CryoSegNet without its jitter copies | .449 / .548 | .020 / .091 | .548 / .680 | .256 / .421 |
| crYOLO general | .756 / .721 / 1.5x R .92 P .63 (same protein in training) | **.635** / .667 / 1.5x R .82 P .56 | .740 / .751 / 1.2x R .84 P .68 (in training) | .303 / .441 / 1.1x R .47 P .42 |
| Topaz pretrained | .476 / .490 / 1.8x R .67 P .36 | .529 / .536 / 1.8x R .69 P .39 | .563 / .628 / 2.1x R .84 P .41 | **.438** / .536 / 2.3x R .79 P .34 |
| DeepPick general, leave-one-out | .745 / .734 / 1.7x R .94 P .54 | .419 / .501 / 1.7x R .69 P .39 | (= shipped) | (= shipped) |
| DeepPick general, cross-entropy network | .758 / .740 / 1.9x R .94 P .51 (10017 in training) | .631 / .639 / 2.6x R .87 P .33 (tuning set in training) | .695 / .703 / 2.0x R .93 P .46 | .274 / .422 / 2.1x R .66 P .32 |
| DeepPick trained, 1000 picks | **.782** / .757 / 1.6x R .95 P .61 | **.728** / .711 / 3.1x R .93 P .30 | .670 / .725 / 1.8x R .95 P .53 | **.729** / .727 / 2.8x R .92 P .33 |

CryoSegNet's output step adds, for some masks, a second coordinate a few pixels from the first ("jitter copies": 135 /
2,284 / 6,993 / 1,895 of 3,927 / 23,159 / 29,875 / 13,008 picks); each is a false positive at this match radius, so
its row is also given without them. The Topaz and DeepPick rows reproduce the earlier measurements in this file within
0.01 AP (Topaz pretrained .473 / .526 / .563 / .438 before; DeepPick trained .782 / .729 / .668 / .729).

**Time per micrograph** (A100-PCIE-40GB; file read from a parallel file system included unless stated):

| picker | bgal (4k x 4k, 0.89 Å/px) | set C | 10081 | notes |
|---|---|---|---|---|
| CryoTransformer | 4.1 s | 1.3 s | 4.4 s | median; model load 4 - 124 s once; denoising on the CPU is most of it |
| CryoSegNet | 5.7 s | 2.8 s | 7.5 s | median; SAM's automatic mask generator dominates; model load 6 - 54 s once |
| crYOLO general | 15.6 s | 0.30 s | 0.86 s | whole run / micrographs: TensorFlow start and filtering included (bgal: 12 micrographs) |
| Topaz pretrained | 19.8 s | 0.66 s | 1.69 s | preprocess (CPU, 4 threads) 76 - 211 s per set + extract 22 - 43 s per set |
| DeepPick general (multiscale) | 0.23 s | 0.15 s | 0.54 s | median; of which read 0.15 / 0.10 / 0.44 s |
| DeepPick trained | 0.19 s | 0.09 s | 0.42 s | median, one scale; read 0.16 / 0.07 / 0.36 s; training 81 - 109 s per set |

On 10345, in the same way: CryoTransformer 3.8 s, CryoSegNet 8.5 s, crYOLO 0.82 s, DeepPick general 0.62 s (read 0.54 s)
and trained 0.40 s (read 0.37 s). Without the file read, DeepPick takes 0.02 - 0.10 s per micrograph, CryoTransformer and CryoSegNet 1.3 - 8.5 s.

### Reading

- **Neither the transformer nor the SAM-based picker approaches DeepPick's general model.** CryoTransformer's AP is
  .17 - .43 and CryoSegNet's .02 - .55 (without jitter copies) against DeepPick's .28 - .76, on every set, including
  10081 and 10345, which were these pickers' own published test sets, with labels made the same way as CryoPPP's. Both are
  6 - 35 times slower per micrograph, file read included. CryoTransformer over-picks at its own output (2 - 7x the truth, precision .13 - .44);
  CryoSegNet fails on set C micrographs (AP .02; the cause was not investigated).
- **crYOLO's general model is the strongest pretrained comparator.** On set C, held out for both, it
  reaches .635 against DeepPick's leave-one-out .419 (and ties the cross-entropy network, which saw set C (tuning)
  micrographs); on 10345 .303 against .274. Its 10081 (.740) and bgal (.756) numbers include its own training data
  or protein. crYOLO's general model was trained on many more data sets than DeepPick's 10, with a plain
  convolutional detector: the gap points at the breadth of the training data, not at the architecture.
- **Topaz's pretrained model is the best without picks on 10345** (.438), the set where
  every general model is weak; it is below DeepPick's general model on bgal and 10081 and between its two copies on
  set C.
- **DeepPick trained on 1000 picks is the best arm on three of four sets** (bgal .782, set C .728, 10345 .729)
  and on 10081 has the highest recall at 1.5 x the truth (.931) at a lower AP (.670) than crYOLO
  (.740, trained on 10081) and DeepPick's general model (.695).

**Recommendation.** These measurements do not justify building a pretrained transformer picker: the published
transformer and SAM pickers are well below DeepPick's existing general model and far slower. The one pretrained model
ahead of DeepPick's general model on held-out data (crYOLO, by +.2 AP on set C and +.03 on 10345) differs from it
mainly in training data. A larger and more varied training set for `picknet.pt` (more CryoPPP / EMPIAR sets, small
data sets like 10345, where every general model is weak) is the cheaper test of the same question; for real work, training on a set's own
picks (the DeepPick job with positives, or the route from 2D) remains clearly better than any general model.

### 3D (scoping only, nothing run)

Template-free 3D pickers with released weights: **TomoTwin** (Rice et al. 2023, doi:10.1038/s41592-023-01878-z; `pip install tomotwin-cryoet`, conda
environment from its repository; general model trained on 120 proteins in simulated tomograms, Zenodo
10.5281/zenodo.8137931; tomograms at ~10 Å/voxel; one 12 GB GPU is enough). Its reference mode needs one reference
sub-volume per protein, which can be cut from a known map (for EMPIAR-11983, EMD-13270 at 10 Å) and runs without
interaction; its clustering mode needs napari by hand. **DeePiCt** ships trained networks for ribosomes and fatty
acid synthase (S. pombe), not a general model. **DeepETPicker** and **MiLoPYP** train per data set (DeepETPicker on
hand-labelled sub-tomograms, MiLoPYP self-supervised), so they have no released general weights; CryoSAM is
training-free (SAM / DINOv2) but its code location could not be confirmed. For EMPIAR-11983, Celeris's 10 Å
tomograms of the 48 tilt series (18 GB) match TomoTwin's voxel size, so a TomoTwin reference-mode run against
Celeris's template matching is feasible (one new environment, embedding 48 tomograms: hours of GPU time); it was not
run here.

This page reports the aggregate results per set and per arm.

## Through the DeepPick job: retrain from a selection, nnPU

The two gains of the trained-picker experiments built into the job (DeepPick `loss`, the retrain route) and run
through it: three of the sets (HCN1 = EMPIAR-10081, EMPIAR-10017, set C), the
same even / odd split and scoring, 200 random true particles as a Pick job of hand picks, two draws, one RTX 5090. A
round = the previous network's picks → Extract → Class2D → a Select of the classes judged good by the truth (the
user's selection stand-in) → a DeepPick job on that Select, as the dashboard's *Retrain picker from this selection*
makes it. AP mean (min - max over the draws), job vs the experiments' arm at 200 positives:

| set | r0 bce | nnPU, true count | nnPU, estimated | round 1 | round 1, start picker | round 2 | round 2, no carried negatives |
|---|---|---|---|---|---|---|---|
| HCN1 | 0.666 (0.64-0.69) / 0.667 | 0.742 (0.72-0.77) / 0.738 | 0.742 (0.71-0.78) | 0.814 (0.81-0.82) / 0.809 | 0.806 | 0.817 (0.82-0.82) / 0.811 | 0.637 (0.58-0.69) / 0.655 |
| 10017 | 0.731 (0.71-0.75) / 0.734 | 0.748 (0.73-0.76) / 0.749 | 0.750 (0.74-0.76) | 0.802 (0.80-0.81) / 0.786 | 0.755 | 0.786 (0.78-0.79) / 0.777 | 0.716 (0.70-0.74) / 0.703 |
| set C | 0.709 (0.70-0.72) / 0.694 | 0.703 (0.69-0.72) / 0.710 | 0.702 (0.68-0.72) | 0.738 (0.73-0.74) / 0.750 | 0.734 | 0.758 (0.76-0.76) / 0.753 | 0.757 (0.75-0.76) / 0.738 |

- **Reproduced**: every arm within 0.02 AP of the experiments (the experiments' own round-1 repeat differed by up to 0.03).
  Kept recall / precision at the job's threshold, round 1: HCN1 0.91 / 0.77, 10017 0.86 / 0.80, set C 0.88 / 0.48
  (round 0: 0.94 / 0.53, 0.91 / 0.66, 0.93 / 0.31).
- **Carried negatives** (`carry_negatives`, round 2): +0.180 / +0.070 / +0.001 AP over round 2 without them.
- **start picker** (fine-tune the picker's network, 1500 steps at 3e-4) trains in about half the time and lost 0.008 /
  0.047 / 0.004 against a new network: `start` auto is a new network.
- **Estimated count**: `loss` auto without `expected_per_micrograph` trains bce, estimates the count by Elkan & Noto
  (2008) on up to 20 micrographs it did not train on, then nnPU. Estimates (mean over all micrographs as truth): HCN1
  139 / 146 vs 132, 10017 529 / 599 vs 586, set C 15 / 28 vs 45 (on the same micrographs: 2.0 / 1.5 x, 0.99 /
  1.13 x, 0.64 / 0.93 x). nnPU's AP with the estimate was within 0.002 of nnPU's with the true count on all three. The
  count matters little within a factor of two: halved / doubled, AP 0.745 / 0.738 (HCN1), 0.744 / 0.722 (10017), 0.698 /
  0.722 (set C). The first estimator - the bce network's picks at its own threshold - read 1.4 - 3.5 x the truth
  (set C: 158 vs 45, nnPU AP 0.623): replaced. The job
  reports a 95 % interval from a bootstrap of the labelled share over the held-back positives (13 - 21 of the 200 here):
  HCN1 129 - 152 / 129 - 160 (truth 132), 10017 442 - 623 / 565 - 649 (586), set C 6 - 46 / 19 - 43 (45): the
  truth inside 5 of 6; only set C intervals are wider than 2 x, and `loss_why` says so for them.
- nnPU over bce at 200 positives through the job: +0.076 (HCN1), +0.017 (10017), -0.006 (set C; the experiments
  +0.016 there, the job's bce baseline came out 0.015 higher).
- Training time per network: r0 58 - 76 s, round 1 a new network 78 - 84 s, start picker 18 - 40 s, nnPU with an
  estimated count ~2 x (two trainings).

## The general network

Question: does a general model trained on public data only, with a GE-binomial criterion (after Bepler et al. 2019,
doi:10.1038/s41592-019-0575-8; docs/training.md) and negatives where the junk network sees junk, pick better than the cross-entropy
network on data sets it never saw? Recipe and data: docs/training.md and training/picknet/.

**Sets.** Training: CryoPPP (Dhakal et al. 2023) EMPIAR-10028, 10075, 10077, 10093, 10005, 10240, 10289, 10406, 10590.
Development (chose scales, spacing, threshold and the seed): EMPIAR-10389, 11051, 10760, 11183, 11057. Held out
(never trained on; the loss, GE-binomial against cross-entropy, was adopted by its AP on them in an earlier step of
the same study, and some candidate scales and spacings were added after variants had been scored on them, but the
shipped settings were chosen on the development sets): beta-galactosidase (EMPIAR-10204, 24 micrographs, 2D-cleaned particles), EMPIAR-10081, 10345,
10947, 10669, 10387, 10532 and 10184 (CryoPPP). Scoring as above: odd micrographs, match radius 0.25 x diameter,
average precision (AP) over all candidates by score; the DeepPick job's route (score map, spacing, region filter).
The diameter given is 0.85 x CryoPPP's (150 Å for beta-galactosidase and EMPIAR-10081, 199.85 Å for EMPIAR-10345).

**Choices on the development sets** (mean AP of the five, three seeds of the recipe): scales 20-40 px per diameter
.471 against .455 at 16-28; spacing 0.35 diameters .455 against .443 at 0.5; kept F1 .507 at threshold 0.15 (.500 at
0.12 and 0.2). Seed 2 is distributed (.473; seeds 0 and 1 .471 and .468). The cross-entropy network: .464 at 16-28 with spacing
0.35, .456 at 16-40 with spacing 0.35.

**Held-out AP** (each network at its own default inference settings: the cross-entropy network at 16-28 px, spacing 0.5):

| picker | bgal | 10081 | 10345 | 10947 | 10669 | 10387 | 10532 | 10184 | mean | mean of 6 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| general network (20-40 px, 0.35) | .687 | .698 | .473 | .376 | .220 | .323 | .416 | .230 | .428 | .419 |
| general network at 16-28 px, 0.35 | .776 | .742 | .372 | .335 | .180 | .282 | .266 | .217 | .396 | .369 |
| cross-entropy network (16-28 px, 0.5) | .755 | .695 | .273 | .282 | .159 | .164 | .233 | .202 | .345 | .308 |
| cross-entropy network at 16-28 px, 0.35 | .761 | .701 | .280 | .320 | .182 | .188 | .252 | .212 | .362 | .326 |
| crYOLO 1.9.9 general model | .751 | .739 | .308 | .075 | .352 | .065 | .224 | .196 | .339 | .268 |
| Topaz 0.3.21 pretrained resnet16_u64 | .463 | .574 | .441 | .086 | .231 | .189 | .239 | .088 | .289 | .270 |

Mean of 6: without beta-galactosidase and EMPIAR-10669. crYOLO's general model was trained on beta-galactosidase and
EMPIAR-10081 data, so those two are not held out for it. crYOLO and Topaz ran with the settings of the section
"Published pretrained pickers vs DeepPick" (here Topaz 0.3.21) on the same binned micrographs (at most 4 Å per pixel;
Topaz reproduces its full-size AP within .013).

Of the four pickers at their default settings, the general network has the highest AP on five of the eight sets
(EMPIAR-10345, 10947, 10387, 10532 and 10184) and the highest mean; crYOLO is highest on EMPIAR-10081 and 10669, and
the cross-entropy network on beta-galactosidase. It loses .068 on beta-galactosidase against the cross-entropy
network: the larger scales cost .04 - .09 on the two sets whose stated diameter fits the particle best (at 16-28 px the
general network gives .776 and .742 there), and they help where the stated diameter is larger than the particle appears.
Kept picks at threshold 0.15 (recall / precision): beta-galactosidase .91 / .58, EMPIAR-10081 .94 / .53, 10345
.73 / .46, 10669 .37 / .37, 10532 .46 / .47; on the densest sets the threshold keeps few picks (10947 .07 / .35,
10387 .21 / .57, 10184 .11 / .51), where a lower threshold or a trained network is the better start.

**Downstream** (Extract at 1.6 Å per pixel, Class2D with 50 classes, automatic selection, Refine3D from the deposited
map at 30 Å, C4 / C1): EMPIAR-10081 4.22 Å (19,493 particles selected, 13,852 of the picks on a curated particle)
against 4.11 Å for the cross-entropy network with candidates 0.35 diameters apart (19,514, 13,723); EMPIAR-10345 8.41 Å (7,689; 4,209) against 8.77 Å (7,769;
3,276). Two more half-set splits of the same selections gave EMPIAR-10345 7.21 and 6.72 Å for the general network, 7.21 and
8.77 Å for the cross-entropy network: the refinement scatter is as large as the difference between pickers at this particle
count. The curated coordinates themselves as picks gave 4.11 Å (EMPIAR-10081) and 7.08 Å (EMPIAR-10345). On EMPIAR-10947
this route did not refine reliably even from the curated coordinates (20.75, 18.44 and 20.75 Å in three half-set splits), so it ranks no picker there.

**Speed.** One NVIDIA RTX PRO 4000 Blackwell, 20 micrographs of EMPIAR-10081 chosen at random, warm, reading the
binned copies included: 0.03 s per micrograph at one scale, 0.09 s at the four scales of the cross-entropy network (16-28 px) and 0.20 s at
the five scales of the general model (20-40 px); EMPIAR-10947 (smaller micrographs) 0.01, 0.03 and 0.07 s.

**Trained route** (not changed by the general network; 2,000 positives from the curated particles, the even micrographs):
DeepPick's trained network reached a mean AP of .699 on six held-out sets (beta-galactosidase, EMPIAR-10081, 10345,
10947, 10387, 10532) against .761 for Topaz trained on the same positives.

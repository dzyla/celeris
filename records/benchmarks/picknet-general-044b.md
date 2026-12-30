# DeepPick's general network of 0.4.4 (GE-binomial, public data) on held-out entries

Question (2026-12-25): with no positives given, DeepPick picks with `celeris/picknet.pt`. Does a network trained on
public data only, with the GE-binomial criterion (Bepler et al. 2019) and negatives where the junk network sees junk,
pick better than the earlier general network, crYOLO's general model and Topaz's pretrained model on entries never used for a
choice? A measurement of the study whose protocol and amendments 1-5 are the shipped commit's benchmark note
picknet-v3 (each amendment written before the held-out scoring of its choice); this record keeps the numbers the
manuscript cites (Results, Methods, SN12). Data file `records/data/picknet-general-044b.json` (no paths; case IDs).

Code: training and scoring at commit 77eb2b4a2 (study scripts on the study branch: lever training / scoring, pick
diagnosis). The shipped `celeris/picknet.pt` is the study's network geJ_s2 (GE-binomial, junk negatives, seed 2; equal
within fp16 rounding); it ships with its inference defaults at 62357800d (the frozen 0.4.4 code + the network). The
recipe through `training/picknet/train_net.py` (`--loss ge_bin --junk-neg`, seed 2) was repeated four times for reproducibility (data file, `reproducibility`).

## Entries

Case IDs as in picknet-scaling / picknet-complete. The entries are public; the manuscript names them.

| case | role | entry |
|---|---|---|
| pk_h1 | held out | beta-galactosidase, EMPIAR-10204 (24 micrographs, 2D-cleaned particles) |
| pk_h2 | held out | EMPIAR-10081 (CryoPPP) |
| pk_h3c | held out | EMPIAR-10345, corrected pixel (CryoPPP) |
| pk_f1, pk_f2 | held out | EMPIAR-10947, 10669 (CryoPPP) |
| pk_t1, pk_t2, pk_t4 | held out | EMPIAR-10387, 10532, 10184 (CryoPPP) |
| pk_v1 - pk_v5 | development | EMPIAR-10389, 11051, 10760, 11183, 11057 (CryoPPP) |

Training: CryoPPP EMPIAR-10028, 10075, 10077, 10093, 10005, 10240, 10289, 10406, 10590 (2,357 micrographs; 2,557 in an earlier version of this record); no data of
our own. Clean 6 = held out without pk_h1 (beta-galactosidase = CryoPPP 10017, in the earlier network's training data)
and pk_f2 (its 20S core, T20S, in the earlier network's training data). The junk network that labelled the negatives
took the curated particles of pk_f1, pk_t1, pk_t2, pk_t4 as not-junk places (it never saw their micrographs as
training images for the picker).

Scoring: odd micrographs; all candidates one-to-one within 0.25 d of a curated particle; AP over candidates by score;
kept recall / precision at the threshold. DeepPick's general route (score map at the scales, candidate spacing,
region filter).

## Results

Held-out AP (each network at its shipped inference setting; earlier network: scales 16-28 px per diameter, spacing
0.5 d, threshold 0.3; this network (0.4.4): scales 20-40, spacing 0.35 d, threshold 0.15):

| picker | h1 | h2 | h3c | f1 | f2 | t1 | t2 | t4 | mean 8 | clean 6 | dev 5 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0.4.4 general (seed 2, shipped) | .687 | .698 | .473 | .376 | .220 | .323 | .416 | .230 | .428 | .419 | .473 |
| 0.4.4 recipe seeds 0 / 1 | | | | | | | | | .433 / .430 | .425 / .414 | .471 / .468 |
| 0.4.4 general at scales 16-28, spacing 0.35 | .776 | .742 | .372 | .335 | .180 | .282 | .266 | .217 | .396 | .369 | .453 |
| earlier general (as DeepPick ran it before) | .755 | .695 | .273 | .282 | .159 | .164 | .233 | .202 | .345 | .308 | .452 |
| earlier general, spacing 0.35 | .761 | .701 | .280 | .320 | .182 | .188 | .252 | .212 | .362 | .326 | .464 |
| crYOLO 1.9.9 general model | .751 | .739 | .308 | .075 | .352 | .065 | .224 | .196 | .339 | .268 | .344 |
| Topaz 0.3.21 pretrained (resnet16_u64) | .463 | .574 | .441 | .086 | .231 | .189 | .239 | .088 | .289 | .270 | .208 |

crYOLO's general model was trained on beta-galactosidase and pk_h2 data. Topaz's held-out per-set values are those
of the shipped picking benchmark (its score file kept the development entries only).

Kept picks of the shipped network at 0.15 (recall / precision): h1 .91 / .58, h2 .94 / .53, h3c .73 / .46, f2 .37 /
.37, t2 .46 / .47; dense entries f1 .07 / .35, t1 .21 / .57, t4 .11 / .51 (earlier network at 0.3: f1 .19, t1 .21,
t4 .40 recall).

Choices on the development entries (mean AP, 3 seeds): scales 20-40 .471 (16-28 .455, 16-40 .469); spacing 0.35 .455
(0.5 .443); kept F1 .507 at 0.15 (.500 at 0.12 and 0.2, .458 at 0.3); seed 2 .473 (0: .471, 1: .468). Training is not
deterministic on the GPU: eight trainings of the recipe (three seeds, two code paths) gave dev .418 - .457 at scales
16-28. Recipe choices on dev (scales 16-28, spacing 0.35, 3 seeds): GE-binomial with junk negatives .455, without them
.437, cross-entropy .433; GE with junk negatives on the pool plus beta-galactosidase and T20S .426. Ensemble of the
earlier network and seed 0: .484 (not shipped: the earlier network holds data of our own; twice the picking time).

The loss itself was chosen on the eight test entries (the protocol's lever rule, before the development group
existed; scales 16-28, spacing 0.5, threshold 0.3; mean of seeds): cross-entropy baseline .308, appearance augmentation
.295, crop scales 0.8 - 2.0 .312, no phase flip .308, GE-binomial .369 (adopted; no entry lower). The test entries are
therefore not independent of the choice of the loss; every later choice was made on dev.

Downstream (best-scored picks cut at the curated count; Extract at 1.6 A per pixel, Class2D K 50, automatic Select,
Refine3D from the deposited map at 30 A; first split, then two more half-set splits):

| entry | picks | correct picks | auto map (A) | classes chosen by the curated particles (A) |
|---|---|--:|---|---|
| h2 | 0.4.4 general | 13,852 | 4.22, 4.16, 4.11 | 4.16, 4.16, 4.16 |
| h2 | earlier general (spacing 0.35) | 13,723 | 4.11, 4.16, 4.11 | 4.22, 4.11, 4.16 |
| h2 | curated particles as picks | 19,572 | 4.11, 4.11, 4.05 | 4.05, 4.11, 4.05 |
| h3c | 0.4.4 general | 4,209 | 8.41, 7.21, 6.72 | 9.17, 8.97, 8.97 |
| h3c | earlier general (spacing 0.35) | 3,276 | 8.77, 7.21, 8.77 | 9.84, 9.84, 10.91 |
| h3c | curated particles as picks | 7,870 | 7.08, 6.96, 7.08 | 7.34, 6.84, 7.21 |
| h3c | curated particles subsampled to 3,716 | 3,716 | 9.61 | 9.61 |
| f1 | curated particles as picks | 53,185 | 20.75, 18.44, 20.75 | 20.75 (all three) |

The refinement scatter on h3c (1.7 A over splits) is as large as the difference between pickers; on h2 every picker
is within 0.1 A of the curated particles. On h3c the curated particles subsampled to the correct-pick count lose 2.5 A
(7.08 to 9.61 A): the particle count limits that map. On f1 the protocol does not refine from the curated particles
themselves, so it ranks no picker there.

Trained route (unchanged by this network; 2,000 curated particles of the even micrographs; six held-out entries h1,
h2, h3c, f1, t1, t2): Topaz trained .852 .899 .794 .757 .580 .686, mean .761; DeepPick trained .801 .844 .760 .709
.458 .621, mean .699 (1,000 particles: .744 / .688). The 0.4.4 general network on the same six: .50.

Diameter (general recipe seed 0, scales 16-28, spacing 0.35; the picker at f x the stated diameter, f 0.5 - 1.5;
label-free choice of f by the median mean score of the kept picks over the good micrographs, chosen on the development
entries among eight statistics): held-out mean AP .437 against .394 at the stated diameter (best f per entry .457;
fixed scales 20-40 at the stated diameter, same seed, .433); development .472 against .457 (best .491). Draws of 20
random good micrographs: .438 (the ten draws' f within one step of each other on 8 of 13 entries, the same f in every
draw on 5; 10 micrographs .435, within one step on 6 of 13); the
first 20 micrographs .442. Extent of the 2D classes as the diameter: development .461. On h1, h2, h3c, f1, t1, t2 the
best f raises the general network from .468 to .534, 29 % of the gap to DeepPick's trained network (.699).

Speed (not under the idle timing protocol; one RTX PRO 4000 Blackwell, 20 random micrographs, warm, binned copies read):
h2 0.030 s per micrograph at one scale, 0.091 s at scales 16-28, 0.198 s at scales 20-40; f1 0.010 / 0.032 / 0.072 s.

## Picking comparison of Supplementary Note 12 (row 34) with this network

Rerun at 62357800d (0.4.4 + this network and its inference defaults) of the campaign's row 34 on its five public sets,
same scripts (`scripts/picking/h2h.py` setup / retrain / pick / chain, `merge_eval.py`), inputs and seeds; every
Celeris arm picked again, the comparator picks (cryoSPARC v5.0.6 Blob / Template Picker, Topaz 0.3.20 pretrained) reused,
and every arm's chain (Extract, Class2D K 50, the automatic class rule) run again on one RTX A5000 per job. The two sets
from our laboratory (D3, N4) are on the workstation that holds them and are pending. Data file:
records/data/picking-vs-cryosparc-044b.json (the campaign's row-34 reading, `score34`).

After 2D at the own operating point (recall at the precision of cryoSPARC's Blob Picker; one Class2D run each);
the campaign at 1cfcef747 / this rerun:

| Set | Blob Picker recall / precision | Celeris blob | DeepPick general | DeepPick retrained | DeepPick general, 2x count | AP general | AP retrained |
|---|---|---|---|---|---|---|---|
| D1 | .71 / .72 ; .71 / .75 | .72 ; .71 | .86 ; .87 | .56 ; .75 | .85 ; .81 | .779 ; .740 | .685 ; .750 |
| D2 | .59 / .18 ; .60 / .17 | .66 ; .66 | .82 ; .73 | .87 ; .76 | .80 ; .73 | .657 ; .572 | .668 ; .468 |
| N1 | .63 / .69 ; .63 / .69 | .66 ; .66 | .42 ; .13 | .00 ; .15 | .51 ; .66 | .758 ; .684 | .703 ; .561 |
| N2 | .78 / .68 ; .73 / .68 | .83 ; .87 | .87 ; .88 | .86 ; .85 | .91 ; .93 | .695 ; .701 | .589 ; .718 |
| N3 | .00 / .00 ; .00 / .01 | .80 ; .80 | .66 ; .84 | .19 ; - | .65 ; .78 | .274 ; .472 | .081 ; - |

- Pick-level AP of the blob and template pickers and of Topaz is the same in both runs (same picks); every after-2D
  number varies between runs of the chain: the Blob Picker's recall changed by up to .05 (N2) and the Celeris blob
  picker's by up to .04 (N2).
- N1 (12 scored micrographs): the general network at the 2x count over three Class2D seeds .66 / .63 / .82 (earlier
  network .51 / .51 / .76).
- N3: the rule kept no class of the general picks of the even half (earlier network: one class), so DeepPick was not
  retrained there; every after-2D number on N3 measures the rule (Note 12).
- D1 and D2 were in the earlier network's training data, D2 is in this one's.

MergePicks on the same five sets (picks of the blob picker and of this network as kept in the rerun; merge at 0.5
diameters, rule rank; `merge_eval.py`; data file records/data/merge-picks-044b.json). Pick level precision / recall; after
2D (one Class2D run, the automatic rule) precision / recall, then the recall of the best class set chosen with the
reference particles:

| Set | blob | deeppick | union | agree | after 2D: blob | deeppick | union | agree |
|---|---|---|---|---|---|---|---|---|
| D1 | .657 / .763 | .533 / .919 | .524 / .911 | .696 / .784 | .919 / .158; .728 | .875 / .224; .866 | .873 / .147; .843 | .941 / .213; .744 |
| D2 | .417 / .656 | .368 / .737 | .328 / .787 | .552 / .624 | .427 / .630; .406 | .393 / .710; .500 | .367 / .729; .436 | .605 / .592; .455 |
| N1 | .587 / .806 | .449 / .945 | .460 / .948 | .601 / .813 | .653 / .670; .714 | .664 / .287; .551 | .656 / .269; .668 | .711 / .573; .688 |
| N2 | .383 / .931 | .342 / .950 | .295 / .948 | .475 / .928 | .447 / .895; .866 | .571 / .889; .866 | .694 / .867; .863 | .536 / .869; .844 |
| N3 | .255 / .804 | .216 / .872 | .184 / .872 | .348 / .793 | .000 / .000; .494 | .390 / .051; .400 | .347 / .040; .355 | .000 / .000; .468 |

- agree: precision above both pickers, recall below deeppick and the highest F1 of the four on 5 of 5.
- union: recall above the better picker on 2 of 5 (D2 +.05, N1 +.003), precision below both on 4 of 5.
- After 2D, the best-class-set recall is highest for one picker alone on every set (deeppick D1, D2; blob N1, N3;
  N2 within .001); with the earlier network the union had it on 4 of 7 (record merge-picks). agree has the highest
  precision of the kept particles on 3 of 5.

## Decision

Shipped in 0.4.4: the network and its inference defaults (`picknet.GENERAL_SCALES`,
`GENERAL_MIN_DIST` 0.35, `GENERAL_THRESHOLD` 0.15). The protocol's clause "no entry lower by more than .03" fails on
pk_h1 (-.068 against the earlier network, whose training data held beta-galactosidase); reported as a trade.

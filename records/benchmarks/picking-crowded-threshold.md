# The automatic blob threshold on crowded micrographs

Question (2026-12-22, after "The pk_h1 blob gap re-examined" in picking-vs-cryosparc.md): the automatic blob pick
leaves .07 - .18 of the deposited particles below its per-micrograph threshold, most of them on crowded micrographs of
low contrast. Why does the count rule keep too few picks there, and is there a label-free rule that keeps more on
crowded micrographs and changes nothing on sparse ones?

Code: main 352114b36 (blob picking as 0.4.4). `scripts/picking/crowded_threshold.py` (the stored candidates of each
set's blob Pick job made again with its settings, voted shape and per-micrograph seed; the occupancy table; rules
offline; arms for the chain), `scripts/picking/h2h.py chain` (own operating point, Class2D K 50, the scripted class
rule, Class2D seeds 0 - 2). Record `records/data/picking-crowded-threshold.json` (cases by ID). Cases as in
picking-vs-cryosparc.md (pk_h3c: the case ID of that record's pk_h3, the same micrographs and picks). Rules were chosen on pk_d1 - d3 and
the seen sets pk_h2 - h4; pk_h1 was read once at the end.

## Why the count rule falls short: the micrograph has no room for the copies' background peaks

The count rule keeps BLOB_KEEP x E peaks, E = max over t of R(t) - N(t) (real peaks above t minus the phase-randomised
copies' peaks above t, per copy; only where R - N is 3 sigma above zero). With R = TP + FP, E = TP - (N - FP): it counts the particles only if the micrograph
holds as many background peaks as a copy. Each copy is normalised by its own local statistics, so its peaks fill the
whole area; on the micrograph particles (and aggregates, carbon, ice) take that area. Background peaks on the micrograph
per copy peak in the score band 1.75 - 2.5 (true background = candidates matching no deposited particle), and E over
the deposited count, by deposited particles per diameter^2 (odd micrographs pooled per band):

| case | particles / d^2 | micrographs | background per copy peak | occupancy (median) | E / deposited |
|---|--:|--:|--:|--:|--:|
| pk_d1 | .41 | 40 | .31 | .47 | .35 |
| pk_h1 | .38 | 12 | .40 | .45 | .38 |
| pk_d3 | .25 | 6 | .25 | .52 | .53 |
| pk_h4 | .24 | 17 | .27 | .47 | .49 |
| pk_d2 | .25 | 8 | .68 | .21 | .43 |
| pk_h2 | .22 | 10 | .20 | .68 | .76 |
| pk_d3 | .11 | 28 | .49 | .27 | .55 |
| pk_h4 | .11 | 80 | .48 | .29 | .62 |
| pk_h3c | .10 | 100 | .63 | .22 | .76 |
| pk_h2 | .13 | 125 | .31 | .53 | 1.03 |
| pk_d3 | .03 | 16 | .80 | .12 | .68 |
| pk_h4 | .03 | 53 | .70 | .13 | 1.56 |
| pk_h3c | .03 | 45 | .81 | .08 | 1.53 |
| pk_h2 | .03 | 15 | .47 | .40 | 2.54 |

At >= .2 particles per d^2 E counts .35 - .53 of the particles on five of the six sets (pk_h2 .76): keep 4 x E keeps
~1.4 - 2 x the particles there, against 2.7 - 10 x on near-empty micrographs, which is the loss below threshold. Occupancy (label-free) = 1 -
real peaks per copy peak between the copies' score quantiles .3 and .7, where few particles score; it follows the true
background deficit (correlation within sets .63 - .98). It does not tell particles from junk: pk_h2's near-empty
micrographs hold aggregates and are about as occupied (.40) as pk_d1's and pk_h1's crowded ones (.47 / .45).

Also measured and not separating crowded micrographs that lose particles from sparse ones that do not (each tried as a
gate): kept density, neighbour counts (a candidate's precision is flat in its neighbour count), nearest-neighbour
distance, real-to-null ratio at the job's median threshold, total peak ratio, median z of real minus copies, E relative
to the job's median, score cumulants (skew, kurtosis, a shot-noise density estimate: correlation with the deposited
count .25 on pk_d1), a two-component fit of the score distribution (degenerate; estimated count correlation -.24 to
.49), a self-consistent occupancy (changes the sparse sets), occupancy alone.

## Rules (offline, kept recall / precision, micrographs changed)

| rule | pk_d1 | pk_d2 | pk_d3 | pk_h2 | pk_h3c | pk_h4 | pk_h1 (once) |
|---|---|---|---|---|---|---|---|
| as now | .763 / .642 | .654 / .418 | .741 / .431 | .931 / .386 | .804 / .255 | .756 / .456 | .804 / .580 |
| capped at the job's median threshold | .794 / .620 (19) | .698 / .377 (7) | .783 / .336 (24) | .931 / .381 (10) | .814 / .222 (73) | .787 / .366 (72) | .867 / .565 (5) |
| count rule with the copies x (1 - occupancy), every micrograph | .794 / .620 (19) | .725 / .296 (13) | .782 / .368 (24) | .931 / .381 (10) | .826 / .199 (130) | .790 / .400 (72) | .850 / .567 (5) |
| the same where occupancy >= .3 and E >= .09 per d^2 | .785 / .626 (17) | as now | as now | as now | .806 / .253 (14) | .762 / .450 (6) | .809 / .578 (2) |
| the same, E >= .12 per d^2 | .772 / .637 (11) | as now | as now | as now | as now | as now | .809 / .578 (2) |

A second door (candidates below the threshold kept where their raw score is above the copies' .9 quantile) added
<= .008 recall on pk_d1 and cost precision elsewhere. The occupancy-corrected E is near the deposited count on the
crowded sets (median per d^2: pk_d1 .56 against .41 deposited, pk_h1 .34 against .38) but ~3 x over on the sparse ones
and does not follow the count from micrograph to micrograph within a crowded set.

## After 2D (gated rule, occupancy >= .3 and E >= .09 per d^2; means of Class2D seeds 0 - 2)

pk_d2, pk_d3 and pk_h2 have the same picks as now. Oracle = the classes with at least half their particles on deposited ones; recall after
2D at precision .6 / .65 / .7 / .8 (classes taken best first by class resolution):

| case | rule | picks R / P | oracle R / P | .6 | .65 | .7 | .8 |
|---|---|---|---|--:|--:|--:|--:|
| pk_d1 | as now | .763 / .642 | .712 / .856 | .763 | .762 | .739 | .688 |
| pk_d1 | gated | .785 / .626 | .726 / .855 | .785 | .773 | .753 | .663 |
| pk_h3c | as now | .804 / .255 | .538 / .658 | .304 | .233 | .121 | .036 |
| pk_h3c | gated | .806 / .253 | .509 / .670 | .384 | .301 | .140 | .000 |
| pk_h4 | as now | .756 / .456 | .654 / .763 | .378 | .329 | .294 | .176 |
| pk_h4 | gated | .762 / .450 | .657 / .768 | .404 | .319 | .319 | .081 |

Seed spread is large on pk_h3c and pk_h4 (recall at .6, as now: .23 / .43 / .25 and .58 / .22 / .33). The gated rule
helps pk_d1 at .6 - .7 and loses at .8 on all three sets and in oracle recall on pk_h3c (-.029); on pk_h1 it changes 2
of 12 micrographs for +.005 recall (the chain was not run).

## Verdict

No change to the blob threshold. The cause is identified: the null copies' background peaks are counted as if the
micrograph had the copies' free area, so on crowded micrographs the excess E (the count rule) is .35 - .53 of the
particle count on five of six sets. The occupancy estimate measures the missing area but does not separate particles from junk, and
every rule built on it, or on the other label-free quantities above, either changes the sparse sets' precision or is a
two-constant gate that gains .01 - .02 raw recall on one development set and is not better after 2D on every set. An
estimate of how much of the occupied area is particles (not junk) is what is missing; a learned per-micrograph count
or the learned picker's own threshold is the route for crowded data.

## Follow-up: a learned particle count, and the learned picker's confirmation (2026-12-22)

Question: does a per-micrograph particle count (or particle area) from the shipped networks give the count rule what
the occupancy lacks? Code: the same base, `crowded_threshold.py feat / counts / after`, the sets' stored candidates as
above. Records `records/data/picking-crowded-threshold-learned-{counts,sweep,after_a,after_b,after_c}.json`. pk_h1 was
not read in this follow-up (no rule passed the development sets).

Training data of the networks (training/<network>/ manifests): the general learned picker and the regions network are
trained on micrographs of pk_d1, pk_d2 and pk_d3, the junk network's particle sets include pk_d1 and pk_d2. None of the
three holds pk_h1, pk_h2 or pk_h3c; pk_h4 is the same sample as pk_d3 but none of its micrographs is in a manifest.
Numbers of learned-picker rules on pk_d1 - d3 are therefore optimistic.

Per-micrograph quantities (odd micrographs; GPU time per micrograph, medians, one card):

| case | junk share, median | learned count (4 scales, p >= .3) / deposited: sparse / mid / crowded | correlation with deposited | ms: junk / learned 1 scale / 4 scales |
|---|---|---|--:|---|
| pk_d1 | .016 | - / 3.3 / 1.13 | .72 | 9 / 53 / 170 |
| pk_d2 | .00 - .01 | - / 2.7 / 2.2 | .79 | 5 / 32 / 98 |
| pk_d3 | .10 / .02 / .02 | 11.2 / 2.6 / 1.5 | .23 | 4 / 16 / 49 |
| pk_h2 | <= .001 | 5.4 / 2.0 / 1.5 | .69 | 8 / 38 / 123 |
| pk_h3c | <= .003 | 4.1 / 1.8 / 1.5 | .70 | 8 / 25 / 81 |
| pk_h4 | .08 / .02 / .01 | 7.7 / 2.3 / 1.5 | .47 | 4 / 18 / 58 |

(sparse / mid / crowded: < .05, .05 - .2, >= .2 deposited particles per d^2.) The junk network finds almost no junk on
pk_h2's near-empty micrographs, whose occupancy (.40) is aggregates by eye: junk-free occupancy equals occupancy there.
The learned count is 1.1 - 1.6 x the deposited count on crowded micrographs (pk_d2 2.2) but 4 - 11 x on near-empty ones.

Count rules (offline, kept recall / precision; added precision = of the picks a rule adds):

| rule | pk_d1 | pk_d2 | pk_d3 | pk_h2 | pk_h3c | pk_h4 |
|---|---|---|---|---|---|---|
| as now | .763 / .642 | .654 / .418 | .741 / .431 | .931 / .386 | .804 / .255 | .756 / .456 |
| count rule told the deposited count, keep 1.5 x (oracle) | .793 / .622 (.35) | .685 / .398 (.20) | .753 / .429 (.31) | as now | .805 / .255 | .764 / .452 (.25) |
| keep 2 x the learned count | .794 / .620 (.34) | .775 / .254 (.08) | .804 / .305 (.07) | .931 / .384 | .826 / .216 (.03) | .802 / .355 (.08) |
| occupancy without the junk network's area | .794 / .620 | .722 / .297 | .776 / .380 | .931 / .381 | .826 / .200 | .788 / .403 |

Even the true count adds candidates of precision .19 - .35 (pk_d1's gain is capped by the 1.75 score floor): what limits
the crowded micrographs is the ranking of the low-score candidates, not the count. A learned count inflates on the
sparse micrographs and costs .04 - .16 precision on four sets.

Learned confirmation: keep as now, plus the eligible candidates below the threshold that the general learned picker
(4 scales, its picks with p >= .5) also picks within .25 d; with the 1.75 floor (door5_4) or without (door5_4nf).
Added precision .15 - .80 (door5_4: pk_d1 .80, pk_d2 .37, pk_d3 .15, pk_h2 .15, pk_h3c .25, pk_h4 .18). Gating it to
micrographs where the learned picker confirms >= .4 of the kept picks, a band below the threshold, or p >= .7 changed
mostly pk_h2 / pk_h3c and left pk_d3 / pk_h4's low added precision (.13 - .25). After 2D (Class2D seeds 0 - 2;
pk_h3c 0 - 5 for as now and door5_4, 0 - 2 for door5_4nf):

| case | rule | picks R / P | oracle R / P | .6 | .7 | .8 |
|---|---|---|---|--:|--:|--:|
| pk_d1 | as now | .763 / .642 | .712 / .856 | .763 | .739 | .688 |
| pk_d1 | door5_4 | .787 / .646 | .720 / .866 | .787 | .763 | .711 |
| pk_d1 | door5_4nf | .815 / .649 | .758 / .854 | .815 | .794 | .709 |
| pk_d2 | as now | .654 / .418 | .443 / .815 | .447 | .412 | .396 |
| pk_d2 | door5_4 | .705 / .414 | .436 / .828 | .521 | .465 | .402 |
| pk_d2 | door5_4nf | .708 / .414 | .454 / .813 | .544 | .488 | .387 |
| pk_d3 | as now | .742 / .431 | .660 / .711 | .176 | .147 | .147 |
| pk_d3 | door5_4 | .784 / .391 | .638 / .719 | .108 | .108 | .108 |
| pk_d3 | door5_4nf | .831 / .392 | .664 / .719 | .173 | .173 | .108 |
| pk_h2 | as now | .931 / .386 | .859 / .790 | .848 | .830 | .632 |
| pk_h2 | door5_4 | .931 / .386 | .865 / .788 | .854 | .848 | .664 |
| pk_h2 | door5_4nf | .934 / .386 | .863 / .790 | .852 | .819 | .546 |
| pk_h3c | as now (6 seeds) | .804 / .255 | .528 / .666 | .344 | .140 | .000 |
| pk_h3c | door5_4 (6 seeds) | .816 / .255 | .490 / .680 | .349 | .140 | .000 |
| pk_h3c | door5_4nf | .822 / .255 | .452 / .701 | .445 | .225 | .000 |
| pk_h4 | as now | .756 / .456 | .654 / .763 | .378 | .294 | .176 |
| pk_h4 | door5_4 | .786 / .431 | .679 / .761 | .496 | .308 | .246 |
| pk_h4 | door5_4nf | .829 / .432 | .726 / .741 | .400 | .372 | .239 |

Verdict: no change. door5_4 helps after 2D on pk_d1 and pk_h4 at every precision and on pk_d2 at .6 - .8 (oracle recall
-.007), but loses on pk_d3 at every precision and in oracle recall on pk_h3c (-.038, 6 seeds). door5_4nf loses on pk_d3
at .6 and .8, on pk_d2 at .8, on pk_h2 at .8 (seed spread there .44 - .72) and in oracle recall on pk_h3c (-.080 on
seeds 0 - 2). The learned picker's extra picks below the blob threshold are
particles on crowded micrographs of high contrast and mostly junk on low-contrast sparse ones, and no label-free
quantity measured here (agreement share, learned count, junk share, occupancy) tells the two apart per micrograph.

## Opt-in preset (2026-12-22): Pick `learned_confirm`, preset "Crowded micrographs (learned confirmation)"

Decision of 2026-12-22: the learned confirmation ships as an opt-in Pick setting (`learned_confirm`, off by default)
with a built-in preset for crowded micrographs; the default picking is unchanged. The shipped rule is door5_4, the rule
taken through 2D (decision of 2026-12-23; until then it had the agreement gate of door5_4g4 - the general network
confirms >= .4 of the picks the automatic threshold keeps, >= 5 kept - which was measured offline only and is now off,
`picking.CONFIRM_AGREE` 0); its confirming picks pass that network's own filters (inside the real area, contamination,
P(ice) >= .05 with picks on junk left out), as in `feat`. Offline, the gate left pk_d1 unchanged (30212 picks either
way) and removed some additions elsewhere (pk_d2 4382 -> 4319, pk_h3c 25170 -> 24842, pk_h4 12243 -> 12115 picks), so
the check of the shipped code on pk_d1 below holds for either form.

Training data caveat (applies to every number of this follow-up): DeepPick's general network (picknet) and the regions
network were trained on micrographs of pk_d1, pk_d2 and pk_d3, and the junk network's particle sets include pk_d1 and
pk_d2 (training/<network>/ manifests). The confirmation's gains on pk_d1 and pk_d2 are therefore optimistic; pk_h2,
pk_h3c and pk_h4 are in no manifest (pk_h4 is pk_d3's sample, none of its micrographs in a manifest), and pk_h4's gain
after 2D (recall at precision .6 .378 -> .496) is the held-out evidence.

Check of the shipped code on pk_d1 (the crowded development set; its 42 odd micrographs, `h2h.py pick` arms blob_now =
defaults and blob_lc = learned_confirm on, same TITAN RTX card, LSF shared mode; kept picks matched one to one within
.25 d):

| arm | kept | kept recall | kept precision | job time (42 micrographs) |
|---|--:|--:|--:|--:|
| defaults (learned_confirm off) | 28793 | .763 | .657 | 54.8 s |
| learned_confirm on (the preset) | 29516 | .787 | .661 | 65.9 s |
| gappick3's blob job (archived arm) | 28793 | .763 | .657 | - |
| offline door5_4 (the stored candidates) | 30212 | .787 | .646 | - |

The defaults reproduce the earlier blob job exactly (default-off path unchanged). The preset adds 723 picks at recall
.763 -> .787, as the offline rule (724 added, .787); the offline rows' lower precision is the dump's missing micrograph-edge
`inside` limit (its own row .763 / .642 at 29488 picks), not the rule. A first build without the network's region and
edge filters kept 29517 (one pick more).

# Subtomogram averaging: a second round of tilt fits against the last map (2026-12-22)

Status: DIAGNOSIS + OPTION (rounds 2 by default on 2026-12-22; decision of 2026-12-23: one round by default, two to
four opt-in - each round adds 30-60 min and HIV-1 CA was neutral). The workflows *Tilt series to a refined map* and
*Picks to a refined map* can run their last block (TomoCtfRefine, TomoPolish, TomoExtract at crop 224, TomoRefine3D
*Bin 1 with local motion*) more than once (`jobworkflows.TOMO_ROUNDS`, rounds 1 to 4 on the workflow's page).

Question: case B of records/benchmarks/sta-public.md (EMPIAR-10499, 65 in-cell tilt series, 70S ribosome, no gold)
reads 5.3 A against the deposited M map's 3.5 A. Which stage loses, and does gap/gaptomo's tilt-axis check
(`axis_common_line`) change it?

Method: replays on copies of the pre-registered C-def s0 project (its jobs 001-017 as recorded; every new job a copy of
the recorded job's settings with the stated changes, run inline). Code gap/gaptomo 3bfecc16f. Cards: RTX PRO 4500
Blackwell unless stated. Scorer: records/benchmarks/sta-public.md's case B scorer (scripts/tomo_gap_score.py, frame
EMD-11650 mirrored at 1.7005 A, box 190, mask 2.96e6 A^3, 8P7X docked, global placement first; primary map-model mean
FSC 6-4.5 A). The scorer reproduces the recorded job 017 exactly (5.236 / 5.297 A, model 0.6402 / 0.3881 / 0.0786).
Development case: case A (EMPIAR-10164, HIV-1 CA, five tutorial series), scored in RELION's tutorial mask (psta
scorer of records/benchmarks/sta-hiv-gap.md: relion_postprocess on the halves aligned onto job078, 5L93).

## Case B: stage by stage

| Stage | measurement | finding |
|---|---|---|
| TomoAlign with `axis_common_line` (new TomoAlign on job 002) | the check ran on 5 of 65 series (the others: beads seen or no landmark base), adopted on 0 (turns -0.1 to 0.43 deg, halves disagree or < 0.4 deg); 58 of 65 series same engine (7 near-tie engine swaps), \|d psi\| mean 0.026, max 0.433 deg; mean residual 6.1 vs 6.68 A; 3,812 s | no change on case B; the chain was not continued from it |
| Code drift (job 017 repeated with this code) | 5.29 A job; scorer 5.209 A, model 0.6405 / 0.3882 / 0.0791 | neutral |
| Hand of the per-particle defocus (TomoReconstructParticle at 017's poses, 22,817 particles) | hand auto: 5.304 A, model 0.6232 / 0.3708 / 0.0710; hand +1: 6.845 A, 0.3910 / 0.0565 / -0.0089 | the series hand is right; the per-particle defocus matters on this 1,600 A thick sample |
| Refinements of the recorded chain | bin 2 10.62 A, bin 1 9.33 A (8.82 A from its first iteration on), final 5.29 A | the bin-1 refinement does not improve on its start |
| Tilt fits of the recorded chain | CtfRefine 1 against the 10.6 A map: 569 tilts fitted, 457 not confirmed, \|d df\| median 239 A; CtfRefine 2 against the 9.33 A map: 616 fitted, 417 not confirmed, 131 A; Polish 2: 895 of 1,040 tilt shifts not confirmed | every tilt fit is made against a map of 9-11 A |
| Polish `motion` on (today's default; the recorded jobs had it off) | final 5.22 A; scorer 5.109 A, model 0.6622 / 0.4237 / 0.0934 | +0.036 at 6-4.5 A: today's one-round baseline |
| A second round on the recorded chain (motion off as recorded) | CtfRefine against the 5.29 A map: 914 fitted, 125 not confirmed, \|d df\| 187 A, fit to 5.29 A; Polish: shifts median 0.08 A, no warp kept; final 4.59 A; scorer 4.506 A, model 0.6994 / 0.5510 / 0.2628 | +0.163 at 6-4.5 A, +0.184 at 4.5-3.5 A |
| A second round on today's defaults (motion on; on the row above) | CtfRefine against the 5.22 A map: 944 fitted, 95 not confirmed, \|d df\| 186 A; Polish shifts median 0.08 A, no warp kept; final 4.43 A; scorer 4.354 A, model 0.7169 / 0.5775 / 0.2989 | +0.154 at 6-4.5 A, +0.206 at 4.5-3.5 A against today's one round |
| A third round (on the recorded chain's second round, motion off; RTX 2080 Ti) | CtfRefine against the 4.59 A map: 929 fitted, 110 not confirmed, \|d df\| 58 A; final 4.43 A; scorer 4.383 A, model 0.7039 / 0.5636 / 0.2868 | +0.013 at 6-4.5 A, +0.024 at 4.5-3.5 A over two rounds: diminishing; rounds 3 is an option, not the default |

Diagnosis: the tilt fits. Each CtfRefine / Polish can fit only as far as its reference map resolves; in the recorded
chain both cycles fit against 9-11 A maps, and the defocus of a tilt is poorly constrained there (the first CTF zero
of these tilts is at a median 24 A). The final refinement's local motion takes the map to 5.3 A, but no tilt fit
ever sees that map. A second round fits the defoci against it (914 tilts confirmed instead of 616) and the map moves
to 4.5 A. Of the second round's fits the defocus offsets are the larger part (its Polish changes the shifts by a
median 0.08 A and keeps no warp); the attribution runs below show the defocus refit is all of it.

## Attribution (case B, second round on the recorded chain; each arm from job 017's map and poses)

| Arm | final (job) | scorer (A) | model 8-6 / 6-4.5 / 4.5-3.5 |
|---|---|---|---|
| no new fits (re-extracted with the recorded tilt series, refined again) | 5.29 A | 5.195 | 0.6370 / 0.3921 / 0.0802 |
| new CtfRefine only (recorded polish) | 4.59 A | 4.517 | 0.7030 / 0.5510 / 0.2630 |
| new Polish only (recorded CTF) | 5.29 A | 5.198 | 0.6452 / 0.3979 / 0.0813 |
| both (the second round above) | 4.59 A | 4.506 | 0.6994 / 0.5510 / 0.2628 |

Another refinement alone gives nothing (+0.004), a new polish +0.010; the new per-tilt defocus offsets give the
whole gain (+0.163).

## Development case A (HIV-1 CA, five tutorial series)

| Arm | particles in map | relion_postprocess, RELION's mask (interp. A) | Celeris scorer (A) | model 8-6 / 6-4.5 / 4.5-3.5 |
|---|---|---|---|---|
| Workflow one round (job 205; Polish motion off, include_dropped off as made then) | 14,701 | 3.504 | 3.534 | 0.6696 / 0.6934 / 0.4776 |
| + a second round, same settings (14,673 extracted, 11,738 in the map) | 11,738 | 3.477 | 3.476 | 0.6744 / 0.7021 / 0.4955 |
| One round, today's defaults (Polish motion on, include_dropped on; replayed from job 201, the bin-1 refinement) | 14,701 | 3.480 | 3.504 | 0.6697 / 0.6950 / 0.4797 |
| Two rounds, today's defaults (18,333 extracted, 14,665 in the map) | 14,665 | 3.498 | 3.503 | 0.6720 / 0.6960 / 0.4899 |

On case A the second round is neutral to slightly positive: the model FSC rises in every band (+0.002 / +0.001 /
+0.010), relion_postprocess's mean FSC 4.5-3.5 A 0.443 -> 0.465, and the 0.143 crossing moves by 0.018 A (FSC noise,
~0.05 A). Its first round already fits the tilts against a 4.1 A bin-1 map (CtfRefine of the second round: \|d df\|
median 28 A against case B's 186 A).

## Cost

One round on case B: CtfRefine 585-659 s, Polish 273 s (motion off) / 700 s (motion on), TomoExtract 263-284 s,
TomoRefine3D 1,550 s; about 45-55 min on an RTX PRO 4500 Blackwell. Case A: 300 + 126 + 145 + 1,175 s.

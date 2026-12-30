# Pick: the automatic threshold, the junk network and ManualPick's junk zones

**Provenance.** Transcribed, not recomputed, from the messages of commits d78bab23a, ebe34be6c, 82ba7e6fe,
5c5323fc4 and 66c06e704 (named per section). Every number here is stated in a commit message; no archived run
output. Reproduction: the junk network's evaluation is training/regions/junk_eval.py (commands in docs/training.md);
the threshold and junk-zone sections have no shipped script.

Values copied from the commits that added each step (hashes below); training, data and validation commands are in
docs/training.md ("Junk network") and `training/regions/junk_eval.py`. No value was recomputed for this page.

## Data

- Hand-drawn masks: the MicrographCleaner data set (Sanchez-Garcia et al. 2020; CC BY 4.0). Seven of its masked sets
  are test sets, never trained on: EMPIAR-10061, 10081, 10090, 10175, 10203, 10217 and one set without an entry.
- Picks: the automatic blob picker's picks on those seven sets; "on marked junk" / "on clean ice" by the masks.
- Picking sets with curated particles, not used for training: eight (EMPIAR-10081, 10345, 10590, 10669,
  beta-galactosidase and three of our own sets).

## The network (commit d78bab23a, 2026-12-17)

| | value |
|---|---|
| average precision per map pixel against the masks, seven test sets (mean) | 0.75 (a second training start: 0.71) |
| the same for the region network's edge and contamination classes | 0.37 |
| automatic blob picks on marked junk removed: region limit alone / with the junk network and the carbon rule | 0.2 % / 32.7 % |
| picks on clean ice removed, with the junk network and the carbon rule | 1.3 % |
| curated particles left out, eight picking sets (mean): before / with the network | 0.2 % / 1.0 % |

## Small dark specks (commit ebe34be6c, 2026-12-17)

A pick with P(junk) > 0.3 whose centre is darker than its ring by more than two robust spreads is left out too.

| | without the speck rule | with it |
|---|---|---|
| picks on marked junk removed (seven test sets) | 32.7 % | 35.9 % |
| picks on clean ice removed | 1.27 % | 1.37 % |
| curated particles left out, eight picking sets (mean) | 1.01 % | 1.10 % |
| the same, highest set (EMPIAR-10669) | 3.51 % | 3.79 % |

## ManualPick's junk zones (commit 82ba7e6fe, 2026-12-17)

Zones grown by one particle diameter around the regions, with and without the junk network's cells (`zone_junk`).

| | without the network's junk | with it |
|---|---|---|
| blob picks in zones, seven test sets: on marked junk / on clean ice | 25.2 % / 1.29 % | 44.8 % / 2.46 % |
| curated particles in zones, eight picking sets (mean) | 1.61 % | 2.04 % |
| the same, highest set (particles on the carbon film) | 4.00 % | 5.73 % |

## The automatic threshold

Commit 5c5323fc4 (2026-11-08). The automatic blob's threshold became the lower of the ratio rule (0.75) and the excess rule (the best 4 x E peaks).
beta-galactosidase, EMPIAR-10204 (the RELION tutorial's 24 movies, the same chain otherwise):

| threshold | picks | recall of the RELION particle set | Refine3D |
|---|---:|---:|---:|
| ratio rule alone | 3,980 | 0.53 | 3.16 Å |
| lower of the ratio and excess rules | 5,100 | 0.63 | 3.09 Å |

The per-micrograph noise warning (commit 66c06e704, 2026-11-08) flags a micrograph whose best candidate does not beat
the highest peak of each of 4 random-phase copies. Tried as a threshold instead (keep only the candidates above every
copy's highest peak when fewer than 3 are), on EMPIAR-10204 (24 micrographs; true = within a quarter diameter of a
RELION particle) it lowered the picks from 5,060 to 4,461 and the true picks from 2,845 to 2,487; it ships as a
warning only.

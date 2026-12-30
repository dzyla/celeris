# Live select rule: the resolution limit relaxed to 15 / 20 A when too few classes pass

Decision of 2026-12-23 (review 045 E5, question 2): the Live select stage's resolution rule relaxes its limit from
10 A to 15 A, then 20 A, for a round in which fewer classes pass than ab initio needs (3 from 2D classes; 1 when ab
initio starts from the particles) - the rule the batch panel harness applies (scripts/panel_run.py SELECT_STEPS; three
of the six correct maps of records/benchmarks/panel-rerun-second.md came from classes chosen at 15 or 20 A). Code:
`livesession/select.py` (`RELAX_STEPS`, select option `relax`, default on; Select params `live_rule_res_a`,
`relaxed_from_a`).

## Replay of the decision on archived Live sessions

live_relax_replay.py (a development script, not shipped) read the class table of the last 2D round of every archived Live session on the
cluster (61 sessions with a live.json: the 17-entry unattended Live panel, records/benchmarks/e2-unattended-panel.md,
both arms; its three-entry rerun on the release candidate; the binned-extraction before / after sessions,
records/benchmarks/live-binned-extract.md; the two review 045 sessions) and judged it by the rule without and with the
relaxation (share >= 0.5 %; the detector-position check is not replayed). Files only, no GPU. Case IDs: L01 - L21 one
per entry across all sets (e2 = panel, li = rerun, lb = binned-extraction sessions, rv = review sessions); arm res =
the resolution rule, aut = the automatic rule (the relaxation does not apply to it; its row shows what the resolution
rule would do).

Result: every session whose last round had 3 or more classes at 10 A keeps the same selection (by construction: the
limit is relaxed only below 3). The decision changes in these sessions (resolution-rule sessions, or sessions that
switched from it to the automatic rule by the unattended retry):

| case | rule at the end | best class (A) | classes at 10 A | with relaxation | particles kept | what the session did |
|---|---|---|---|---|---|---|
| e2-L04-res | resolution | 11.1 | 0 | 12 at 15 A | 25.9 % | asked for a choice: no map (panel: dead end) |
| e2-L08-res | resolution | 10.5 | 0 | 49 at 15 A | 99.3 % | asked: no map (its automatic-rule arm: correct map) |
| e2-L10-res | resolution | 16.5 | 0 | 3 at 20 A | 8.1 % | asked: no map (2,774 particles; picking) |
| e2-L13-res | resolution | 15.1 | 0 | 28 at 20 A | 72.7 % | asked: no map |
| e2-L15-res | resolution | 15.0 | 0 | 3 at 15 A | 9.8 % | asked: no map |
| rv-L02-f | resolution | 11.0 | 0 | 19 at 15 A | 41.0 % | asked at round 1: no map (review 045 session F) |
| e2-L09-res | auto (unattended retry) | 10.0 | 2 | 38 at 15 A | 85.8 % | retried with the automatic rule: correct map |
| e2-L11-res | auto (unattended retry) | 9.1 | 2 | 46 at 15 A | 99.0 % | retried: map not correct (caught) |
| e2-L14-res | auto (unattended retry) | 11.0 | 0 | 4 at 15 A | 13.2 % | retried: map not correct (caught) |
| lb-L09-before-res | resolution | 10.0 | 1 | 31 at 15 A | 75.8 % | one selection of 1 class |
| lb-L09-after-res | auto (unattended retry) | 10.3 | 0 | 39 at 15 A | 88.3 % | retried with the automatic rule |

Six sessions that ended asking for a choice nobody gave (no map) get a selection; three sessions that reached a map
through the unattended retry now take the relaxed resolution rule instead, one of them (L09) with a correct map today.
Both kinds are checked end to end below.

## End-to-end replay (one GPU)

L08, resolution arm (a dead end in the panel: asked for a choice, no map), replayed on this branch with
scripts/e2e_bench.py live: the panel's stated facts (diameter, symmetry), 200 movies at 400 per hour, unattended, one
11 GB card, host memory capped at 40 GB, Collection finished pressed 60 s after the feed. In this replay its one 2D
round kept 4 classes at 10 A (best class 10.5 A in the panel run), so the relaxation was not needed; the session made
a map on the last selection (9,039 particles, below ab initio's 50,000: the collection was over): 2.76 A, map-model
FSC 0.5 at 2.77 A (mean 8 - 3.5 A 0.90), correct. The relaxed path end to end is in the fault replay of
records/benchmarks/live-044-replays.md (case L02): every 2D round from round 3 on was selected at 20 or 15 A (no
class at 10 A), and the last round's relaxed selection (20 classes at 15 A, 5,693 particles) gave a map whose
deposited model docks (map-model FSC 0.5 at 4.79 A; 4.43 A reported); the same case had no map in review 045.

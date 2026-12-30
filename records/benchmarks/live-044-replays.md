# Live 0.4.4 owner decisions: real-data replays (review 045 follow-up)

Code: branch fix/live-044 (Collection finished as the end signal, the select rule's relaxation to 15 / 20 A,
notifications, the node fixes). Cluster nodes, ONE card per session (an 11 GB card; the review's Session A had a
24 GB card), host memory capped at 40 GB, the session ticked by its own dashboard. Case IDs as in
records/benchmarks/live-select-relax.md. Scores: scripts/e2e_bench.py's map-model check against the deposited model
(hand fixed by the docking; ab initio's hand is arbitrary).

## L01 (Session A's protocol): unattended, D7, 100 movies at 400 per hour

scripts/e2e_bench.py live, the panel's stated facts (diameter, symmetry), Unattended on; the harness pressed
Collection finished 60 s after its last movie.

| Measure | This branch | Review 045 Session A (main, 24 GB card) |
|---|---|---|
| user actions | 3, all at setup | 3, all at setup |
| feed | 912 s | about 900 s |
| collection over | 994 s (Collection finished at 973 s) | 1,609 s (inferred from 600 s without a movie) |
| selection used for 3D | 35 of 50 classes, 45,742 particles (the last round, below ab initio's 50,000: the collection was over) | 49,665 particles (round 4) |
| ab initio queued | 1,563 s | 2,311 s |
| refinement queued / done | 2,254 s / about 2,950 s | first refined map 4,918 s |
| result | 3.01 A (Nyquist of the 11 GB card's box: 256 px at 1.48 A/px is 2.96 A); map-model FSC 0.5 at 2.98 A, mean 8 - 3.5 A 0.88: correct | 2.69 A; map-model FSC 0.5 at 2.78 A, mean 8 - 3.5 A 0.88: correct |

The defaults still give the correct map; the end of the collection comes with the button instead of 10 minutes of
silence. The resolution is limited by the smaller card's box here, not by the selection.

## L08: resolution rule, O, 200 movies at 400 per hour

The entry whose resolution arm ended without a map in the unattended panel (asked for a choice nobody gave). Same
harness and settings. Its one 2D round kept 4 classes at 10 A, so the relaxation was not needed in this replay; the
session made its map on the last selection (9,039 particles): 2.76 A, map-model FSC 0.5 at 2.77 A, mean 8 - 3.5 A
0.90: correct. Collection finished at 1,875 s, over at 1,884 s, selection at 2,124 s, refinement queued at 2,392 s,
done by 2,641 s.

## L02 (Session F's protocol): fault replay with a long pause and the button

live_faults.py (a development script, not shipped), 100 movies at 6 per minute, 2D thresholds lowered to 3,000 particles (the replay's
choice, as in the review), faults: a truncated movie at 15, a corrupt one at 18, the 2D job killed at 35, the feed
paused 900 s at 50, ab initio killed at 70, the refinement and the dashboard killed at 85, the dashboard killed at 95;
Collection finished pressed 60 s after the feed.

| Check | Review 045 Session F (main) | This branch |
|---|---|---|
| truncated + corrupt movie | 98 of 100 processed, both left out | 98 of 100 processed, both left out |
| SIGKILL of the running 2D job | restarted, "after an out-of-memory kill" (E12) | restarted from its round 1, no out-of-memory claim |
| quiet periods of 15 min (the 900 s pause; the harness holding the feed twice while it waited 900 s for a 3D job) | "the collection is over" declared 5 times, the streams queued again each time | 3 times "the session is paused and makes nothing final"; "the collection is over" once, at Collection finished |
| 2D rounds and selections | round 1 (best class 15.9 A): asked for a choice by hand, rounds 2 - 4 never looked at; no map | rounds 2 - 10: round 2 two classes at 20 A (too few, said so: "relaxed up to 20 A: 2 there"); rounds 3 - 10 selected at 20 / 15 A (4 - 20 classes, 670 - 5,693 particles); the review flagged the small shares (7.6 %) |
| ab initio | never ran | waited for 8,000 particles or Collection finished while collecting (no relaxed selection made final by a pause); after the button, the last round (round 10 on all 13,563 particles) gave 20 classes at 15 A, 5,693 particles: ab initio 5.97 A |
| refinement | never ran | 4.43 A (1.51 A/px, box 400) on 5,693 particles; map-model FSC 0.5 at 4.79 A against the deposited 80S model, mean FSC 8 - 5 A 0.62: the fold is right (mirrored hand, as ab initio's hand is arbitrary) |
| notification | - | "ended" listed 189 s after the last job ended (ENDED_SETTLE_S 180 s); no webhook set, nothing sent |
| dashboard killed 3 times | jobs went on | jobs went on, the session resumed at each restart |

Not exercised: killing ab initio and the refinement (the harness waited 900 s at movies 70 and 85 for a 3D job that,
by design, waits for the button or 8,000 particles; it ran only after the feed).

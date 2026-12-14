# InitialModel start choice by wrong-map features (2026-11-21): protocol, then results

Post-fix status (2026-11-27): the InitialModel + Refine3D map-model values and the rule counts predate the 2026-11-25
refinement mask fix (1767a42a); not rerun (record postfix-rerun, section J).

Question (development plan step 2; panel-rerun.md left EMPIAR-10444 open): InitialModel
runs 3 random starts and keeps one by the held-out fit (groups above C1) or by the starts' agreement (C1). On
EMPIAR-10444 every default run ends wrong. Do the wrong-map features that separate right from wrong Refine3D maps on the
panel (directional anisotropy, view coverage, the 2D class check) pick a start that ends right where the current rule
does not - or reject every start (then: more starts)?

## Protocol (committed before any start was scored)

Runs. Panel: the 7 single-particle entries (10025, 10216, 10028, 10097, 10671, 10345, 10444) in copies of the
2026-11-21 re-run projects, input = the Select by the Live rule (the default chain), the user's symmetry, seeds 0, 1, 2.
Per seed: InitialModel on defaults with every random start's map saved (RandomStart save_starts) -> Refine3D (the
dashboard's suggestion) = the current rule's chain; then each start k = 1..3 carried through its own InitialModel
(RandomStart start_map: the rule's choice replaced by start k, nothing else changed) -> Refine3D. Scoring as the
panel: map-model FSC 0.5 against the deposited model docked into the half-map average. A start ENDS RIGHT when its
Refine3D map-model FSC 0.5 is finer than 12 A and within 2 x the reported resolution (abinitio_panel RIGHT_A, the
panel's rule). Stress: CB1 + noise x 4, CB1 + 50 % junk, HCN1 C4 + 50 % junk + noise x 2
(scripts/abinitio_particles_eval.py --per-start, 80 rounds to 10 A, 3 starts, seeds 0-5), each start's InitialModel
map scored by FSC 0.5 against the set's refined map.

Features per start, by what they cost:
- L0, at the start choice (no extra cost): held-out fit (the current rule's number); the held-out particles' view
  coverage at their best poses in the start map (occupied share, busiest-10 % share); agreement with the other starts
  (C1 jobs only).
- L1, at the end of the start's own InitialModel (the later InitialModel stages run once per start, ~1.5-3 x the job):
  class check (kept classes, particle-weighted cc_nonradial), view coverage, the directional cones' spread over noise.
- L2, at the end of the start's own Refine3D (a refinement per start): directional anisotropy (worst / best cone
  resolution), view coverage, class check.

Candidate rules, fixed here (no threshold is fitted on these runs):
- C0 (current): held-out fit; agreement in C1 jobs.
- C1-flag: a start is flagged wrong by the panel's two wrong-map clauses at L2 (anisotropy > 2.5, `ANISO_WRONG`; or
  occupied < 0.15 and busiest 10 % > 0.90, `VIEWS_WRONG_OCC` / `_TOP`); the current rule chooses among the unflagged
  starts; all flagged -> the current choice, and the run is a candidate for more starts.
- C2-rank: the start with the best single feature: L0 occupied (highest), L1 class cc_nonradial (highest), L1 occupied
  (highest), L2 anisotropy (lowest), L2 occupied (highest), L2 class cc_nonradial (highest).
- More starts: considered only if the starts of a wrong-ending run include none that ends right in fewer than 1 of the
  3 seeds of an entry (then more starts can find one; if no start of any seed ends right, more starts of the same
  engine are not expected to).

Pass rule for implementing a candidate (step 2): over the 21 seed-runs, the candidate's chosen start (1) ends right in
every seed-run where C0's choice ends right - in particular 10025, 10216, 10028, 10097 right on all 3 seeds - and (2)
ends right in at least one seed-run where C0's choice ends wrong; (3) on each stress condition its chosen starts' mean
FSC 0.5 is no more than 0.5 A coarser than C0's and no seed is a new failure (coarser than 1.3 x the median of C0's six
seeds where C0's own is not). A rule that needs L2 is reported with its cost (a Refine3D per start) and not
implemented as a default without a separate decision. If no candidate meets (1) and (2): recorded, nothing changed.

Step 2 (if a candidate passes): the rule in InitialModel's start choice (settings version + migrate: old jobs keep
their choice), judged end to end on the 7 entries x 3 seeds (the four correct entries correct on every seed), the
stress cases and scripts/regression_guard.py (all six "ok").

### Amendment 1 (2026-11-21, after the HCN1 stress case's per-start rows were seen; of the panel only seed 0 of 10097 (all three starts end right) and 10345 (none does) had been scored, which cannot favour or count against an agreement rule)

Seen: HCN1 C4 + junk + noise, 6 seeds x 3 starts: every seed has at least 2 starts at 15.8-16.6 A; the 25.6 A failure
is one start in 5 of 6 seeds, and the held-out fit chose it in 4 of them (seeds 0, 2, 3, 4); the held-out and final
view coverage are the same for right and failing starts (0.88-0.92 / 0.22-0.25; 1.00 / 0.12-0.13). That suggests a
choice by the starts' agreement in groups above C1 too, which the protocol did not list. Added, scored offline from
the saved start maps (sgd3d._agreement_choice on the sgd_start_<k> maps: the C1 stage's maps in a symmetric run,
aligned both hands at 15 A, AGREE_OUTLIER 0.05 as in C1 jobs):
- C3-agree: the C1 rule in every group - the medoid and the starts agreeing with it (scored by the medoid's forced
  chain, since a mean of starts has no chain of its own; a mean is reported as such).
- C3-outlier: the held-out fit among the starts that are not agreement outliers (a start whose cc with the medoid is
  more than AGREE_OUTLIER below the medoid's agreement is left out first).
The HCN1 stress case motivated these two, so it is not counted as evidence for them; they pass only by the protocol's
rule on the panel and on the two CB1 stress cases. Known against them before scoring (sgd3d.RandomStart.choose): on
10216 (O) two wrong starts agreed with each other (cc 0.958) and the held-out fit chose the right one.

## Results (2026-11-21; code 67e1e43a on branch im-start-choice, main 81712190 + diagnostics only)

Machine-readable: records/data/im-start-choice.json (every start's features and scores, the rules'
outcomes, the stress rows). Runs: 21 seed-runs, 54 start chains (InitialModel + Refine3D each) on one RTX 4500 Ada /
A5000 GPU per entry of the cluster (10.5 GPU-hours of arm wall time); stress 18 seeds x (1 + 3) InitialModels on one
workstation GPU. A first submission ran no start chain (the harness looked for `sgd_start_<k>.mrc`, the job keeps
`maps/jNNN_sgd_start_<k>.mrc`) and was cancelled; nothing of it is counted.

Checks of the method: the forced chain of the start the rule chose reproduces the rule's own chain (map-model within
0.06 A on 10025, 10216, 10028, 10444; 10097 seed 1 8.8 vs 10.0 A, the entry's usual spread); 10345's Select by the
Live rule holds fewer than 4,000 particles, so InitialModel runs ONE start there (no choice to make).

### Every start, by entry (map-model FSC 0.5 after the start's own Refine3D; "flagged" = the panel's two wrong-map clauses)

| EMPIAR | starts | end right | wrong starts | flagged: right / wrong starts | the wrong starts |
|---|---|---|---|---|---|
| 10025 (D7) | 9 | 9 | 0 | 0 / - | - |
| 10216 (O) | 9 | 8 | 1 | 0 / 0 of 1 | seed 0 start 3: 23.1 A, anisotropy 2.42 (under 2.5), held-out fit 20.6 vs 24.5 / 24.5 (the fit leaves it), class cc 0.571 vs 0.70 |
| 10028 (C1) | 9 | 6 | 3 | 0 / 3 of 3 | seed 1 start 3 (16.6 A, aniso 2.75; the agreement left it out), seed 2 starts 1 and 3 (32.0 / 15.9 A, aniso 3.40 / 4.34; the mean of the three ended right, 4.4 A) |
| 10097 (C3, tilted) | 9 | 9 | 0 | 0 / - | - |
| 10671 (C1) | 9 | 0 | 9 | - / 3 of 9 | 13.2 - 29.2 A at 7.5 - 13.6 A reported; the agreement mean of the three (13.4 - 14.0 A) is better than all but one single start |
| 10345 (C1) | 3 (1 per run) | 0 | 3 | - / - | 30.1 - 34.6 A (one start per run; the selection, not the start, as found before) |
| 10444 (C8) | 9 | 0 | 9 | - / 9 of 9 | 21.3 - 23.2 A at 3.4 - 4.4 A reported, anisotropy 3.55 - 4.28 |

Right starts' anisotropy (where measured, 25 of 32) at most 1.66; no right start is flagged.

### The candidate rules (pass rule above)

| rule | right seed-runs | lost / gained vs current | 10025 / 10216 / 10028 / 10097 every seed | passes |
|---|---|---|---|---|
| C0 current (fit; agreement in C1) | 12 / 21 | - | yes | - |
| C1-flag (L2 clauses, then the current rule) | 12 / 21 | 0 / 0 | yes | no |
| C3-agree (amendment 1: the medoid in groups above C1) | 12 / 21 | 0 / 0 | yes | no |
| C2 L0 held-out occupied, L1 class cc, L1 occupied, L2 occupied, L2 class cc | 12 / 21 each | 0 / 0 | yes | no |
| C2 L2 anisotropy (lowest) | 11 / 21 (5 runs with a cone set not measured) | 0 / 0 | not measured on every run | no |

No rule gains a seed-run, because no seed-run that ends wrong has a start that ends right: 0 of 9 starts on 10444,
0 of 9 on 10671, one start per run on 10345. Criterion (2) cannot be met by any choice among these starts. By the
protocol, more starts are not expected to help either (no start of any seed ended right on 10444 or 10671). Nothing
was implemented; InitialModel's start choice is unchanged.

Where the features do separate - inside the right entries - the current rule already does: the held-out fit and the
agreement leave every wrong start of 10216 / 10028 (and the class check and held-out views rank them last too).

### Stress cases (InitialModel map FSC 0.5 against the set's refined map, A, seeds 0 - 5)

| condition | current rule | held-out fit's start | agreement medoid | best start | L0 held-out occupied (highest) |
|---|---|---|---|---|---|
| HCN1 C4 + junk + noise | 25.6 / 16.6 / 25.6 / 25.6 / 25.6 / 16.6 (mean 22.6) | the same | 15.8 / 16.6 / 25.6 / 15.8 / 15.8 / 16.6 (17.7) | 16.2 mean | 19.6 mean |
| CB1 + noise x 4 (C1: the mean of starts) | 15.5 / 16.5 / 15.5 / 22.5 / 15.5 / 24.8 (18.4) | 18.9 | 19.5 | 18.0 | 24.0 |
| CB1 + 50 % junk (C1) | 11.8 / 13.8 / 10.8 / 10.8 / 10.3 / 10.3 (11.3) | 12.2 | 11.1 | 10.1 | 13.1 |

- HCN1: every seed has 2 - 3 starts at 15.8 - 16.6 A; the fit chose the 25.6 A start in 4 of 6 seeds. The medoid avoids
  it in 5 of 6. This case motivated C3 (amendment 1) and is not counted for it; on the panel C3 equals the current rule.
- CB1 (C1): the agreement mean is at or near the best single start; choosing one start by any feature is worse.
- The held-out view coverage is no help: on CB1 + noise the start with the widest held-out views is the WORSE start
  (24.0 vs 18.4 A mean): a smeared noise map spreads the views.
- The run's view coverage and directional FSC are not informative at InitialModel resolution here (1.00 occupied on
  HCN1, cones not measured).

### What this leaves

- 10444: the SGD stage itself. 9 of 9 starts over 3 seeds end in the same wrong map family (21 - 23 A against the
  model), each flagged by the anisotropy clause; the choice is not the cause, and three more starts are not expected
  to help. Open as before: the objective (spec 19.5: the C1 SGD prefers the wrong map out of sample).
- 10671: no single start is right; the mean of starts is the best of what runs. 10345: the selection (one start).
- The anisotropy clause rejects every start on 10444 and no right start on the panel (0 of 32): a per-start
  "every start wrong" signal costs a Refine3D per start - not worth building while it only repeats the final map's
  warning.
- C3 (agreement medoid in symmetric groups) helped the HCN1 stress case only; to be judged on an independent
  symmetric case with a minority failing start before any change (10216's two wrong starts agreeing with each other,
  recorded in sgd3d.RandomStart.choose, did not recur in these 3 seeds).
- The diagnostics stay (RandomStart save_starts / start_map, off by default; the held-out views per start in the
  starts record; the panel starts arm; abinitio_particles_eval --per-start; an offline start-agreement script outside the release).

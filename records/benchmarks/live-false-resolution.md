# Live sessions that report a high gold-standard resolution for a map that is not the protein (2026-12-21)

Question: the Live RC panel's session live_a (a 52 kDa D2 tetramer, 0.4 A per pixel movies) reported 2.92 A
(corrected masked FSC 0.143, record "unknown") for a map that matches neither the deposited model (map-model FSC 0.5
13.96 A, both hands) nor the deposited map; four of six panel sessions (live_a, live_b, live_c, ctrl_c) were wrong, ctrl_a and ctrl_b
right (ctrl_b was first read as wrong: section 6). What makes the half maps agree, and what in the session made the map
wrong?

Case IDs: live_a, live_b, live_c, ctrl_a, ctrl_b, ctrl_c are the six sessions of the binning panel ("before" code
b4ade3817); hand_a is a hand processing in Celeris of live_a's 300 movies (the panel's expert record of that entry).
Scores: map-model FSC 0.5 against the deposited model (the panel's dock, both hands), "band" = mean map-model FSC
8 - 3.5 A (correct maps 0.4 - 0.9).

## 1. The half-set measurement is not the defect

Reproduced from live_a's files (Refine3D 019, 145,662 particles, box 546 px at 0.422 A): FSC 0.143 unmasked 3.44 A,
masked 2.88 A, as the job. Each candidate cause, measured on GPU copies of the session:

| Test | Reported | Against the model |
|---|---|---|
| Reconstruct at 019's poses, duplicates kept | 2.92 A | - |
| same, 14,851 particles with a twin of the other half within 5 A of their aligned centres removed | 2.92 A | - |
| Refine3D as the session, box 388, pad 1 / pad 2 | 3.25 / 3.25 A | band 0.02 |
| fresh poses, IM start, pad 2 / pad 1 | 2.71 / 2.84 A | band 0.01 |
| fresh poses, full box, automatic pad | 2.74 A | 21.6 A, band 0.01 |
| IM start at 30 A | 2.81 A ("verified") | 13.4 A, band 0.19 |
| deposited map start at 30 A | 2.62 A ("verified") | 8.6 A, band 0.27, CC_mask 0.55 |
| images phase-randomised beyond 6 A, fresh, pad 2 | 5.76 A | - |

The mask (unmasked 3.44 A already), the half split (per particle, 0.46 - 0.54 per micrograph), pad 1 references and
duplicates across the halves do not make the number; the refinement does not report resolution the images lack
(noise substitution: 5.76 A). An earlier diagnosis of the supported route's particles of the same movies (all of them,
deposited map at 30 A) gave the same (2.73 A, 8.5 A against the model), and RELION (D2 3.0 - 3.1 A) and cryoSPARC
(3.0 A; 20 A against the deposited map) report the same on those particles. With 78,022 hand-selected particles (19 of
50 classes) the same code gives 2.6 A and 2.87 A against the model (hand_a). The half maps agree on a reproducible
mixture: the protein (against the deposited map FSC 0.143 at 3.1 A from the right start) plus a component of similar
strength that is not the protein (map-model FSC flat at 0.35 - 0.53 from 8 to 3 A).

Found on the way (fixed, not the cause): the half-set record's near-duplicate check read picked centres only; live_a
had no picks of the other half within 25 A but 7,024 cross-half pairs within 5 A of their aligned centres (9.6 % of
particles). The check now also reads the job's own aligned centres.

## 2. Pixel sizes: right in every session

Water-ring index (3.7 A) of 12 motion-corrected micrographs per session, CTF refitted at 0.5 / 1 / 2 x the stated
pixel: at the stated pixel +0.8 to +12.9 % in five sessions, always negative at half the pixel (-0.6 to -3.2 %); live_a
+5.0 % at 0.4 A, -0.2 % at 0.8 A (CTF at 0.8 A: 1.9 rings, 0.20 um - the wrong-pixel pattern of ctrl_a refitted at 2 x
its pixel). No scale (0.5, 0.85 - 1.15, 2.0) rescues live_a's map (best band 0.12). live_c's pixel is also right
(panel amendment A11: movies recorded in super-resolution and binned once; the map and the authors' micrographs binned
again). live_c's wrong fact is the Volta phase plate the movie files do not state: its sessions fitted no phase shift
(median fitted defocus 1,740 A, the spurious near-focus fit of docs/wiki/phase-contrast.md). The panel config now takes a
phase plate stated in EMDB as phase_shift fit. A Live replay of live_c with phase_shift fit (same movies and
pixel): median fitted defocus 7,584 A and phase shift 73 deg (37 - 144), CTF fit 3.6 A median; its Refine3D reports
3.70 A ("unknown"), and the forced-hand rescore of section 6 finds no fit of the model in either hand (band 0.004 /
0.011, map-model FSC 0.5 23 / 41 A). That dock can fail (section 6) and the panel's FitModel scorer was not run on this
replay, so the replay is not shown right; the phase fit alone did not give a map that passes this score.

## 3. Where live_a's session went wrong: picks and selection

| Route (same 300 movies) | Picks / micrograph | 2D | Kept | Against the model |
|---|---|---|---|---|
| live_a (Live, blob 50 A) | 666 | K50, 230 A box, 0.4 A/px (2D at 2.81 A/px) | resolution rule 99 %; automatic rule 94.8 % ("one group") | 21 A |
| hand_a (templates from 7,713 hand picks on 15 micrographs) | 757 | K50, 154 A box, 1.2 A/px | by hand 46.6 %; automatic rule 46.0 % (17 of its 18 classes among the 19 chosen by hand) | 2.87 A |
| live_a's picks re-extracted at 154 A, 1.2 A/px | 666 | K50 | automatic rule 94.7 % ("one group") | - |
| live_a's picks re-extracted at 230 A, 1.2 A/px | 666 | K50 | automatic rule 99.3 % | - |

The selection rule and the box are not the difference: on hand_a's 2D the automatic rule chooses almost the hand
selection, on live_a's picks it finds no junk group at any geometry tried. Pick density is not either (757 vs 666 per
micrograph; the deposition's final set: 19,045 particles from 2,277 movies). What differs is where the picks sit:
templates from hand picks against a 50 A blob. Many of live_a's 2D classes are radial starbursts at confidence
0.95 - 1.00.

Unattended re-picks of live_a's 300 movies, each followed by Extract, Class2D K50, the automatic Select, InitialModel
and Refine3D (the session's code b4ade3817), and the same changes on ctrl_a:

| Arm | Picks / micrograph | Box | Automatic Select | Reported | Against the model |
|---|---|---|---|---|---|
| live_a, templates = the session's 6 best 2D classes by the automatic score | 797 | 154 A, 1.2 A/px | 87 % ("one group") | 3.13 A ("verified") | 15.1 A, band 0.02 |
| same templates, automatic box | 797 | 205 A, 0.4 A/px | 86 % ("one group") | 3.47 A | 13.8 A, band 0.04 |
| live_a, DeepPick | 582 (446 extracted) | 205 A, 0.4 A/px | 99.4 % ("one group") | 2.88 A | 11.3 A (mirrored), band 0.18 |
| ctrl_a, templates as above | 597 | 330 A, 0.86 A/px | 14.4 % | 3.40 A ("verified") | 3.29 A |
| ctrl_a, DeepPick | - | - | 15,603 of 116,549 | 3.40 A | 3.29 A |
| ctrl_a, its Live session | | | | 3.48 A | 3.40 A |

No unattended picking change tried makes live_a right; none hurts ctrl_a. Templates cut from a 2D that is mostly not
the particle pick more of the same, and the automatic selection again finds no junk group. Only templates from hand
picks (hand_a) gave a right map. So there is no product change for this case on this branch: what the session can do
is say that its map may be wrong (section 4). 

Live note (shipped: autoselect.LARGE_SELECTION_SHARE 0.90, livesession/select.py): a Live class selection that keeps
>= 90 % of the classified particles (automatic or resolution rule) notes, in the session log and the Select's warnings
(not a review flag), that most picks may not be the particle and that templates from hand picks should be tried. Final selections of Live / panel sessions
with a map-model score (e2, live3 and binning projects): 18 kept >= 0.90 (live_a's entry x 9, live_c's x 8 - 0.919 -
0.994 -, one 130 A entry 0.962), all wrong maps; the 8 right sessions (section 5's 8 A rule) kept 0.18 - 0.87 (largest 0.869 and
0.824, one 120 A entry). Not measured on sessions without a model.

The class check of these replays (rule of section 4; none of them in the table there): the two template arms flagged
(poor share 0.146 / 0.103, lowest class cc -0.19 / -0.15), DeepPick not (0.057, 0.48; 11.3 A, between the correct
and the wrong band), ctrl_a's two arms not (0, 0.95 / 0.94).

## 4. A warning the session could have raised (shipped as a review flag)

The class check of every refinement (mapcheck: each kept 2D class against projections of the map) gives
poor_share_nonradial, the share of kept particles in classes the map does not explain (angular cc < 0.4), and the
lowest plain cc of a kept class with particles. On refinements with a measurable check and a model score (Live / panel
sessions and the supported and hand routes; correct = map-model FSC 0.5 <= 2 x reported and <= 8 A, wrong =
> 12 A):

Scores: the panel scorer's rows (e2_result.json: FitModel docking where it ran) before the forced-hand rescore, which
failed on ctrl_b (section 6); supported- and hand-route rows from their own scoring.

| Rule (the two new criteria; the existing particle-weighted angular cc < 0.6 criterion is unchanged and not counted here) | False alarms on 13 correct refinements (6 entries) | Wrong maps flagged (of 40) | Wrong maps reporting <= 5 A flagged (of 9) |
|---|---|---|---|
| poor_share >= 0.05 | 1 | 20 | - |
| poor_share >= 0.10 | 0 | 17 | 7 |
| poor_share >= 0.15 | 0 | 10 | - |
| poor_share >= 0.20 | 0 | 7 | - |
| poor_share >= 0.30 (the flag until now) | 0 | 4 | 0 |
| lowest kept-class cc < 0.4 | 0 | 10 | 8 |
| either (0.10, 0.4) - shipped | 0 | 20 | 8 |

Correct refinements (reported / against the model, poor share, lowest class cc): 11347 x 4 (3.02 - 3.48 / 3.01 -
3.40 A, 0, 0.82 - 0.96), 12929 x 3 (3.87 - 4.03 / 3.88 - 6.49 A, 0, 0.86 - 0.92), ctrl_b x 2 (4.13 - 4.25 / 6.85 -
7.87 A, 0, 0.77), 11377 (2.66 / 2.77 A, 0.055, 0.84), 10507 (7.61 / 7.39 A, 0, 0.70), hand_a x 2 (2.56 - 2.60 / 2.83
- 2.87 A, 0, 0.66 - 0.71). Wrong refinements reporting <= 5 A: live_a's entry x 8 (Live sessions and the supported
route, 2.78 - 2.99 / 12.1 - 23.3 A, poor share 0.099 - 0.258, lowest class cc -0.25 - 0.40: all eight flagged) and
11261 (supported route, 3.91 / 22.3 A, 0, 0.91; its map against the deposited map: no agreement): not flagged. All
eight caught maps are of one entry, the case this rule was found on; 13 correct refinements are a small set (0 of 13:
up to ~21 % false alarms at 95 %). Held out (made after the rule, not in the table): live_a's template re-picks flagged
(section 3), its DeepPick map (11.3 A, between the bands) not, ctrl_a's two re-picks (3.29 A) not. A correct
octahedral map's check reads "not measurable" with share 0.96: the rule applies only to measurable checks.
The lowest-class rule has no population floor, so a class holding only a few of a refinement's particles can raise
the flag (a refinement of unselected particles whose 2D classification has junk classes). The rows above keep each
refinement's lowest class cc but not that class's share of the particles, so a floor that leaves the counts of this
table unchanged cannot be set from them; it needs the checks of these refinements run again.

Shipped (mapcheck.POOR_SHARE_REFINED 0.10, CC_CLASS_MIN 0.4; verdict(refined=True) from Refine3D's class check, so
the classic, Live and api routes alike; helical and region refinements have no class check; the classes holding the
refinement's own particles, by uid - the Select's classes and the Class2D's populations when they share no uid): a
review flag "the map may be wrong" (naming the class when one class matches no projection), cleared by Mark as
checked, never a refusal. InitialModel keeps POOR_SHARE 0.30 (not measured here).

## 5. Panel verdict rule

The correctness cap was 12 A: a map of the particle's size and shape that is not the protein crosses map-model FSC
0.5 at 11 - 14 A. Now 8 A (scripts/e2_panel.py CORRECT_CAP_A). Recount of the kept records (rows with both numbers in
records/data): e2 unattended panel 7 -> 5 correct (9.18 A at 7.55 A reported, 11.73 A at 9.43 A), benchmark-tag
12 -> 11 and panel-relion 9 -> 8 (one 8.3 - 8.7 A map each), picking-vs-topaz 3D two-draw 96 -> 94, single 144 -> 140
(8.97 - 10.45 A). The RC panel, abinitio-robust and the 6-of-8 panel rerun do not change.

## 6. ctrl_b: which score is right

The panel scorer gave ctrl_b's final maps 7.87 A (before) and 6.85 A (after) against the model at 4.25 / 4.13 A
reported; a later forced-hand rescore (the model docked into each hand by map alignment at 6 A, both hands) gave
29.8 / 32.4 A with band 0.005 - 0.008, and this record first counted ctrl_b wrong from it. The panel scorer is right:
its first dock (the same map alignment) also read band 0.005 at a 149 deg rotation and was replaced by the FitModel
dock (fit cc 0.66 against 0.29 for the other hand; map-model FSC 8 - 5 A 0.40 / 0.51, 5 - 4 A 0.39 / 0.51), and the
comparison with the deposited map, which docks no model, agrees: FSC 0.143 at 4.19 / 4.02 A, 0.5 at 7.55 / 6.42 A.
The map-alignment dock of a model map into this C1 map converges on a wrong rotation; a band near 0 from it means no
fit was found, not a wrong map. ctrl_b is right under the 8 A rule (7.87 <= 8.5 and <= 8; 6.85 <= 8.26), so the
binning panel had two right sessions of six, and the class-check table above counts both ctrl_b refinements correct.

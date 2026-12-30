# Merge picks: two pickers as one set

Question: what does MergePicks (`celeris/mergepicks.py`) give against each picker alone, at the pick level and after
one 2D classification with the automatic class rule?

Code: `scripts/picking/merge_eval.py` (merging and pick-level scores) and `scripts/picking/h2h.py` (the 2D chain), at
commit 2cc9716b9. Design: exploratory (X). Sets: the seven sets of Supplementary Note 12 (D1-D3 development data,
N1-N4 data processed by Celeris before), named here by the IDs of that Note.

## Method
- Data: the pick sets of the picking comparison of Supplementary Note 12 (record picking-vs-cryosparc), seven sets with
  reference particles, scored on each set's odd micrographs (12-150 per set). The picks are those that each picker kept
  in that comparison: blob = Pick (automatic blob picker), deeppick = DeepPick with the shipped general network. No
  picker was run again.
- Merge: `mergepicks.merge` per micrograph on the two pickers' kept picks, distance 0.5 x the set's diameter (the job's
  default), rule rank (each pick's percentile within its own picker on that micrograph). union = `min_sources` 1 (the
  default); agree = `min_sources` 2 (a particle that both pickers found). Also run: rule first, the template picker
  with DeepPick, and all three pickers (not reported below).
- Pick level: one-to-one greedy match within 0.25 x diameter to the reference particles; precision and recall of the
  kept picks.
- After 2D: each pick set through `h2h.py chain SET ARM own` (Extract -> Class2D, 50 classes -> the automatic class
  rule), one Class2D seed each; precision and recall of the particles in the classes that the rule keeps; oracle recall
  = the recall of the best class set chosen with the reference particles (an upper bound of what a selection by hand can
  keep). The blob and deeppick chains are those of the picking comparison; the agree chain of N1 ran its Class2D on the
  CPU, every other chain on a GPU.

## Pick level (precision / recall)

| Set | Reference particles | blob | deeppick | union | agree |
|---|--:|---|---|---|---|
| D1 | 24,794 | .572 / .792 | .715 / .867 | .567 / .897 | **.761** / .771 |
| D2 | 2,572 | .403 / .662 | .351 / .823 | .316 / .839 | **.504** / .668 |
| D3 | 2,255 | .269 / .803 | .292 / .893 | .228 / .915 | **.385** / .789 |
| N1 | 2,245 | .518 / .794 | .508 / .938 | .474 / .946 | **.587** / .808 |
| N2 | 19,572 | .232 / .903 | .458 / .932 | .228 / .929 | **.486** / .907 |
| N3 | 7,870 | .228 / .807 | .320 / .658 | .205 / .814 | **.421** / .691 |
| N4 | 6,707 | .250 / .773 | .332 / .869 | .226 / .894 | **.420** / .758 |

- agree: precision above both pickers on 7 of 7 sets (+.03 to +.10 over the better one); recall below deeppick on
  6 of 7 (-.03 to -.16; N3 +.03); F1 the highest of the four arms on 6 of 7 (D1: deeppick .784 against .766).
- union: recall above the better picker on 6 of 7 (+.007 to +.030; N2 -.003); precision below both pickers on 7 of 7.
- rule first (the first picker keeps every shared particle) against rule rank: precision lower on 6 of 7.

## After 2D (automatic class rule: precision / recall; oracle recall)

| Set | blob | deeppick | union | agree |
|---|---|---|---|---|
| D1 | .853 / .107; .726 | .898 / .269; .822 | .884 / .247; **.826** | .918 / .178; .712 |
| D2 | .410 / .662; .478 | .370 / .793; .458 | .337 / .802; .479 | .519 / .658; **.512** |
| D3 | .275 / .799; .690 | .352 / .861; .748 | .124 / .116; **.752** | .392 / .782; .673 |
| N1 | .667 / .579; .659 | .669 / .424; .738 | .600 / .752; **.821** | .755 / .408; .700 |
| N2 | .718 / .823; .821 | .545 / .859; **.868** | .687 / .757; .854 | .568 / .869; .844 |
| N3 | .228 / .789; **.529** | .329 / .640; .365 | .206 / .794; .313 | .434 / .674; .451 |
| N4 | .748 / .480; .630 | .371 / .779; .688 | .270 / .867; **.709** | .815 / .307; .629 |

- No arm is best on every set. The choice of the automatic class rule varies most (D3 union: the classes that it kept
  hold .116 of the reference particles, while the best class set holds .752). There is one Class2D seed per chain, so
  differences of a few points are within the variation between runs.
- union has the highest oracle recall on 4 of 7 sets: more of the reference particles reach a class that a user can
  keep. agree gives the highest precision of the kept particles on 6 of 7.

## Reading
- union keeps more particles than either picker, and agree removes most of the picks that only one picker finds,
  which are mostly false picks. Neither is better on every set after 2D classification, so the job's defaults are
  union and rule rank; agree is the choice when the false picks of the pickers dominate.
- Not measured: maps; a learned picker trained on the session's own particles as the second input; the merge stage of
  a Live session.

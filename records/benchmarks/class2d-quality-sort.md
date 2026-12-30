# Predicted 2D class quality (the gallery's sort by quality)

**Provenance.** Transcribed, not recomputed, from the study's archived result file (good-2d-class, 2026-11-25; kept in
the development repository, not released, because it names label sets we made ourselves), written by scripts/good2d_eval.py
and scripts/good2d_analyze.py (`analyze ... --eval-shipped`) for the model of commit d83047376. Reproduction:
those two shipped scripts on the labelled class sets; our own sets are not public.

Values copied from the study's result file (good-2d-class, 2026-11-25; scripts/good2d_eval.py and
scripts/good2d_analyze.py, `analyze ... --eval-shipped`) for the model shipped in celeris/data/class_quality.json
(commit d83047376). No value was recomputed for this page.

## Model and training labels

A logistic model on 23 features of each class (classification, image), each feature as a robust z among the run's
eligible classes. Two label sources, each half the weight:

| label source | classes | runs | sample groups |
|---|---:|---:|---:|
| reference labels: a class is good when enough of its particles lie on reference particle coordinates (36 public EMPIAR / CryoPPP entries and one of our own sets) | 10,006 | 258 | 37 |
| labels given by hand on class galleries (public sets and our own) | 3,035 | 75 | 33 |

## The shipped recipe, each sample group left out of both label sources

Judged by the hand labels.

| | value |
|---|---|
| ranking AUC of good above bad, median over 29 groups of each group's mean per-run AUC | 0.973 |
| runs with good classes | 66 |
| edits to reach the hand selection from the best "keep the top k by score": median / 90th percentile / mean | 2 / 7 / 2.65 |
| the same from the automatic Select's classes | 4 / 14 / 6.41 |
| runs where the top k needs fewer / more edits than the automatic Select | 46 / 6 |

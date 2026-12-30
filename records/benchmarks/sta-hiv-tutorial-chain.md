# Subtomogram averaging on the RELION 5 tutorial (EMPIAR-10164): resolutions along the chain and by mask

**Provenance.** Transcribed, not recomputed, from an internal audit of 2026-11-18 (an internal note, not part of
the release) that copied each number from the jobs' archived summary files and the workflow's run log. The values
in RELION's FSC mask are also in the public scores of record sta-hiv-gap (data file sta-hiv-gap). No shipped script
re-runs the chain; scripts/tomo_gap_score.py scores half maps in a given mask.

Question: what resolution does each step of the subtomogram-averaging chain reach on the tutorial, and how much does
the mask the FSC is measured in change the number?

Source: copied from the jobs' result files (summary files and the workflow's run log) of the projects that ran the
chain, as transcribed in an audit of 2026-11-18 that checked each number against the surviving job records. Nothing was
re-run for this page. Values in RELION's FSC mask (the tutorial's mask_fsc.mrc) are also in the scores of
[sta-hiv-gap](sta-hiv-gap.md) ([data](../data/sta-hiv-gap.json)).

Data: EMPIAR-10164, five tilt series, C6; corrected masked FSC 0.143, interpolated between shells.

Chain at bin 1, 21,346 particles, each job's automatic mask:

| step | resolution |
|---|---|
| refinement at bin 2 (its Nyquist limit) | 5.40 Å |
| with the tilt fits | 4.47 Å |
| refinement at bin 1 | 4.25 Å |
| second round of tilt fits at crop 224 and refinement | 4.11 Å |
| with local motion | 3.99 Å |
| with 20 % of the particles excluded | 3.93 Å |

The same map measured in two masks (the refinement with `ref_denmod`, an earlier estimator than the current one): its
automatic mask 3.759 Å, RELION's FSC mask 3.369 Å (0.39 Å apart).

Workflow *Picks to a refined map* from RELION's sphere picks (30,596 picks), defaults: 18,360 particles kept; the final
map 3.504 Å in RELION's FSC mask and 3.789 Å in the job's own automatic mask.

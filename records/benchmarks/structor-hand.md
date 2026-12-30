# Structor: the map's hand from its traced helices (25 validation maps)

**Provenance.** Transcribed, not recomputed, from the message of commit 0f4fe2060 and the comment on `HAND_LINK_MARGIN`
in celeris/structor.py at that commit. Every number here is stated in the commit message, except the mean detector
score's two wrong-hand maps, which are stated in that comment; no archived run output. The evaluation script is in the development repository and is not shipped.

Question: does Structor's hand check (helical runs of the C-alpha pseudo-torsion, then residues in linked fragments)
call the hand of a map right, as deposited and mirrored?

Source: the message of commit 0f4fe2060 (2026-12-10) and the comment on `HAND_LINK_MARGIN` in `celeris/structor.py` at
that commit. The per-map run files were not kept; the numbers below are copied from those texts, nothing was
recomputed.

## Values stated in the commit message and code comment

- 25 validation maps (2.0 - 4.4 A), each as deposited and mirrored: right 50 / 50, wrong 0, undetermined 0.
- 21 maps decided by helices alone (64 - 2,645 residues in runs, all right-handed).
- 4 maps (3.4 - 4.4 A) decided by linked residues, 1.16 - 1.77 x more in the right hand; in these the detector places
  25 - 44 % of the deposited C-alphas, so few fragments reach a run.
- The mean detector score, tried as the test instead, was higher in the wrong hand on 2 of the 25 maps.
- Trace-only sequence coverage in the mirrored maps without the check: 0.489 against 0.610 (medians).
- Time: the evidence 0.12 s median (at most 4.2 s); one more detector pass (17 s median, at most 91 s, RTX A5000) when
  the map is mirrored or has few helices.
- End to end (EMD-36723, EMD-36828, deposited and mirrored): hand right; the mirror-built model's C-alphas all within
  1 A of the build in the given map.

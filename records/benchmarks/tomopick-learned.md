# Pick in tomograms: learned picker and template-matching thresholds on EMPIAR-10988 (2026-11-03)

**Provenance.** Transcribed, not recomputed, from the message of commit 6cac8e0f1 (2026-11-03). Every number here
is stated in a commit message; no archived run output, measured with an early version of the learned mode. No
shipped script reproduces them.

Question: how well does the learned mode of Pick in tomograms find ribosomes from a few labelled positives, and how do
the optional template-matching thresholds (`tm_statistics`, `tophat`, `phase_random_template`) compare with the default?

Source: copied from the commit message that introduced the learned mode and these template-matching options
(6cac8e0f1, 2026-11-03). Nothing was re-run for this page; later changes to the job are not reflected.

Data: EMPIAR-10988 (DeePiCt defocus lamellae), deposited tomograms at 13.48 Å, cytosolic ribosome annotations; trained
on TS_026 (838 ribosomes), tested on TS_027 (1,673); precision / recall / F1 with matches within 135 Å (DeePiCt's
10-voxel tolerance). One GPU of a cluster.

Learned mode, three seeds each, F1 at the default (false-discovery-rate) threshold:

| positives | F1 (three seeds) | F1 at the best threshold |
|---|---|---|
| 50 | 0.57 / 0.63 / 0.70 | 0.71-0.75 |
| 100 | 0.68 / 0.78 / 0.76 | 0.76-0.79 |
| 300 | 0.59 / 0.77 / 0.70 | 0.80-0.82 |

- The held-out threshold rule gave 0.34-0.51 (recall 0.9, 4,000-7,000 picks), so the false-discovery-rate rule is the
  default.
- Reverse direction (train TS_027, test TS_026), false-discovery-rate rule: 0.50 / 0.63 / 0.76 (50 / 100 / 300).
- 300 random positions as labels: F1 0.09.
- Training 128 s, inference 19.5 s per tomogram.

Template matching with EMD-14408 at 20 Å, 15° steps (493 s): default threshold F1 0.73; `tm_statistics` (erfc cut-off
from the score's spread over voxels and rotations) 0.73 (1,573 picks); with `tophat` 0.13 (128 picks); with
`phase_random_template` 0.57 (910 s).

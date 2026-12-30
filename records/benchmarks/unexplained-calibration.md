# UnexplainedDensity: calibration on two EMDB entries

**Provenance.** Transcribed, not recomputed, from the message of commit 1f7cab566 (2026-11-07). The per-run
files were not kept: every number here is stated in a commit message; no archived run output. Reproduction:
scripts/unexplained_eval.py on the two public entries named.

Question: when pieces are deleted from a deposited model, does UnexplainedDensity find the density they leave, and does
it find reproducible blobs where there is only noise?

Source: the message of commit 1f7cab566 (2026-11-07), which added the job; script `scripts/unexplained_eval.py`. The
per-run files were not kept. The numbers below are copied from that message; nothing was recomputed.

## Protocol

Pieces deleted from the deposited model (a ligand, a helix, a domain), the job run at its defaults on the deposited
half maps with the shortened model. Rank = rank among the reproducible blobs; mass = the blob's estimate against the
deleted atoms'. Null (`--null`): each half map replaced by the model's map plus the data's own noise (the half-map
difference; half 2's with its phases randomised).

## Values stated in the commit message

| Entry | Deleted ligand / helix / domain: rank | Masses, estimated / true (kDa) |
|---|---|---|
| 6CVM / EMD-7770, 1.9 A | 3 / 2 / 1 | 0.31 / 0.29, 2.75 / 2.13, 13.6 / 12.9 |
| the same, low-passed to 4 A | 10 / 2 / 1 (ranks 3-9: density in all four NCS copies, also with the deposited model) | - |
| 8S4U / EMD-19716, 3.09 A | 16 / 2 / 1 (detergent / lipid density ahead of the NAG) | domain 25.2 / 14.2 |

- Null: 0 reproducible blobs on EMD-7770 at 4 A, on EMD-19716, and on a third map at 3.92 A.
- Time: 53 s for a 360-pixel box, 97 s for 428 on an RTX A5000.

# Missing-wedge filling (TomoDewedge): held-out wedge correlation and picking on public data

**Provenance.** Transcribed, not recomputed, from the development notes written when the runs were made (an
internal note, not part of the release; the job's code at commit de857d02b). The numbers are stated in that note;
no archived run output. The evaluation script is in the development repository and is not shipped; no shipped
script reproduces them.

Question: how well does TomoDewedge's network predict the missing wedge on real tilt series, and do filled tomograms
pick better than Noise2Noise-denoised ones?

Source: the values below are copied from the development notes written when the runs were made (the job's code at
commit de857d02b, 2026-11-08, with an evaluation script of the development repository). Nothing was re-run for this
page.

Held-out wedge correlation: the correlation of what the network put into the second, rotated wedge with the independent
half, on a held-out strip of the tomograms, in two bands.

| data | training | held-out wedge correlation |
|---|---|---|
| EMPIAR-10164 (RELION 5 tutorial, TS_01 and TS_03), 10 Å | 15,000 steps | 0.80 (320-128 Å), 0.24 (128-30 Å) |
| EMPIAR-10988 (TS_026 and TS_027, from the movies), 13.5 Å, tilts ±50° | 20,000 steps, 29 min | 0.03 and 0.15 (the two bands) |

Template matching on EMPIAR-10988 TS_026 (cascade at 7°, matches within 135 Å; best F1 / F1 at the erfc cut-off):

| tomogram | best F1 | F1 at the cut-off |
|---|---|---|
| raw | 0.463 | 0.459 |
| Noise2Noise-denoised | 0.623 | 0.545 |
| wedge filled | 0.485 | 0.466 |

Learned picker trained on 300 labels of TS_027 and applied to TS_026, best F1: raw 0.686, Noise2Noise-denoised 0.625,
wedge filled 0.618.

Tilt series without movies: EMPIAR-10045, half tomograms from the even and odd tilts. The halves agree only below about
133-160 Å; held-out wedge correlation 0.08 (320-128 Å); the output is the raw tomogram at 100-40 Å.

# HelicalScan on the class averages of a type IVb pilus (EMPIAR-13411)

**Provenance.** Transcribed, not recomputed, from the message of commit 02a69e2da (2026-11-10), which added
the job. The real-data numbers are stated in a commit message; no archived run output; no shipped script
reproduces them. The simulated scans of the same message are what tests/test_helscan.py::test_scan_c1 and
::test_scan_c3_stated_point_group assert.

Question: does the helical symmetry scan rank the deposited symmetry of a public filament first from its 2D class
averages?

Data: the 2D class averages of the type IVb pilus segments of EMPIAR-13411. Reference: the deposited map EMD-60902
(rise 8.014 Å, twist 94.553°, C1).

Code: the development version that introduced the job (2026-11-10). Settings: scan at 8 Å, rise 1 - 20 Å, twist 40 - 140°, point groups
C1 - C6, the segments' observed layer lines as a hard filter. One RTX 5090.

Values stated in commit 02a69e2da (score ± standard error over the classes):

| rank | rise | twist | point group | score |
|---|---|---|---|---|
| 1 | 7.97 Å | 94.0° | C1 | 0.691 ± 0.010 |
| 2 | 7.97 Å | 86.0° | C1 | 0.675 ± 0.009 |

The second candidate is the first's twist reflected about 90°. A second classification of the same data gave
8.03 Å / 94.0° as the first candidate. A scan took about 1 s after the filter.

Synthetic helices (12 noisy class averages of 48 pixels at 4 Å): a C1 helix of 12 Å / 77.7° ranked first, a C3 helix
of 12 Å / 30° ranked first or tied with the first (tests/test_helscan.py).

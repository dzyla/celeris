# Class3D variability start: later components clustered when their coefficients are skewed

**Provenance.** Transcribed, not recomputed, from the message of commit 62cf66173 (2026-12-17). The numbers are
stated in a commit message; no archived run output. No shipped script reproduces this comparison; the case, its
deposited classes and the ARI scoring are those of record heterogeneity.

The wiki page docs/wiki/class3d.md cites this comparison. The numbers are copied from the message of the commit that
measured them (62cf66173); nothing was recomputed. The heterogeneity benchmark's protocol, cases and scoring are in
record heterogeneity (records/benchmarks/heterogeneity.md), EMPIAR-10076.

Data: EMPIAR-10076 (bacterial 50S assembly intermediates), the heterogeneity benchmark's subset with its deposited
classes; the smallest state holds 1.8 % of the particles. Class3D with the variability start; adjusted Rand index (ARI)
against the deposited classes, seeds 0 / 1 / 2.

| Variability start | ARI, seeds 0 / 1 / 2 |
|---|---|
| the first min(K - 1, 4) components only | 0.720 / 0.683 / 0.725 |
| 12 components, later ones clustered when their coefficients are skewed (the default) | 0.829 / 0.830 / 0.830 |

With the default the 1.8 % state was recovered with a recall of 0.91-0.92 at a precision of 0.95-0.97.

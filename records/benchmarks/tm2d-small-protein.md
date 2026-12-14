# 2D template matching of a small protein: PKA (40.7 kDa, EMPIAR-10252)

This page holds the measurement that the release notes cite for the known issue "Small-protein 2D template matching":
pilot searches of TemplateMatch on the PKA catalytic subunit at Celeris defaults and at the published search's
resolution. The full run and a comparison with the same detection statistic as the publication have not been made.
The full record is kept with the project's internal records.

## Data and published processing

EMPIAR-10252: PKA catalytic subunit with ATP, Mn and IP20 (Herzik et al. 2019), K2 movies, 44 frames, untilted
sessions processed at 1.117 Å/px. Published 2D template matching (Zhang, Grant & Grigorieff 2025, bioRxiv
10.1101/2025.09.11.675606): 2,314 untilted images searched with cisTEM at 1.117 Å/px to Nyquist (2.23 Å), 2.5° / 1.5°
angular steps, no defocus search; template PDB 1ATP without ATP / Mn and residues E 222-227 (cisTEM simulation, B 30);
17,274 particles at a three-quadrant p-value threshold of 8.0 (the authors' detection metric), then SNR > 6, ice
thickness 100-800 Å and CTF score 0.05-0.2: 7,353 particles.

Celeris: defaults throughout unless stated; no setting tuned on this data set. The deposited gain images were not
applied (the movies read as gain-corrected by Celeris's fixed-pattern check: pattern 0.72 % without a gain; with the
deposited gain a pattern of its own, 2.4 %, matching the movies' only 0.54). One Import / MotionCtf / TemplateMatch
chain per untilted session.

## Pilot searches

| Search | Micrographs | Result |
|---|---|---|
| Defaults (3.5 Å, template from ModelMap at 3.0 Å), fast mode | 20 | 0 picks at the standard threshold 7.49 (30 candidates, highest z 6.66); 4.6 s per micrograph after the first |
| The publication's resolution (2.234 Å = Nyquist at 1.117 Å/px, template ModelMap 2.0 Å at 0.8 Å/px), fast mode | the same 20 | 0 picks (threshold 7.61) |
| Exhaustive at 2.234 Å | 1 (1919 x 1855 px, 20.6 M trials, 6,926 s at 2,975 trials per second) | 0 picks at 7.61; highest z 7.55, 7.34, 7.22, 7.21 - the noise maximum expected for that many trials (about 7.6) |

The standard threshold is the z-score at which one false positive per micrograph is expected from the number of pixels
and trials.

## Reading

At the standard threshold PKA is not detected on these micrographs, even by the exhaustive search at the publication's
resolution. The published particles were selected with a different statistic (p-value 8.0, then SNR > 6), mostly below
this threshold. Whether TemplateMatch detects them with a matched statistic is not measured.

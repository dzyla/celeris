# 2D template matching of a small protein: PKA (40.7 kDa, EMPIAR-10252)

> Voltage note: EMPIAR-10252 was recorded at 200 kV (EMDB EMD-0409, Talos Arctica). The PKA searches of this record used 300 kV for the CTF of the fit and of the templates, so their PKA numbers are superseded; a study at 200 kV is kept with the project's internal records (its deviation D4).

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

## Pilot searches (run at 300 kV; replaced by the 200-kV rerun below)

| Search | Micrographs | Result |
|---|---|---|
| Defaults (3.5 Å, template from ModelMap at 3.0 Å), fast mode | 20 | 0 picks at the standard threshold 7.49 (30 candidates, highest z 6.66); 3.87 s per micrograph (data file, pka_pilots.tm_default_20) |
| The publication's resolution (2.234 Å = Nyquist at 1.117 Å/px, template ModelMap 2.0 Å at 0.8 Å/px), fast mode | the same 20 | 0 picks (threshold 7.61) |
| Exhaustive at 2.234 Å | 1 (1919 x 1855 px, 20.6 M trials, 6,926 s at 2,975 trials per second) | 0 picks at 7.61; highest z 7.55, 7.34, 7.22, 7.21 - the noise maximum expected for that many trials (about 7.6) |

The standard threshold is the z-score at which one false positive per micrograph is expected from the number of pixels
and trials.

## Reading

At the standard threshold PKA is not detected on these micrographs, even by the exhaustive search at the publication's
resolution. The published particles were selected with a different statistic (p-value 8.0, then SNR > 6), mostly below
this threshold. Whether TemplateMatch detects them with a matched statistic is not measured.

## Rerun at the recorded 200 kV, ecf3711c9 (superseded by the rerun at b3a7e33d5 below; its data file was replaced)

EMPIAR-10252 was recorded at 200 kV (EMD-0409); the searches above and the complete-set run of record tm2d-heldout used
300 kV. Everything was run again at 200 kV (Cs 2.7 mm): Celeris ecf3711c9, LSF 96518, two RTX A5000 on a shared node
(times are in the data file but are not quoted); bundle <development scripts>/R49_PKA. MotionCtf
binned 2x to 1.1164 Å/px (movies already gain-corrected); templates from ModelMap of PDB 1ATP chains E + I (protein atoms,
less ATP, Mn, waters and E 222-227) at 3.0 Å (1.0 Å/px) and 2.0 Å (0.8 Å/px). TemplateMatch at its defaults except as
stated; the threshold is the default one noise exceedance per micrograph for the search's number of trials.

| Search | Micrographs | Picks | Threshold | Highest z |
|---|---|---|---|---|
| Defaults (3.5 Å, 1.751 Å/px, 3-Å template), fast | first 20 of 18feb27c | 0 | 7.494 | 7.31 |
| 2.234 Å (1.1164 Å/px), 3-Å template, fast | the same 20 | 1 | 7.611 | 7.63 |
| 2.234 Å, 2-Å template, fast | the same 20 | 2 | 7.611 | 7.80 |
| 2.234 Å, 2-Å template, exhaustive (20,592,000 trials) | the first of them | 0 | 7.611 | 7.54 |
| Complete sessions, defaults, fast | 18feb27c 1,099 / 18mar03b 1,340 | 48 / 42 (90 on 2,439; 0.04 per micrograph) | 7.494 | 8.25 / 8.23 (median of kept picks 7.65 / 7.59) |

MotionCtf on the complete sessions: CTF fit median 3.90 / 3.51 Å, defocus median 9,286 / 9,686 Å.

Reading: at 200 kV the search keeps a few picks above the threshold (90 on 2,439 micrographs; 1 and 2 on the 20 pilot
micrographs at the published resolution), still far too few for a particle set. Whether these picks agree with the
published particles was not measured.

## Rerun at b3a7e33d5 (records/data/tm2d-pka-200kv.json; the values the paper cites)

The ecf3711c9 TemplateMatch jobs ran the near-miss step on every micrograph (the 90-Å template gets scaled cuts by size).
Every TemplateMatch job was made again at b3a7e33d5 (0.4.4 release head; near_misses off, expect share 0.75): LSF
97333, two RTX 4500 Ada on one node, bundle R49_PKA's driver through bundle TM58 (pka58.sh, pka_chain58.py) on a copy of
the ecf3711c9 project, whose ModelMap, Import and MotionCtf jobs were reused (same templates, micrographs and CTF). No
micrograph ran the near-miss step. Settings and thresholds as above.

| Search | Micrographs | Picks | Threshold | Highest z |
|---|---|---|---|---|
| Defaults (3.5 Å, 1.751 Å/px, 3-Å template), fast | first 20 of 18feb27c | 0 | 7.494 | 7.31 |
| 2.234 Å (1.1164 Å/px), 3-Å template, fast | the same 20 | 1 | 7.611 | 7.63 |
| 2.234 Å, 2-Å template, fast | the same 20 | 1 | 7.611 | 7.72 |
| 2.234 Å, 2-Å template, exhaustive (20,592,000 trials) | the first of them | 0 | 7.611 | 7.54 |
| Complete sessions, defaults, fast | 18feb27c 1,099 / 18mar03b 1,340 | 37 / 30 (67 on 2,439; 0.03 per micrograph) | 7.494 | 8.25 / 8.23 (median of kept picks 7.65 / 7.64) |

TemplateMatch times (two cards, not quoted): 1.6, 3.0 and 7.1 s per micrograph for the three pilot searches, 5,776 s for
the exhaustive search (3,565 trials per second), 1.7 s per micrograph on the complete sessions (ecf3711c9: 17.6, 84.7,
89.8, 6,236 and 21.1 / 17.4).

Against ecf3711c9: the 2-Å pilot keeps 1 pick instead of 2 (its 7.80 candidate is gone; highest z 7.72), the complete
sessions 67 instead of 90 picks; the other searches are unchanged (the exhaustive search does not use the near-miss
step). The reading stands: a few picks above the threshold, far too few for a particle set.

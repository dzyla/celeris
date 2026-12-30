# LigandReport: calibration on twelve EMDB entries

**Provenance.** Transcribed, not recomputed, from the message of commit d29de92d1 (2026-11-07). The per-entry
run files were not kept: every number here is stated in a commit message; no archived run output. Reproduction:
scripts/ligand_eval.py on the twelve public entries listed.

Question: do LigandReport's verdicts separate ligands that the wwPDB validation reports score at or above the expected
Q from ligands scored far below it and from displaced decoys, and do its Q-scores agree with the reports' (MapQ)?

Source: the message of commit d29de92d1 (2026-11-07), which set the thresholds and wrote the calibration into the
wiki page; the per-entry run files were not kept. Script: `scripts/ligand_eval.py`. The numbers below are copied from
that message; nothing was recomputed.

## Entries

- High confidence (the wwPDB report scores the ligands at or above the expected Q): 8CT4, 9ZBA, 9DH0, 9N36, 8ESM,
  6RX4; 16 ligands, 2.15 - 3.3 A.
- Low (far below the expected Q): the AEBSF adduct of 9HXQ (wwPDB Q 0.26 - 0.29 against 0.67 expected); amyloid dyes on
  E46K alpha-synuclein fibrils (8X7B, 8X7M, 8X7P, 8X7Q, 8X7R; 60 copies, wwPDB Q -0.17 to 0.55).
- Decoys: each ligand turned and moved 4 - 8 A; 160 decoys.
- Each map imported with its deposited half maps at the deposited resolution; the report run on the deposited model.

## Values stated in the commit message

| Group | Verdicts |
|---|---|
| high-confidence entries, 16 ligands | 16 supported |
| 9HXQ AEBSF adduct, 4 copies | 4 not supported |
| amyloid dyes, 60 copies | 31 ambiguous, 29 not supported (Congo red 16 of 16 not supported) |
| decoys, 160 | 159 not supported, 1 ambiguous, none supported |

- Q-scores against the wwPDB reports' MapQ, all 80 ligands: r 0.999, mean absolute difference 0.009, largest 0.025.
- Time: about 1.6 s per ligand on the CPU.

The thresholds were set on these entries and tested on the same entries and their decoys: the result is in-sample.

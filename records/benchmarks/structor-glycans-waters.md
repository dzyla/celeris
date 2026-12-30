# Structor: glycans and waters on eleven EMDB maps

**Provenance.** Transcribed, not recomputed, from the message of commit 959be0e85 (2026-12-10). The per-map run
files were not kept: every number here is stated in a commit message; no archived run output. The evaluation
scripts that commit used are in the development repository and are not shipped; no shipped script reproduces them.

Question: how precise are the sugars and waters that Structor adds after the second refinement (celeris/structor_extras.py),
and how many of the deposited ones does it find?

Source: the message of commit 959be0e85 (2026-12-10), which added the two steps; its evaluation scripts are in the
development repository and are not shipped. The per-map run files were not kept. The numbers below are copied from
that message; nothing was recomputed.

## Protocol

- 11 public EMDB maps at 2.0 - 3.3 A with half maps, none in the tracer's training split: 5 to set the glycan
  threshold (calibration), 6 to check it.
- The deposited sugars, waters and ions were removed; each step was run on the deposited protein.
- Glycans: sugars grown on N-X-S/T asparagines in half map 1, each kept when half map 2's mean reaches
  max(0.5 x its median at the model, 1 solvent sd) and its parent is kept, then refined in their zone.
- Waters: peaks >= 1 rmsd at 2.4 - 3.4 A from N / O, >= 1 rmsd in both halves, falling off on every side (shape
  share <= 0.4), first shell, one B each.
- A built sugar or water is right when it lies within 1 A of a deposited one (sugars: ring atoms, same name).

## Values stated in the commit message

| | built | within 1 A of a deposited one | precision |
|---|---|---|---|
| glycans, calibration maps (5) | 84 | 74 | 0.88 |
| glycans, calibration maps, without the half-map test | 135 | 91 | 0.67 |
| glycans, check maps (6) | 146 | 124 | 0.85 |
| waters, all maps | 2,661 | 1,094 | 0.41 (0.12 - 0.98 per map) |

- Recall: 0.41 of the deposited N-linked sugars; 0.27 of the deposited first-shell waters (second shell 0.03 - 0.06,
  not placed).
- Time: 6 - 140 s per map for the glycans.
- One entry, EMD-41152, has deposited half maps mirrored about axis 0 relative to its map (correlation 0.11 as
  deposited, 0.68 flipped): fitted and tested in those halves, 2 of 38 sugars were right; with the half-map check,
  37 of 37.

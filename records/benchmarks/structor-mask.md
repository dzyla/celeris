# Structor: region mask on three EMDB maps

**Provenance.** Transcribed, not recomputed, from the message of commit b5cc2c421. Every number here is stated in
a commit message; no archived run output. No shipped script reproduces them; they were Structor jobs on the public
maps named.

Question: does a region mask (`mask`, with the detector's tiles outside the grown mask skipped) change what Structor
builds, and how much time does the tile skip save?

Source: the message of commit b5cc2c421 (2026-12-11); the per-run files were not kept. The numbers below are copied
from that message; nothing was recomputed.

## Protocol

Structor at its defaults (hand auto, refine, side chains), mask none against a Create mask (MaskCreate) mask at its
defaults made from the map; two runs per arm on one RTX 4500 Ada. Scores: C-alpha precision / recall within 1.5 A of
the deposited model.

## Values stated in the commit message

| Map / model | none (two runs) | mask (two runs) | residues built, threaded | detector (+ hand search) time |
|---|---|---|---|---|
| EMD-66861 / 9XGX (RBD + Fv, local refinement) | 0.712 / 0.863, 0.710 / 0.861 | 0.710 / 0.861, 0.719 / 0.873 | 506 in every run; threaded 372 vs 375 | 36 s -> 7-8 s |
| EMD-8118 / 5IRZ (TRPV1, nanodisc) | 0.744 / 0.911 twice | 0.738 / 0.909, 0.740 / 0.911 | 1,931 vs 1,941; threaded 1,745 vs 1,740 | 11 s -> 5.5-6.3 s |
| EMD-7770 / 6CVM (beta-galactosidase) | 0.997 / 0.998, 0.997 / 0.997 | 0.996 / 0.997, 0.997 / 0.997 | 4,085 built, 4,082 threaded in every run | 11 s -> 6-7 s |

- Job time equal within the run-to-run spread except on the local-refinement map (112 s -> 86-94 s).
- Tile skip against a full run, candidates inside the mask: identical except pairs of equal-score peaks within 1.5 A,
  where the merge keeps the other one: 15 / 772, 77 / 2,818 and 36 / 4,586 on the three maps; on the CPU
  47 / 2,807. Repeated full runs were identical.
- No candidate outside the masks lay in a searched tile.

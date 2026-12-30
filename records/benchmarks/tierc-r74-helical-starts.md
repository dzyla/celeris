# Helical starts on TMV (C1 poses, lattice, featureless cylinder with and without the lock), at the release commit

What: the helical-start measurements of Supplementary Note 21 (row 74) made again with the release code: helical
refinement from the poses of a C1 refinement at three stated lattices (both hands), from a cylinder carrying the
lattice, from a featureless cylinder with the lock, and from a featureless cylinder without it. The earlier numbers
came from development runs without a rerunnable record.

Code: 44a067e5b (release). Scripts: `<paper campaign>/tierc/r74.sh` (driver), `r74_starts.py` (chain,
arms, scoring). One RTX 2080 Ti of a cluster node; times are not compared (untimed row). Data file:
`records/data/tierc-r74-helical-starts.json`.

## Chain (all jobs at 44a067e5b)

TMV micrographs (0.9136 Å/px) -> MotionCtf (CTF fit only: single-frame inputs; 300 kV, Cs 2.7 mm, CTF 30-4.2 Å) ->
filament Pick (180 Å wide, step 28.16 Å = 20 nominal rises) -> Extract (box 360 -> 180 px, 1.8272 Å/px) 19,105 segments -> Class2D (30 classes) -> InitialModel (C1)
5.77 Å -> Refine3D (C1) 19,084 segments, 4.01 Å (interpolated 3.999). Each arm is a Refine3D of these segments with the
named preset and the stated rise / twist (the twist's sign is the hand given); every arm keeps 19,058 segments.

Scoring: EMD-55006 aligned to each map (both hands tried; the better kept), soft cylinder of radius 90 Å over the
central 60 % of the box, FSC at 4 Å and 6 Å and its 0.5 / 0.143 crossings.

## Results

| Arm (preset) | Start: rise Å / twist ° | Refined rise Å / twist ° | Resolution, Å (interp.) | FSC vs EMD-55006 at 4 Å | FSC 0.5 / 0.143, Å |
|---|---|---|---|---|---|
| From C1 poses | 1.399 / +22.01 | 1.39949 / 22.03626 | 3.70 (3.654) | 0.987 | 3.656 / 3.598 |
| From C1 poses | 1.399 / -22.01 | 1.39945 / -22.03626 | 3.70 (3.654) | 0.987 | 3.656 / 3.600 |
| From C1 poses | 1.408 / +22.03 | 1.39946 / 22.03624 | 3.70 (3.654) | 0.988 | 3.653 / 3.595 |
| From C1 poses | 1.408 / -22.03 | 1.39946 / -22.03624 | 3.70 (3.654) | 0.986 | 3.653 / 3.599 |
| From C1 poses | 1.42 / +21.6 | 1.37748 / 21.60463 | 3.70 (3.654) | 0.271 | 28.0 / 6.50 |
| From C1 poses | 1.42 / -21.6 | 1.37748 / -21.60458 | 3.70 (3.664) | 0.272 | 28.0 / 6.50 |
| Lattice start (lock) | 1.408 / +22.03 | 1.39946 / 22.03623 | 3.70 (3.654) | 0.984 | 3.652 / 3.596 |
| Lattice start (lock) | 1.408 / -22.03 | 1.39945 / -22.03625 | 3.70 (3.654) | 0.979 | 3.656 / 3.602 |
| Featureless cylinder (lock, three starts) | 1.408 / +22.03 | 1.39941 / 22.03620 | 3.70 (3.654) | 0.989 | 3.655 / 3.598 |
| Featureless cylinder (lock, three starts) | 1.408 / -22.03 | 1.39946 / -22.03623 | 3.70 (3.654) | 0.985 | 3.655 / 3.602 |
| Featureless cylinder, no lock (helical_lock_iters 0) | 1.408 / +22.03 | halves 1.39638 / 22.04842 and 1.39110 / 21.59842 | 29.9 (27.5) | 0.045 | 24.5 / 11.8 |
| C1 refinement (no helical symmetry) | - | - | 4.01 (3.999) | 0.161 | 55.8 / 3.98 |

- Starts 1.399 Å / 22.01° and 1.408 Å / 22.03° (both hands) refined to a rise of 1.39945-1.39949 Å and a twist of
  22.0362° (sign as given), FSC against EMD-55006 0.986-0.988 at 4 Å; the nominal 1.408 Å is off by the pixel-size
  error, as before.
- The third start, 1.42 Å / 21.6°, did not reach that lattice in this run: it refined to 1.37748 Å, at the lower bound of
  its rise search (1.3774-1.4626 Å), with the twist essentially unchanged (21.6046°); the two half maps agree (3.70 Å) but
  the map does not match EMD-55006 (0.27 at 4 Å). The development runs had all three starts at 1.3997 ± 0.0001 Å; that
  is not reproduced for the third start.
- Lattice start with the lock: 0.984 / 0.979 at 4 Å (development value 0.825). Featureless cylinder with the lock (the
  job's three cylinder starts): 0.989 / 0.985.
- Featureless cylinder without the lock did not converge: 29.9 Å, the half maps' twists 0.45° apart, FSC against
  EMD-55006 0.045 at 4 Å (0.5 crossing 24.5 Å).
- The segment count (19,105 from the micrographs at the release defaults) differs from the text's "about 11,600".

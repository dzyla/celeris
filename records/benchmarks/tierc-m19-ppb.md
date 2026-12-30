# relion_postprocess against Celeris's corrected masked FSC on the part-B maps (ppB), scored at the release commit

What: criterion A3 of the refine-controls comparison on part B's maps (five sets H1-H5, 22 maps per set: 13 Celeris
refinements - local regularisation on / off at three seeds, ref_denmod, and the map-only arms at three seeds - and
non-uniform refinement, Blush and SIDESPLITTER at seeds 1-3): Celeris's corrected masked FSC 0.143 and
relion_postprocess's resolution in each set's common mask on the same half maps. The quoted "106 of the 110 maps" came
from an earlier run's maps; this record scores the maps of the run made at ecf3711c9 with the release scoring code.

Code: scoring at 44a067e5b (release); the maps are those of the ecf3711c9 run (labels `qecf371_*`), not refined again.
Scripts: `<development scripts>/tierc/ppb.sh` (driver; links that run's work folders and writes RELION's
files apart), `scripts/refine_controls_pp.py`, `scripts/refine_controls.py` (`relion_postprocess`,
`align_to_reference`). RELION 5.0.1 (commit f6d3ad), `relion_postprocess --auto_bfac --autob_lowres 10`, randomisation
from FSC 0.8 (default). Other programs' half maps are put in the set's `on_s0` frame first. Data file:
`records/data/tierc-m19-ppb.json`.

## Result

104 of the 110 maps within one shell; no RELION error.

| Set | Map | Celeris 0.143, Å | relion_postprocess, Å | Shells | RELION randomised beyond |
|---|---|---|---|---|---|
| H1 | Celeris from the start map alone, local_reg off, seed 3 | 3.071 | 3.126 | +2.0 | 6.48 Å |
| H3 | Celeris from the start map alone, local_reg on, seed 2 | 3.669 | 3.619 | -2.0 | 10.43 Å |
| H5 | SIDESPLITTER s1 | 12.857 | 10.286 | -7 | 12.86 Å |
| H5 | Blush s2 | 18.0 | 7.5 | -28 | 18.95 Å |
| H5 | SIDESPLITTER s2 | 20.0 | 9.474 | -20 | 20.0 Å |
| H5 | SIDESPLITTER s3 | 14.4 | 9.231 | -14 | 14.4 Å |

- The four H5 maps of Blush and SIDESPLITTER outside one shell are the same four as in the earlier count (maps whose
  FSC falls early; RELION randomises from 13-20 Å and reads finer).
- Two Celeris maps are two shells apart (H1 at 1.2156 Å/px, box 288: 3.071 against 3.126 Å; H3 at 1.4 Å/px, box 380:
  3.669 against 3.619 Å), one in each direction. The earlier run's maps had none.
- Old -> new: 106 of 110 -> 104 of 110 (maps of a different run; scoring at the release commit).

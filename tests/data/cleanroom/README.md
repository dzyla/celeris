# Clean-room fixtures

Behaviour records of functions being rewritten from behaviour-only specifications. Each file holds inputs and the
outputs of the implementation that is being replaced (generated once, 2026-12-10, before the functions were stubbed);
tests/test_cleanroom_fixtures.py checks the rewrite against them. Inputs stored as float16 were used in float32 exactly
as stored.

| File | Function(s) | Cases |
|---|---|---|
| tomo_extract_tilt.npz | celeris.tomo_extract.extract_tilt | 6: bin 1 / 1.5 / 2 / 2.5 / 3; even and odd box and crop; invert on / off; premultiply on / off; circle crop on / off; ctf fitted / flip / none; a per-tilt B-factor column; positions at exact half pixels (positive and negative), at the image edges, random |
| tomo_soft_circle.npz | celeris.tomo_extract.soft_circle | 5: even / odd n, radius, edge width |
| tomo_visible.npz | celeris.tomo_extract.visible | 3: shapes 380 x 400 and 101 x 99; radii 20, 35.5, 10; max dose 0 (any), 60, 30; points exactly on the margin |
| cryosparc_optics.json | celeris.optics.relion_row_from_cryosparc, cryosparc_odd | 16 rows (300 / 200 / 120 kV; Cs 2.7, 1.2, 0.01, 0; zero and non-zero tilt, trefoil, tetra, anisomag; a group Cs differing from the optics'; all zero); 15 odd cases |
| cryosparc_even.npz | celeris.optics.cryosparc_even | 15: exact quartics and one with a non-quartic remainder per optics |
| cryosparc_test_model.npz | tests/test_cryosparc_optics.py _cs_odd, _cs_quartic, _cs_chi | 2 wavelengths x 3 parameter sets on 200 frequencies (q = 0 and axes included) |
| interop_oracle.npz | scripts/interop_roundtrip.py relion_matrix, relion_angles, relion_ctf (and abinitio.euler_to_matrix) | 60 angle triples (tilt 0, 180, 90, 1e-7 included); CTF at 3 optics on a 21 x 21 frequency grid x 4 particles |
| warp_px.npz | the earlier tests' Warp projection helper (removed); now checked against celeris.warp_geometry | 9 tilts, 25 points, 3 (lx, ly) pairs (0, 0 included) |
| masked_fsc_relion.npz | celeris.abinitio.relion_randomised, relion_corrected_from; corrected_masked_fsc(relion=True) | grids n = 8, 9, 16 x k_r 1, 3, 5; k_r 0 .. 11; 2 pairs of 20^3 half maps with masks |
| sharpen_relion_weights.npz | celeris.sharpen.relion_fit_fsc | 5 curves: falling through zero, recovering after a near-zero shell, NaN and > 1 values, shell 0 = 0 or -1 |
| volume_symmetrize.npz | celeris.abinitio.Volume.symmetrize | C4 (b 6), D2 (b 7), C3 (b 6), pad 2; random accumulators |
| deconv_filter.npz | celeris.tomo_reconstruct.deconv_filter | 3 settings (pixel size, strength, falloff, high-pass) on 300 frequencies |

## Real output files (second check, after the fixtures pass)

Public data only; nothing from these is copied here.

- **Tilt-stack extraction:** the RELION 5 subtomogram-averaging tutorial (HIV-1 VLPs, EMPIAR-10164 subset). Extract job
  `Extract/job010` with bin 6, box 192, crop 96, max dose 50, and the `_stack2d.mrcs` files it writes.
  `scripts/tomo_extract_eval.py` compares a TomoExtract of the same picks with those files. It reads only the files.
  - Our copy of the tutorial's metadata holds the stars but not the stacks. Regenerate the stacks with RELION 5 from
    the tutorial's inputs, or download the tutorial's precalculated results.
- **Masked FSC and sharpening, RELION mode:** relion_postprocess output (postprocess.star) on public half maps, for
  example beta-galactosidase (EMPIAR-10204). Compare the corrected FSC column and the B-factor with Sharpen
  `fit_method` relion.
- **cryoSPARC fields:** no public `.cs` file with fitted higher-order aberrations is held on our machines. The
  measurement protocol in the specification (Global CTF Refinement on simulated particles, black box) produces them.
- **Warp geometry:** Warp / WarpTools tilt-series `.xml` files of a public data set, for example the EMPIAR-10164
  tutorial processed with WarpTools. Compare positions with `tomo_external.read_warp` and `celeris.warp_geometry`
  (the black-box measurement: records/benchmarks/warp-blackbox-spec.md).

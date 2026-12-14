# FSC weighting: half spectrum (default) or full spectrum

> For developers: this page describes the implementation. Users find the job's description in the guides and the wiki.

An FSC is computed from the rfftn half spectrum (kx >= 0). Two ways to count it:

- **half** (default; `CELERIS_FSC_WEIGHT` unset or `half`): every stored coefficient once, which gives numbers
  comparable with RELION's.
- **full** (`CELERIS_FSC_WEIGHT=full`, or `weight="full"` in `abinitio.fsc_maps` / `corrected_masked_fsc`): each
  coefficient counts for itself and its Friedel mate (weight 2), except the kx = 0 plane and, for an even box, the
  kx = n / 2 plane, whose mates are stored themselves (weight 1). This is the FSC of the complete spectrum
  (tests/test_fsc_weight.py checks it against an fftn count) and does not depend on which axis is x. The directional
  FSC (`diagnostics.directional_fsc_3d`) and the 3D regularisers count this way.

The half count weighs the kx = 0 plane twice as much, relative to the rest, as the full spectrum does. It matters only
when the signal-to-noise ratio differs strongly between that plane and other directions.

## Measured (`scripts/fsc_weight_eval.py`, corrected masked FSC in each job's mask)

Resolution at FSC 0.143, interpolated crossing / RELION shell rule, half vs full:

| half maps | half | full | largest FSC difference, any shell |
|---|---|---|---|
| beta-gal Refine3D (D2, 3,965 particles, box 450, 0.885 Å) | 3.142 / 3.161 Å | 3.143 / 3.161 Å | 0.0015 |
| HCN1 Refine3D (C4, box 256, 1.30 Å) | 3.997 / 4.010 Å | 3.998 / 4.010 Å | 0.0023 |
| CB1 Refine3D (C1, 90,959 particles, box 240, 1.032 Å) | 3.794 / 3.810 Å | 3.788 / 3.810 Å | 0.0031 |
| TMV helical Refine3D (box 360, 0.914 Å) | 2.329 / 2.333 Å | 2.329 / 2.333 Å | 0.0006 |
| HIV CA TomoRefine3D (C6, box 128, 2.7 Å) | 5.632 / 5.666 Å | 5.632 / 5.666 Å | 0.0019 |

FSC 0.5 and the unmasked FSC: at most 0.04 Å apart (CB1 unmasked 0.5: 7.412 vs 7.375 Å); the shell-rule numbers are the
same in every case. On real maps the choice changes no reported resolution.

Anisotropic synthetic (n 64, signal confined to a Gaussian slab about the kx = 0 plane, isotropic noise), shell-10
FSC with the axes as they are / x and z swapped:

| slab width, signal amplitude | half | full |
|---|---|---|
| 2.0 voxels, 6 | 0.876 / 0.857 | 0.856 / 0.856 |
| 0.5 voxels, 3 | 0.426 / 0.284 | 0.291 / 0.291 |
| 0.5 voxels, 1.5 | 0.167 / 0.104 | 0.107 / 0.107 |

The half count reads such a map better when its strong plane lies at kx = 0. Maps with a missing cone or strong preferred orientation are where the two could differ; none of the five
real maps above shows it.

The default is `half`, which gives numbers comparable with RELION; `full` is independent of the axis order.

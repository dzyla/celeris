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

On five real maps (β-galactosidase, HCN1 and CB1 Refine3D, a TMV helical Refine3D and an HIV CA TomoRefine3D), the two
counts gave the same resolution by the RELION shell rule, and the FSC curves differed only in the third decimal. These
development checks were not kept as a record; run the script to repeat them.

On an anisotropic synthetic map (signal confined to a slab about the kx = 0 plane, isotropic noise), the half count
reads a higher FSC when the strong plane lies at kx = 0 than when the axes are swapped, whereas the full count gives the
same value for both orders. Maps with a missing cone or strong preferred orientation are where the two could differ.

The default is `half`, which gives numbers comparable with RELION; `full` is independent of the axis order.

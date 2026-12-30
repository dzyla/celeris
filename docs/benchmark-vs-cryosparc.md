# Comparison with cryoSPARC on the same particles: protocol

> CryoSPARC v5.0.6 (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

This page describes how Celeris and cryoSPARC were compared on the same particles: data sets, jobs, masks and scores.
The measured results are in [results.md](results.md) and in the records it links.

## How it was measured

- cryoSPARC v5.0.6 on one workstation. Jobs were queued through cryosparc-tools 5.0.3, each on one RTX PRO 4000
  Blackwell (24 GB) named explicitly. Each job used cryoSPARC's defaults except the symmetry and the K
  listed. Times are the job record's `started_at` to `completed_at`, so they leave out time spent in the queue
  (2-5 s per job).
- Celeris ran on the same machine and the same GPU model, one idle RTX PRO 4000 per job
  under a 64 GB memory cap with the GPU ledger on. Refine3D was run with the defaults and with the built-in High resolution preset, the one the form offers
  for this case. On membrane sets the preset Membrane or flexible was run as well (High resolution plus local regularisation of the
  references, the micelle weighted down in the alignment, a wider alignment band, noise spectra per micrograph, mask
  edges that tighten as the map improves, density-modified references; `celeris/jobpresets.py`). Its settings were
  chosen in tests that included the HCN1 and CB1-Gi particle sets of this page (with β-gal, T20S and INX-6), so on
  those two sets it is not a held-out result. Times are the
  job's `seconds`: from the start of the job's process (imports included) to the job's status finished, after the
  final FSC, sharpening, local resolution and every output file. The two programs' times therefore have the same
  boundaries.
- **Same particles, same start.** cryoSPARC imported the Celeris particle stacks and CTF from a RELION .star
  (`Import Particle Stack` with sign -1, because Celeris stacks hold white protein).
  Both programs started 3D refinements from the same map (imported into both) and used the published symmetry.
  cryoSPARC resamples a start map that has another box or pixel size itself.
- **One scoring for every map:**
  - Every map is put in the frame of a reference map: cryoSPARC's homogeneous refinement. `voltools.align_maps` is
    used locally; a global search (with the hand checked) is used where the frames differ. A flip or a shift is applied
    exactly; a rotation is interpolated only if it is larger than 2°.
  - There is one common mask for all maps of a set: `masks.auto_mask` of the summed, normalised half maps of
    every map. FSC is computed from the unfiltered half maps, by `sharpen.postprocess`: masked, corrected by
    phase randomisation, with the 0.143 crossing read by one rule (`maputil.resolution_from_fsc`, RELION's). Also
    given: FSC 0.5, the interpolated 0.143 crossing, the unmasked 0.143, the mean corrected FSC over a band near the
    resolution, and cFAR (`diagnostics.directional_fsc_3d`).
  - Map-model comparisons use the deposited model, docked by `modelfit.fit_model` into each map sharpened at one
    matched B (the mean of the maps' own fitted B). The hand is checked once on the reference, and a mirrored
    reference flips every map. Reported: the masked map-model FSC 0.5 and its mean over the band. The model is then
    refined into each map by `modelrefine.refine_model` at that map's own 0.143 resolution and scored by
    `modelval.report` (CC_mask / volume / peaks / box, Q of non-H atoms, Ramachandran, clashes, bond and angle rmsZ).
    This is done twice: once in Celeris's Sharpen at the matched B × the common mask, and once in each program's own
    sharpened map × the common mask. Masked maps are compared only with masked maps; none of the maps had exact zeros
    before masking.
- **cryoSPARC NU half maps.** In cryoSPARC v5.0.6 NU refinement writes its half maps after its adaptive filter (its
  outputs are map, half_A / B, map_sharp and masks). On HCN1, the ratio of the high-passed power inside the mask to
  that outside it was several times higher for these half maps than for the half maps of a homogeneous reconstruction
  at the same poses or for Celeris's unfiltered half maps. The FSC of the NU half maps is therefore the FSC of filtered half maps and is
  not measured the same way as an FSC of unfiltered half maps. Rows "cryoSPARC NU" give that FSC as cryoSPARC reports it. Rows "cryoSPARC
  reconstruct at NU poses" are `homo_reconstruct` at the NU job's poses, which gives raw halves; this is the
  half-map FSC to compare with Celeris's. Map quality of the cryoSPARC NU arm is judged on the final maps, against the model.
- 2D quality without a ground truth: odd / even
  class averages are rebuilt from each program's written alignments, and the FRC 0.143 is given per class.
- Ab initio maps are aligned (global search, both hands) to the final refined map and compared by FSC 0.5 against
  it, plus the map-model FSC 0.5 of the docked model.

# Focused 3D classification on simulated particles with known states

Question: which differences inside a small, known region of a particle do Class3D, Class3D with a focus mask and
HeteroRefine find, when the particles carry the noise, the views and the pose errors of a real refinement?

This page holds the measurements that the Class3D wiki page quotes. All of them are of Celeris development
versions of November 2026, before version 0.4.1; the classification has changed since (the variability start,
the references without the particle's own fold and the class-difference form), so they describe that version and
the limits set by the poses, not the current release. The heterogeneity record (heterogeneity.md) holds the
measurements of the released Class3D on mixtures at their true poses. The HeteroRefine arms started from $K$ copies
of the consensus map, a start the current job refuses (it takes $K$ different maps).

## Test bed

Reference for the noise and the views: EMPIAR-10204 (E. coli beta-galactosidase, the RELION-3 tutorial data set;
4,452 particles, 1.2445 Å/px, box 256, 200 kV). A D2 refinement of it gives each particle's view, shift and
defocus and the signal-to-noise ratio per Fourier shell.

States: PDB 6CVM (beta-galactosidase tetramer, D2), protein atoms, maps at 2.0 Å/px in a box of 128:
- a domain absent: whole residues around the centroid of chain A's domain 5, 5 / 10 / 30 % of the particle's mass;
- a partner absent: 3 % of the mass (118 residues) at one site, bound in 20 % or 50 % of the particles;
- a hinge: chain A's domain 5 (residues 737 - 1023, 7 % of the mass) turned by 5 / 10 / 15°;
- one state only, classified with K 2 (control).

The focus mask of a case is the density of the region's atoms (for the hinge: the domain in every state), blurred
by 3 Å, cut at 5 % of its peak, grown by 6 Å with a 6 Å cosine edge: the mask a user would draw around a known
region. It covers 0.6 to 3.3 % of the box.

Particles: 50,000 per case, one data set per case; views = a real refined view times a random D2 copy with a 2°
Gaussian jitter; shifts = a real refined shift + 0.5 Å; CTF per micrograph of 200 particles from a real
micrograph's defocus; B 50 Å² on the signal; Gaussian noise coloured so that every shell has the real data's
signal-to-noise ratio at that frequency (scaled by the box area); random half sets. Every method works on the
poses of one C1 Refine3D of the particles imported without poses (resolution 4.06 Å), so the poses carry a
realistic error; each half set also has a consensus of its own for the half-set runs.

Bayes classifier (the ceiling): each particle assigned with the true maps, its CTF and the noise level, to 8 Å, at
the true poses and at the consensus poses.

## Arms (K = the number of states, seeds 0 and 1)

- Class3D without a mask, on that version's defaults (`res_a` 8 Å, hard classes, variability start).
- Class3D with the focus mask, `subtract` on and off.
- Class3D with the focus mask, `subtract` on and `sym_expand` D2; a particle is counted in the rarest class among
  the classes of its four copies.
- HeteroRefine with K copies of the consensus as references (global search in the first iteration, 12 iterations
  from 20 Å), without a mask and with the focus mask as its mask.
- RELION 4.0 Class3D (Scheres 2012; Kimanius et al. 2021) at the consensus poses with the focus mask
  (`--skip_align`, `--solvent_mask`, T 4, 25 iterations, initial low-pass 60 Å, the consensus map as reference),
  12 CPU threads.

Score: the adjusted Rand index (ARI) of the classes against the states. Celeris jobs ran on one NVIDIA RTX 4500
Ada or RTX A5000 each. Code: development commit 601fbfec. Every run is in `records/data/hetero-testbed.json`.

## Results (ARI, mean of two seeds)

| States (50 / 50 unless noted) | Class3D, no mask | Class3D, mask, subtract | Class3D, mask, no subtract | Class3D, mask, subtract, `sym_expand` D2 | HeteroRefine | HeteroRefine, mask | RELION, mask | Bayes, true poses | Bayes, consensus poses | asymmetric state at another D2 copy |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| a domain of 5 % of the mass absent | 0.193 | 0.405 | 0.296 | 0.536 | 0.002 | 0.009 | 0.001 | 0.781 | 0.449 | 18 % |
| 10 % absent | 0.575 | 0.641 | 0.613 | 0.774 | 0.005 | 0.122 | 0.601 | 0.924 | 0.679 | 12 % |
| 30 % absent | 0.917 | 0.921 | 0.925 | 0.953 | 0.842 | 0.668 | 0.941 | 0.999 | 0.941 | 8 % |
| a 3 % partner, bound in 20 % | -0.001 | 0.248 | -0.002 | 0.230 | 0.001 | -0.001 | 0.003 | 0.664 | 0.281 | 26 % |
| a 3 % partner, bound in 50 % | 0.014 | 0.214 | 0.085 | 0.302 | 0.000 | 0.003 | 0.000 | 0.619 | 0.258 | 29 % |
| a 7 % domain turned by 5° | 0.000 | 0.023 | 0.000 | 0.116 | 0.000 | 0.000 | 0.000 | 0.483 | 0.062 | 62 % |
| a 7 % domain turned by 10° | 0.001 | 0.240 | 0.113 | 0.569 | 0.000 | 0.000 | 0.192 | 0.785 | 0.241 | 42 % |
| a 7 % domain turned by 15° | 0.382 | 0.496 | 0.468 | 0.765 | 0.006 | 0.021 | 0.477 | 0.893 | 0.493 | 23 % |

Per seed, where the page quotes them: mask without subtraction, partner in 20 %: 0.007 and -0.011 (in seed 0 one
class of 1.6 % of the particles); turned by 10°: 0.000 and 0.226. Job times of the Class3D arms on the cases of the
table without the 5° turn: 33 - 128 s.

One-state control (K 2): Class3D with the mask and subtraction put 2.1 % and 2.7 % of the particles in the second
class; its half-set check read r 0.02 in both seeds and reproduced no class; each half set classified from its own
consensus agreed with the full run at ARI 0.02 and -0.01. RELION with the mask left 1.5 % in the second class in
both seeds. RELION's smaller class held 0.6 to 2.6 % of the particles on the 5 % domain, both partner cases and
the 5° turn as well.

EMPIAR-10180 (pre-catalytic spliceosome, 139,715 particles, 139,700 of them in the Celeris runs, K 3, the deposited SF3b mask; no labels are
published, so the classes are compared with the particles' published latent coordinates by the held-out accuracy
of a 20-nearest-neighbour prediction of the class): HeteroRefine with the mask 0.54 and 0.48, against 0.53 and
0.49 for its largest class's share.

## Later development measurements on the same particles

With the references made without each particle's fold and the class-difference form (`loo_folds` 8,
`diff_filter` on; a development version of late November 2026), Class3D without a mask read, seeds 0 / 1: 5 %
absent 0.222 / 0.228, 10 % absent 0.578 / 0.580, 30 % absent 0.937 / 0.938, turned by 15° 0.437 / 0.436. No
per-run data file of these runs is kept here.

## The particle inside its own reference (mixtures at the true poses)

On the 50 / 50 mixture of the heterogeneity record (m1: 40,000 particles, SNR 0.01, true poses; seed 0, one
E-step, a development version of November 2026): the Bayes classifier to 8 Å reaches ARI 0.854; the true state
maps as references 0.855; references reconstructed from the true labels with each particle inside its class's
reference 0.938; the same references without the particle's fold 0.755. No per-run data file is kept here.

## What is left

- The Class3D arms have not been run again at a released version on this test bed.
- The mask is drawn from the known region; a mask found from the data is not tested.
- One particle, one symmetry and one noise level.

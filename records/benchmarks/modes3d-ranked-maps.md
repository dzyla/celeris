# ModeMaps kernel maps: ranked maps against the linear map

**Provenance.** Transcribed, not recomputed, from the messages of commits 21d0ee802, 61d53e491 and d7279475b. Every
number here is stated in a commit message; no archived run output. No shipped script reproduces them.

The measurements behind the "Kernel maps" section of the Modes3D wiki page: per target particle (left out of every
fit) one complete map chosen on held-out neighbouring images (`kernel_method` ranked), against the linear map of the
union fit at its first rank cap. Score on CryoBench (simulated data sets with published poses and true states,
signal-to-noise ratio 0.01): the mean masked FSC-AUC between each target's map and its true state; on EMPIAR-10076,
which has no true states: the error of predicting held-out images.

Source: the messages of commits 21d0ee802 (product path) and 61d53e491 (confirmation run), which changed the
defaults on these numbers; the values below are copied from them. The per-target files were not kept in the
repository.

## Product path (commit 21d0ee802)

Measured through `covariance_reconstruction.kernel_stream`, the code the job runs, at the product's settings:
Modes3D rank 3, maps on the 128-pixel image grid, the fit box and band of a Modes3D job at 8 Å for IgG-1D and at
14.4 Å for Tomotwin-100 (at 8 Å that 4.5 Å-per-pixel set leaves no held-out band); targets: the 100 per data set of
the development runs. Rank-3 linear map of the union fit: 0.312 (IgG-1D) / 0.080 (Tomotwin-100).

| `rank_cap` | IgG-1D (better / tied / worse) | Tomotwin-100 (better / tied / worse) |
|---|---|---|
| 0 | 0.350 (100 / 0 / 0) | 0.097 (78 / 16 / 6) |
| 16 | 0.355 (100 / 0 / 0) | 0.159 (94 / 0 / 6) |
| 32 | 0.358 (100 / 0 / 0) | 0.191 (95 / 0 / 5) |

Research configuration on the same targets: 0.360 / 0.189. Union rank chosen by held-out images at `rank_cap` 32:
IgG-1D 13, Tomotwin-100 32. Cost on a shared RTX PRO 6000, 80,000 images, `rank_cap` 0 -> 32: fits 139 -> 957 s
(IgG-1D) and 247 -> 1788 s (Tomotwin-100), GPU peak 2.8 -> 11.1 GB and 2.4 -> 6.9 GB.

## Confirmation run (commit 61d53e491)

The research driver (rank caps 10 to 32, 96-pixel fits, 128-pixel maps) on targets no development run had used (100
per data set), against the linear map of the same fits at the first rank cap:

- CryoBench IgG-1D, IgG-RL, Tomotwin-100 and Ribosembly: mean FSC-AUC to the true state 0.318 against 0.252, better
  on 96 - 100 of 100 targets in each;
- EMPIAR-10076: 79 targets better and 21 worse, gains summing to 520e-9 against losses of 39e-9 (held-out image
  error); the 18 single-image losses beyond the noise threshold did not carry over to other films.

Development numbers before the confirmation (commit d7279475b, CryoBench, four data sets): mean FSC-AUC 0.2538 ->
0.3196 against the Modes3D first-cap linear map.

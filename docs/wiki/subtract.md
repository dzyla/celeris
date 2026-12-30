# Subtract: particle images of one region

## In plain words

Sometimes only one part of a protein is of interest, but every picture shows all of it, and the large rest gets in the
way. The rest cannot be cut away with scissors, because in a projection everything lies on top of everything else.

It can be taken away by calculation. The program knows the map and the direction each picture was taken from, so it
can compute what the unwanted part looks like in that picture and subtract it. What remains is a picture of the part
you want. It can then be sorted or refined on its own ([[class3d]], [[localrefine]]). The better the map and the
directions, the cleaner the result.

## What the job does

*Particle subtraction* removes part of the map from every particle image: the projection of the map on one side of a
mask, at the particle's refined pose and with its CTF. The mask marks either the region to keep (everything outside it
is subtracted, and what is left is, as far as the map can tell, an image of the masked region alone) or the density to
remove (everything inside it is subtracted: a detergent micelle, a nanodisc, a bound Fab or a flexible domain, and the
rest of the particle is kept). The job can also re-centre each new box on the region kept, cut a smaller box, and
expand by a point group (one image per symmetry copy of the region). The result is a particle job that is also a poses
job: the input for 2D classification, focused 3D classification ([[class3d]]) or local refinement ([[localrefine]]).
With `revert` the same job gives back the original, unsubtracted images of a subtracted particle set, with the poses
found on the subtracted images carried back to the original boxes. The method is the signal subtraction of Bai et al.
(2015) and RELION (Scheres 2016), with the re-centred, re-boxed sub-particles of localised reconstruction (Ilca et al.
2015).

## The problem

A refinement aligns a particle by everything in it. When one part moves relative to the rest, or is present on only
some particles, the big rigid part decides the poses and the classes, and the small part comes out blurred. If the
images contained only that part, a classification or a local refinement could look at it alone. The rest cannot be
cut out of a projection image (it overlaps the region along every ray), but its appearance is known: the
consensus map, at each particle's pose. Subtracting its projection removes it, up to the errors of the map, the pose
and the CTF.

## The idea in simple terms

Imagine a photograph of a person standing in front of a known building. If a photograph of the empty building taken
from exactly the same spot, with the same lens and the same light, is available, subtracting it leaves the person
alone. Subtraction does this for every particle image: the "photograph of the building" is the projection of the map
outside the mask, made at the particle's orientation and shift and blurred by its CTF. How well it works depends on
how well the map, the pose and the CTF match the image; what does not match stays behind as a faint ghost.

The picture leaves out the scales: the map and the images are in different units and the particles differ in
contrast, so the projection is scaled to each image before it is subtracted (below).

## The model

A particle image at pose $A_i$, shift $t_i$ and CTF $c_i$ ([[ctf]], [[projection]]) is the projection of the map
inside the mask $M$ plus that of the map outside it, plus noise:

$$X_i(k) = c_i(k)\, e^{-2\pi i\, k \cdot t_i} \left( P_{A_i}[V M] + P_{A_i}[V (1 - M)] \right)(k) + N_i(k)$$

The subtracted image takes the second term away, with two scales that put the map into the data's units:

$$Y_i(k) = X_i(k) - a_i\, g(|k|)\, c_i(k)\, e^{-2\pi i\, k \cdot t_i}\, P_{A_i}[V (1 - M)](k)$$

With `mask_marks` remove the mask marks the density to remove, and the first term is subtracted instead: $V M$ in
place of $V (1 - M)$. Everything below holds for either. Such images still hold the rest of the particle, so a local
refinement of them ([[localrefine]], `subtract`) subtracts the rest outside its focus mask - without the part already
removed, which the images no longer hold.

- $V$ is the particle's **own half map** (the half it was aligned against, as in CTF refinement and polishing: the
  gold standard stays intact), times the refinement's solvent mask, weighted by $\sqrt{2\,\mathrm{FSC}/(1 + \mathrm{FSC})}$
  and cut at the refinement's resolution. Beyond that resolution nothing is subtracted: the map has no reliable signal
  there, and subtracting its noise would add noise. The weight is the full map's figure of merit, not the half map's
  own; inside the band its per-shell factor is absorbed by $g(s)$ below (a per-shell least-squares scale of the
  projection to the data), so the subtracted projection is the half map scaled to the data shell by shell whatever
  the weight. The half map contains the particle's own image, so a share of that particle's noise is subtracted with
  it. The share falls as the number of particles grows and is largest at high resolution, where few images cover
  each Fourier voxel; it is small for data sets of thousands of particles.
- $g(s)$, one curve for all particles, is the per-shell least-squares scale of the whole map's projection
  $m_i = c_i e^{-2\pi i k \cdot t_i} P_{A_i} V$ to the particles (the map's B-factor and units are not the data's):

$$g(s) = \frac{\sum_i \sum_{|k| = s} \mathrm{Re}(\bar{X}_i\, m_i)}{\sum_i \sum_{|k| = s} |m_i|^2}$$

  smoothed over 3 shells, clamped at 0, constant below the fit band and 0 beyond the resolution.
- $a_i$ is the particle's own scale (ice thickness, local contrast), the noise-weighted least squares of $g\, m_i$ to
  $X_i$ over the band from `res_lo_a` to the resolution, with $w(k) = 1/\sigma^2(|k|)$ from the residual power:

$$\hat{a}_i = \frac{\sum_k w\, \mathrm{Re}(\bar{X}_i\, g\, m_i)}{d_i} \qquad d_i = \sum_k w\, |g\, m_i|^2$$

  A single particle's $\hat{a}_i$ is noisy (variance $1/d_i$), so it is shrunk toward the median $\bar{a}$ by its
  reliability (empirical Bayes; $\tau^2$ = the variance of the $\hat{a}_i$ less their mean noise variance):

$$a_i = \bar{a} + \frac{\tau^2}{\tau^2 + 1/d_i}\,(\hat{a}_i - \bar{a})$$

  and a negative result is set to 0. With `scale` shell every $a_i$ is 1.

**The model's box.** An image is cut from a micrograph: the CTF spreads the signal of density near the box edge
beyond the edge, and a shift moves density across it; both are lost from the image. A model made in the particle's own
box (CTF and shift as products of spectra) wraps them round to the opposite edge instead, and subtracts density there
that the image does not hold. The delocalisation is $\lambda \Delta f / d$: at 300 kV, 2.5 µm defocus and 4 Å it is
120 Å, of the order of the box. So each model is made as the image was: the projection is placed in a box `pad` times
the particle box (real space), multiplied there by the CTF and the shift, and cut back to the particle box. The
per-shell and per-particle scales are then fitted to these models.

**Re-centring.** The centre $c$ of the region kept (the mask's weighted centre of mass; with `mask_marks` remove, that of
the refinement's solvent mask times $1 - M$; Å from the box centre) projects to
$p_i = (A_i c)_{xy} + t_i$ in the image. Multiplying the spectrum by $e^{2\pi i k \cdot p_i}$ moves that point to the
box centre, and the new box is cut around it. The pose keeps describing the consensus map about its own centre, with
shift $t_i - p_i$; jobs that refine or classify these images against a consensus-frame map (Refine3D, Class3D,
LocalRefine) move the map, half maps and mask by $-c$ first, so they work in the region's frame. A LocalRefine of
these images writes its poses back the same way (consensus frame, about the images' box centres), so a Class3D or
Refine3D at a LocalRefine's poses works in the same Subtract's frame. Jobs that reconstruct these images at such poses without
a reference of their own (Reconstruct, Sieve, ParticleCurve) do the same: the shifts become $t + (A c)_{xy}$, a mask
or comparison map given in the consensus frame is moved by $-c$, and the job records the region's frame; CtfRefine
moves its half maps and shifts alike. MultiBody (its body masks moved by $-c$), Modes3D and the jobs made from it,
ClassAverages from 3D poses and the fixed-pose ladder of BestMicrographs work in the region's frame in the same way.
MapScore, which has no poses, compares these images with the region of a consensus-frame map: the map moved by $-c$,
kept inside the mask the Subtract job kept, and cut to the images' box. The consensus refinement's own poses, matched to the re-centred images, are in
the consensus frame too and are moved the same way. Poses that are already in the region's frame (a Refine3D, Class3D
or Reconstruct of the re-centred images, or a LocalRefine started from one) are used as they are, and the original
images at any of these poses stay in the consensus frame. HeteroRefine has no region frame: it refuses re-centred
images at consensus-frame poses and runs at the poses of a Refine3D of those images.

**Symmetry expansion.** With `sym_expand` a point group with operators $S_k$, each particle is used once per operator
at pose $A_i S_k$ ([[symmetry]], [[symexpand]]). Copy $k$ keeps the region at its $k$-th symmetry position, centred on
$(A_i S_k c)_{xy} + t_i$: each copy is a different image. Copies keep the particle's uid and half set (copies split
across halves would inflate the FSC), with a column `copy`; (uid, copy) is the row's key.

**Revert.** A subtracted particle set, or a refinement, classification or selection of one, keeps each particle's
uid. `revert` makes a particle job of the same particles on their original images: the images the first subtraction
read (an extraction, a polishing, a CTF refinement), in their original box, read where they are (no image is written,
so they are the original images bit for bit). The poses come from the poses input (default: the particles job's). Each
row's aligned centre in the micrograph is the box centre of the images its poses were found on plus its shift; the
new shift is that centre minus the original box centre, which undoes the re-centring and the new box. Poses of a
refinement in a region's frame (a Refine3D or Class3D of re-centred images, its map moved by $-c$) are first moved
back: $t - (A c)_{xy}$. The map that goes with the reverted poses is that of the refinement the subtraction used.
Symmetry-expanded rows ($A S_k$ for copy $k$) give, with `copies` best, one row per particle: the best-fitting copy's
pose turned back by its operator, $A_k S_k^{\mathsf{T}}$, a pose of the whole particle; with `copies` all, every copy
is kept as a pose of the original image, as a SymExpand job's rows.

## A worked example

Take a particle whose region of interest, a domain 30 Å across, sits 50 Å from the box centre. With `recentre` on and
the domain's centre $c$ at 50 Å along $x$, a particle seen from the top ($A_i$ the identity, $t_i = 0$) has the domain
at $p_i = (50, 0)$ Å in its image; the new box is cut around that point. A particle seen from the side, turned by 90°
about $y$, has $(A_i c)_{xy} = (0, 0)$: the domain lies on the beam axis through the box centre and the new box stays
where it was. With `sym_expand` C4 on a tetrameric channel, each particle gives four images, one per subunit, each
centred on its own subunit's domain; a 400,000-particle set becomes 1.6 million images, all copies of a particle in
its half set.

## The algorithm

1. Match the particles to the poses job by uid. A SymExpand job as poses gives one row per copy, all copies of a
   particle sharing its image; rows are sorted by micrograph and stack slice.
2. Measure the region kept on the refinement's grid (the mask, or with `mask_marks` remove the solvent mask times one
   minus the mask): centre and radius; and the mask's soft edge (`mask_edge_a`: the volume between 0.02 and 0.98 over
   its surface). Warn when the region reaches past the original box for more than 1 % of the particles, or is larger
   than the new box.
3. Apply optics an earlier CtfRefine left to be applied on the fly (images corrected as read, defocus in the
   corrected frame, even aberrations in the CTF).
4. For each class and half set, build two volumes (the whole map and the map outside the mask, or inside it, both
   solvent-masked, FSC-weighted, cut at the resolution) on a small box whose Nyquist is just past the resolution;
   their projections are zero-padded to the particle box. Each model is then made in the `pad` box (projection in
   real space, CTF and shift there, cut back).
5. On whole micrographs until at least 2,000 rows: fit $g(s)$; then the noise power per shell from the residual;
   then the spread $\tau^2$ of the per-particle scales.
6. Every micrograph (read two ahead on threads): per row, the projections, the shrunk $a_i$, a fit score (the
   noise-weighted correlation of particle and model), $Y_i$, the re-centring ramp, the inverse FFT and the crop; the
   stack is written with the table (poses, half, `sub_scale`, `score`, defocus, `copy`, class).
7. The job's particle size becomes the region's diameter when re-centred (downstream jobs mask with it).

## In the code

The model in its compact form, as LocalRefine's in-memory subtraction runs it (the job does the same, plus the
models made in the `pad` box, re-centring and new stacks; the in-memory form makes its models in the working box): look
for $g$ from the `per_shell` sums, the noise `sig2`, the shrinkage with `tau2`, and the subtracted `delta = a Mo`.

{{code celeris.subtract.subtract_loaded}}

The map before projection: resampled, weighted by the FSC and cut at the resolution.

{{code celeris.subtract._fsc_weighted}}

Each image's model made in a larger box and cut to the particle box, as the image was cut from its micrograph:

{{code celeris.subtract.model_in_box}}

The carry-back of a revert: the poses moved out of a region frame and to the original box centres, symmetry copies
turned back, the original images' rows and catalog entries reused.

{{code celeris.subtract.run_revert}}

The region's centre and radius, from which the re-centring and the box warnings follow.

{{code celeris.subtract.mask_geometry}}

How a downstream job works in the region's frame: maps rolled by $-c$ before the crop, shifts $t + (A c)_{xy}$.

{{code celeris.subtract.RecentredFrame}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `mask_marks` | keep | What the mask marks: keep (the region to keep; the map outside it is subtracted) or remove (the density to remove; the map inside it is subtracted and the rest of the particle kept). |
| `sym_expand` | C1 | A point group (your choice, never applied unless the user states it): one image per operator, the region at its symmetry positions. C1: none. Not with a SymExpand job as poses (already expanded). |
| `subtract` | on | Off: no subtraction, only expansion, re-centring and re-boxing. |
| `recentre` | on | Centre each new box on the mask's centre at the particle's pose (needed for a smaller box). |
| `box` | 0 | The new box (px, even, at most the particles'); 0 keeps it. Large enough for the region plus its CTF delocalisation. |
| `res_a` | 0 | The map is low-passed to this resolution (Å) before projection; 0: the refinement's resolution. |
| `scale` | particle | particle: per-shell and per-particle scales; shell: the per-shell curve only. |
| `res_lo_a` | 40 | Low end of the band the scales are fitted in (Å); it must be coarser than `res_a`. |
| `pad` | 2 | The box each image's model is made in, as a multiple of the particle box (then cut to it), from 1 to 4; 1: the particle box, where the CTF's spread and the shift wrap round the edge. |
| `revert` | off | Give back the original images of the particles input (a subtracted set or a refinement, classification or selection of one) with the poses input's poses carried back to the original boxes. No image is written; the mask and the other settings are not used. |
| `copies` | best | Revert of symmetry-expanded rows: best (one pose per particle, the best copy turned back by its operator) or all (every copy as a pose of the original image). |
| `dtype` | float16 | Precision of new MRC stacks: float16 (half the disk of float32) or float32. |
| `particle_format` | project | *Particle stacks on disk* of the new stacks: as the project, MRC, compact int8, or compact int8 + zstd. |
| `batch` | 256 | Particles per GPU batch (fewer when memory is short). |
| `gpus` | auto | The GPU: auto (the one with most free memory) or a number. |
| `scratch` | auto | Copy the particle stacks to the scratch disk: auto (when they are on another file system), on, off. |

The mask input is a MaskCreate job made on the refinement's map ([[maskcreate]]). What it marks is set by
`mask_marks`: the region to keep (the default) or the density to remove. Give it a soft edge and room around the
region: with keep, what the mask cuts off the region is subtracted with the rest; with remove, what it takes of the
protein next to a micelle is subtracted with the micelle.

## Measured

On a simulated two-domain particle (480 images, 64-pixel box at 1.5 Å, each cut from a field four times the box,
1.2 - 2.7 µm defocus, the map at 3.6 Å), `mask_marks` remove left 0.13 % of the removed domain's energy in the band
to 3.6 Å (0.02 % of the noise's), and the kept domain's correlation with its noiseless image was 1.000
(tests/test_subtract.py::test_remove_inside_mask). With `pad` 1 1.6 % was left
(tests/test_subtract.py::test_model_box_past_the_edge). A revert gave back the original images bit for bit and the
poses to 2e-7 (matrices) and 0.0001 Å (shifts), also from a refinement in a region's frame; a reconstruction at the
reverted poses differed from the one at the original poses by 2e-5 of its peak
(tests/test_subtract.py::test_revert_gives_back_the_originals and ::test_revert_from_a_region_frame). The values are
those of the record's synthetic section
([record](https://github.com/dzyla/celeris/blob/main/records/data/subtract.json)).

On the CB1–Gi complex in a detergent micelle (EMPIAR-10288, 90,992 particles, 240-pixel box at 1.032 Å, deposited
model PDB 6N4B), removing the micelle (`mask_marks` remove; the mask from the consensus map's density near the
receptor, at least 2 Å from every atom of the deposited model) took 74 - 86 s on one RTX 5090 with the project on a
local NVMe disk, 59 - 71 s of it waiting for the subtracted stack to be written (two timed runs; [record](https://github.com/dzyla/celeris/blob/main/records/data/subtract-time-044.json)),
and left the background statistics of the images unchanged (sd 0.9994 either way). In 2D classes (50 classes) the
micelle was gone and the protein's domains stood out; the classes' own resolution estimates did not improve (median
7.7 Å either way). A 3D refinement from the consensus poses (preset **Membrane or flexible**) of the subtracted
particles reached 3.54 Å against 3.64 Å for the original particles by half-map FSC, but its map-model FSC against the
deposited model (mean 4.5 - 3.6 Å) was the same for the protein (0.659 against 0.658) and lower for the receptor
(0.370 against 0.395): on this set the subtraction did not improve the map. Reverting the subtracted particles and
reconstructing them at the reverted poses gave the consensus reconstruction again (to 1e-5 of its peak, 5e-5 after a
re-centred, re-boxed subtraction), and a refinement of the original particles from the subtracted refinement's
reverted poses reached 3.59 Å, map-model 0.664 for the protein
([record](https://github.com/dzyla/celeris/blob/main/records/data/subtract-044.json)). In a separate timing on one RTX
5090 workstation (compact int8 stacks), Subtract took 20 s and RELION 5.1's relion_particle_subtract 37 s on 8 CPU
worker processes of the same machine in the same sessions
([record](https://github.com/dzyla/celeris/blob/main/records/data/subtract.json)).

## Reading the results

- `scale_median` near the data's level and a narrow `scale_p05_p95`: the map fits the particles. A median at or
  below 0 is a warning: the poses do not belong to these particles.
- `scale_spread_sd` against `scale_estimate_noise_sd`: the real spread of the particles' scales and the noise of one
  estimate. When the noise dominates, the shrinkage puts most particles at the median.
- `shell_scale` (the $g$ curve) in `subtract.png`, with example particles before, the subtracted model, and after.
  After subtraction the region should stand out and the rest should look like noise; a ghost of the rest means poor
  poses or a map that does not match (another class, another conformation). A LocalRefine that subtracts in memory
  reports $g$ at 40 Å, at the middle of the band and at its last shell (`shell_scale_a`).
- `fit_cc_median`: the median correlation of particle and model in the band; per particle it is the table's `score`.
- `mask_marks`, `mask_edge_a` (the mask's soft edge, Å) and `model_box` (the box the models were made in).
- A revert's summary: `reverted`, the particles and rows, `source` (the original images), `subtractions` (the Subtract
  jobs undone), `poses`, `map` (the map that goes with the reverted poses), `frame_centre_a` (a region frame moved
  out of, or none) and `recentring_undone_a_median` (the median change of the shifts).
- `region_outside_box_share`: the share of images whose region reaches past the original box (wrapped round).
  Re-extract with a bigger box if it is more than a few percent.

## Pitfalls

- **A map that does not match.** Subtraction is only as good as the map: where the rest is flexible too, its blurred
  projection is subtracted and the residual stays in the images. Classify or refine the subtracted particles with a
  mask around the region, and look at the region's map, not the whole box.
- **A mask that is too tight.** What the mask cuts off the region is subtracted with the rest. Give the keep mask a
  soft edge and a margin of several Å around the region.
- **A box that is too small.** The CTF spreads a particle's signal beyond its edge (delocalisation, [[ctf]]); a new
  box only just larger than the region loses that signal. The job warns when the region is larger than the new box.
- **The mask's meaning.** A mask of a micelle given with `mask_marks` keep keeps the micelle and subtracts the
  protein. Check the example images in `subtract.png`: the subtracted model should be the part you meant to remove.
- **Poses of other particles.** A scale median at or below 0 means the poses do not belong to these particles (for
  example, a refinement of another extraction).

## References

{{refs bai2015 scheres2016 ilca2015}}

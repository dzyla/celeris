# SubParticles: localized reconstruction of a part of a symmetric particle

## In plain words

A virus shell is built from many copies of the same part, like the patches of a football. If you are interested in one
kind of patch, or if one patch differs from the others, an average over the whole ball hides it.

This step cuts every patch out of every picture and makes a small picture of each. The program can do this because it
knows how each ball was turned. The small pictures can then be sorted and averaged like particles of their own. Each
also gets its own focus, because patches at the front of a large ball are at a different height from those at the
back.

## The problem

*Localized reconstruction* (Ilca et al. 2015) treats one part of a large symmetric particle (a vertex or a capsomer
of an icosahedral virus, a subunit of a Dn complex, a protein bound to some of the copies) as a particle of its own.
Each symmetry copy of the part is cut out of every particle image as a **sub-particle**, with the pose, the position
in the image and the defocus that copy has, and the sub-particles are reconstructed in a small box. The method is
that of Ilca et al. (2015); marker files of their localrec scripts are read as sub-particle centres.

A refinement with point-group symmetry ([[symmetry]]) averages all copies of each part. A feature that breaks the
symmetry (a portal at one of the twelve vertices, a fibre, a ligand bound to some subunits) is smeared over every
copy. A large particle also has a second problem: its parts sit at different heights in the ice, so they are imaged at
different defoci ([[ctf]]), while the whole particle is given one defocus. Both are solved by making each copy of the
part an image of its own: it can be classified in C1 and given its own defocus.

Symmetry expansion ([[symexpand]]) gives the poses of the copies, but every copy is the whole particle image in the
particle's box. Here each copy gets its own small box, centred on the part, with the rest of the particle subtracted
([[subtract]]).

## The idea in simple terms

Picture a photograph of a football, in which every pentagon is a copy of the same part. If the ball's orientation in
the photograph is known, the position of each pentagon in the picture follows, and so does how it is turned. Each
pentagon can then be cut out into a small picture of its own and treated as a separate object. The pentagons nearer
the camera were also a little more in focus than those at the back; knowing their height, each small picture gets its
own focus. Cutting out the neighbours is not enough on its own, because in a projection they overlap the part along
the beam, so their known appearance is subtracted first.

The picture leaves out the noise: each sub-particle is as noisy as the particle image it comes from, and a part that
breaks the symmetry is found by 3D classification of many sub-particles, not by looking at one.

## The model

Let $v$ be the vector from the map's centre to the part (Å, map frame), $S_k$ the operators of the point group the
particle was refined in, and $A$, $t$ a particle's orientation and shift (image $= A$ map, [[projection]]). Copy $k$
of the part lies at

$$p_k = A\, S_k\, v$$

in the particle's frame. Its centre in the image and its height along the beam are

$$c_k = (p_k)_{xy} + t \qquad h_k = (p_k)_z$$

and its orientation, with $R_v$ the rotation that turns $v$ onto the $z$ axis (so that a local n-fold axis along $v$
is the sub-particle's own $z$ axis; `align_z`), is

$$A_k = A\, S_k\, R_v^T$$

so that $A_k$ applied to $(0, 0, |v|)$ gives $p_k$. With `align_z` off, $A_k = A\, S_k$: the sub-particle keeps the
map's frame. Each sub-particle's defocus is the particle's plus its height:

$$\Delta f_k = \Delta f + s\, h_k$$

with the sign $s = +1$ (`height_sign`): a part with positive height $h_k = (A S_k v)_z$ (image = $A$ @ map, the
RELION convention) gets more underfocus, that is, it lies further from the electron source. The sign was measured,
not assumed (worked example below). A map of the wrong hand reverses every height, so comparing $s = +1$ with
$s = -1$ also tests the hand.

Copies that put $v$ at the same place (a part on an n-fold symmetry axis, $S_k v = S_j v$ within 1 Å) are one
sub-particle per position (`unique`): an icosahedral vertex gives 12 sub-particles per particle, not 60. They differ by
a turn about $v$, and each sub-particle takes a random one of those n copies (`random_copy`). Poses that a refinement
kept in one asymmetric unit, as RELION writes them, then still cover every viewing direction of the part; always
taking the first copy would cover only part of them.

The rest of the particle is subtracted with the scale model of [[subtract]]: the map's projection at the particle's
pose, with the CTF, scaled to the data shell by shell and particle by particle (a per-particle scale shrunk toward the
median by its noise, fitted from 40 Å to the subtraction's resolution), minus the part inside a sphere of the
sub-particle's diameter about $v$ (or inside the part's mask). The map is each particle's own half map when the map
job has half maps (else the one map), times its solvent mask, and low-passed with a raised-cosine edge at
`subtract_res_a`; unlike Subtract it is not weighted by the FSC. What is left in each window is the part alone, plus
noise.

## A worked example

EMPIAR-10455 (human adenovirus type 26; 1,200-pixel box at 1.31 Å per pixel, RELION poses imported in I1, EMD-8471 as
the map), one hexon as the part, 3,000 particles: 180,000 sub-particles in a 192-pixel box, subtracted. The corrected
masked FSC of the localized reconstruction crosses 0.143 at 4.19 Å with the height correction at $s = +1$, at 4.41 Å
without it and at 5.03 Å with $s = -1$ ([record](https://github.com/dzyla/celeris/blob/main/records/data/subparticles-m3h-044.jsonl)). The hexons lie up to about 450 Å above and below the particle's centre, so
their defocus differs from the particle's by up to about 0.045 µm, enough to matter at 4 Å. In this box the neighbouring hexons
are consistent density too, so the subtraction matters mainly for classification and for parts whose surroundings
differ between copies.

With all 8,636 particles of the entry that downloaded (518,160 sub-particles, 60 per particle), the localized
reconstruction reached 3.87 Å and a C1 refinement of the sub-particles 3.35 Å ([record](https://github.com/dzyla/celeris/blob/main/records/data/subparticles-m3-044.jsonl)). Against the deposited hexon trimer
(PDB 5TX1, chains A-C, the trimer the marker points at), placed by the sub-particle geometry alone, the map-model FSC
crosses 0.5 at 3.86 Å for the localized reconstruction (mean 0.83 at 6-4.5 Å, 0.60 at 4.5-3.6 Å) and at 3.56 Å for
the refinement (0.84 and 0.70; [record](https://github.com/dzyla/celeris/blob/main/records/data/subparticles-m3d-044.jsonl)).

## The algorithm

1. Read the refinement's poses, matched to the particle images by uid (duplicates left out), and optionally take a
   random subset of particles (`max_particles`). Their half sets are kept: every sub-particle of a particle is in that
   particle's half, or the FSC would be inflated ([[fsc]]).
2. Read the centres (`vectors`): picked on the map, typed in Å, the centre of the mask input, or a Chimera marker file.
   A centre within `snap_deg` of a symmetry axis is moved onto it.
3. For every particle, centre and operator: pose $A_k$, centre $c_k$, height $h_k$, angle between $p_k$ and the beam.
   Drop sub-particles by that angle, by overlap with another sub-particle of the same particle in projection, and
   when their box leaves the micrograph (or the particle box).
4. Fit the subtraction's scales on the particles of randomly chosen whole micrographs (100 to 600 particles, fewer for
   large boxes): the per-shell scale of the map to the data, the noise per shell, the spread of the per-particle
   scales.
5. Micrograph by micrograph: the particle images (normalised on their own background), the model of the whole
   particle and of the part, each sub-particle's window cut at an integer pixel position (the remaining sub-pixel
   shift goes into its pose), the rest subtracted; written with the pose, the half set and the defocus $\Delta f_k$.
6. Reconstruct the sub-particles at their poses as Reconstruct does ([[reconstruct]]): each image inserted once into
   its half, the halves solved, the automatic solvent mask, the FSC set, sharpening; the half-set record follows the
   refinement's split at fixed poses.

## In the code

The geometry: every sub-particle's pose, centre, height and angle to the beam.

{{code celeris.subparticles.geometry}}

The part's direction: a symmetry axis close to a picked point.

{{code celeris.subparticles.snap_vector}}

The localized reconstruction and its half-set record.

{{code celeris.subparticles.reconstruct_sub}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `vectors` | empty | The centres of the part, separated by ";": "x, y, z" in Å (picked on the map in the form), "mask" (the centre of the mask input), or a Chimera marker file .cmm (last marker minus the first, from the map centre, as localrec writes them). |
| `origin` | corner | Typed "x, y, z" are measured from the map's corner (as the picker and ChimeraX at origin 0) or from the box centre. |
| `group` | empty | The point group the poses were refined in, whose copies are cut out; empty: the poses job's own symmetry. |
| `snap_deg` | 5 | A centre within this angle of a symmetry axis is moved onto it (a vertex picked by hand); 0: as given. |
| `unique` | on | Copies that put the centre at the same place (on a symmetry axis) are one sub-particle. |
| `random_copy` | on | Each such sub-particle takes a random one of its equivalent copies, so the views cover every direction. |
| `align_z` | on | The part's direction is the sub-particle's z axis: a local n-fold axis can then be imposed as Cn. |
| `diameter_a` | 0 | The part's diameter (Å): its mask, the region kept by the subtraction and the automatic box; 0: the mask input's size, else a quarter of the particle. |
| `box` | 0 | The sub-particle box (px at the particles' pixel size, even); 0: 1.5 × `diameter_a`, moved to the nearest even size of the form $2^a 3^b 5^c$ (fast Fourier transforms). |
| `source` | auto | micrographs (cut again from them, no wrap-around near the particle's edge), particles (from the particle images, for imported stacks), auto (the micrographs when their files are in the project and no optics are applied to the particle images as they are read, as after a CtfRefine; else the particle images). |
| `subtract` | on | Remove the rest of the particle (the map's projection outside the part). |
| `subtract_res_a` | 0 | The map is low-passed to this resolution (Å) for the subtraction; 0: the map job's resolution, at least 2.5 pixels and 4 Å. For a large particle whose map does not fit in GPU memory at that resolution, a coarser one is used and logged. |
| `height_defocus` | on | Correct each sub-particle's defocus by its height along the beam. |
| `height_sign` | 1 | The sign $s$ of that correction (measured: worked example). |
| `min_angle_deg` | 0 | Keep sub-particles whose direction makes at least this angle with the beam (0: seen along $v$, at the top or bottom of the particle; 90: at its side). |
| `max_angle_deg` | 90 | ... and at most this angle. |
| `overlap_a` | 0 | Drop sub-particles whose projected centre is closer than this (Å) to another of the same particle; 0: keep all. |
| `inside` | on | Drop sub-particles whose box leaves the micrograph (with `source` particles: the particle box). |
| `max_particles` | 0 | Use only this many particles, a random subset; 0: all. |
| `reconstruct` | on | Reconstruct the sub-particles at their poses: map, half maps, mask and FSC. |
| `local_sym` | C1 | The point group imposed on that reconstruction (about the sub-particle's z axis with `align_z`). |
| `max_res_a` | 0 | The finest resolution loaded for the reconstruction (Å); 0: Nyquist. |
| `sharpen` | on | Sharpen the reconstruction as a refinement does ([[sharpen]]). |
| `local_res` | off | Also compute its local resolution. |
| `mtf` | empty | The detector MTF for the sharpening (RELION .star, auto, ideal). |
| `mtf_apix` | 0 | The pixel size the MTF refers to (Å); 0: the map's. |
| `seed` | 0 | Seed of the particle subset and of the half split of poses without halves. |
| `dtype` | float16 | Precision of new MRC stacks. |
| `particle_format` | project | How the sub-particle stacks are written: as the project, MRC, compact int8, or compact int8 + zstd. |
| `batch` | 128 | Sub-particles per GPU batch. |
| `gpus` | auto | The GPU: auto (the one with most free memory) or a number. |
| `scratch` | auto | Copy the particle stacks to the scratch disk: auto, on, off. |

## Reading the results

- `rows` against `particles`: sub-particles per particle (12 for a vertex, 60 for a general point in I, fewer after
  the filters; `dropped` says why).
- `subparticles.png`: example sub-particles before and after the subtraction, and every sub-particle's angle to the
  beam against its height. The heights span about the particle's diameter: that is the defocus spread the correction
  removes.
- `scale_median` and `fit_cc_median`: how well the map's projections fit the particles. A scale near 0 means a wrong
  map or frame.
- The localized reconstruction's resolution is a corrected masked FSC in the sub-particle box. Compare runs on the
  same particles: with and without the height correction, and with the other sign.
- Next: 3D classification in C1 to find copies that differ ([[class3d]]), a 3D refinement of the sub-particles from
  their poses (each half set from its own half map), or a local refinement with a mask on the part ([[localrefine]]).

## Pitfalls

- **Which tool**: [[symmetry-relaxation]] compares localized reconstruction with symmetry relaxation and with
  expansion and local refinement.
- **A centre off the symmetry axis.** A vertex picked by hand a few degrees off its five-fold axis gives 60
  sub-particles per particle instead of 12, five of them nearly on top of each other; `snap_deg` moves such a centre
  onto the axis. Check `rows` against the number expected.
- **The wrong hand or sign.** A map of the wrong hand reverses every height; if $s = -1$ gives a finer resolution
  than $s = +1$, check the hand of the map.
- **Too many sub-particles.** A general position in I gives 60 per particle; use `max_particles` for a first look.
- **A box that cuts the part.** Each window must hold the part and its CTF delocalisation; the automatic box is
  1.5 times the diameter.

## References

{{refs ilca2015 scheres2012b scheres_chen2012 chen2013}}

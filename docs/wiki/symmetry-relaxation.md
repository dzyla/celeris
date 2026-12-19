# Breaking symmetry: relaxation, expansion and localized reconstruction

## In plain words

Many proteins are built from identical parts, and averaging the parts gives a clearer map. But what if they are only
almost identical? A bicycle wheel looks the same after turning it by one spoke, except for the valve. Average over the
spokes, and you see a faint valve at every one of them.

This page describes three ways to find the valve. You can let each picture turn to the position in which its valve
fits best. You can look at one spoke at a time. Or you can cut every spoke out and treat it as a particle of its own.
The page helps you choose between them.

## The problem

Imposing a point group on a refinement averages every symmetry copy of the particle ([[symmetry]]). That is right
when the copies are identical, and it multiplies the data by the order of the group. Many assemblies are only nearly
symmetric: one subunit of a ring differs, a ligand binds to some sites and not others, a portal or a tail replaces
one vertex of an icosahedral shell, a subunit moves relative to the rest. The symmetric map then shows the odd part
smeared over every copy at a fraction of its density, and each particle's pose is known only up to the group. This
page explains three ways to treat such particles, and which one to use: relaxing the symmetry inside a refinement,
expanding the poses and refining one subunit locally, and cutting the parts out as sub-particles of their own.

## The idea in simple terms

A wheel with four identical spokes and a valve on one of them, photographed many times: a refinement that assumes
four-fold symmetry stacks every photograph four ways and shows a quarter-valve on every spoke. To see the valve, each
photograph has to be turned to the one of its four positions that puts the valve where it really is.

- **Relaxation** does this inside the refinement: it first refines with the symmetry, then keeps refining without it
  while letting each particle jump to whichever of its symmetry-related poses fits its own image best. Where the valve
  is visible in the data, the particles agree on its position and the map shows it at full density.
- **Expansion and local refinement** answer a different question: how one spoke looks when it bends a little
  differently in every wheel. Each photograph is used once per spoke, turned so that this spoke is in front, and only
  the region of the front spoke is refined.
- **Localized reconstruction** cuts each spoke out of every photograph as a small picture of its own, so that the
  spokes can be sorted or refined like particles.

The picture leaves out the noise, which decides how well each particle can tell its copies apart; the sections
below give the measured numbers.

## The model

A point group $G$ holds the rotations $S$ with $V(S r) = V(r)$. A pose $A$ and the poses $A S$ project the symmetric
map identically, so a refinement with $G$ knows each particle's orientation only up to these $|G|$ copies. Relaxing to a
subgroup $H$ of $G$ (C1 for none) keeps the symmetry of $H$ in the map; the poses $A S$ and $A S h$ ($h$ in $H$) then
still give the same projection, so the distinct copies are the left cosets $S H$, and there are

$$k = |G| / |H|$$

of them: 4 for D2 to C1, 2 for D2 to C2, 6 for O to C4, 12 for I to C5, 60 for I to C1. Each relaxed iteration
searches the local neighbourhood of every particle's pose at one representative $S$ of each coset, so it costs about
$k$ times a symmetric iteration's search. Figure 1 shows the cosets on the sphere of view directions.

{{figure symrelax-cosets "The copies a relaxed refinement searches, on the sphere of view directions cut into the $\vert G \vert$ regions of the group (as in [[symmetry]]). Blue: the regions of the kept subgroup H (one coset); orange: the regions of one other coset. Each coset is one copy of every pose searched. D2 relaxed to C2: 2 copies; O to C4: 6; I to C5: 12, with the 5-fold nearest z turned onto z first."}}

Relaxing to a subgroup $C_n$ of a group with several $n$-fold axes (I, O, T; D2 to C2) has a trap: from a symmetric
start, the part that breaks the symmetry can settle at an $n$-fold other than the one kept, where the $C_n$ of the kept
axis smears it. Refine3D therefore relaxes to C1 first, for `relax_iters` / 2 iterations (at least 3), searching all
$|G|$ copies; it then keeps the $n$-fold whose own $C_n$ average retains most of the map's asymmetric part (the map
minus its $G$ average), turns that axis onto $z$, and relaxes to $C_n$ for the remaining iterations. When no axis
carries clearly more than the others (less than 1.3 times the median axis' share) the job warns. On a simulated
icosahedral shell with a portal at one vertex (4,000 particles, 4 Å per pixel, starts at random I copies), relaxing
straight to C5 put 25 - 37 % of the particles at the right vertex (5 runs); with the C1 stage first, 7 of 8 runs put
99.7 - 99.9 % there and the 8th, 15 %, warned (score 1.24).
On real particles of a capsid with no vertex singled out in the data (EMPIAR-10455, human adenovirus type 26, 8,636
particles, RELION's I1 poses, box 398 at 3.95 Å per pixel, 4 iterations to 8 Å, RTX A5000), the I1 refinement alone
took 640 s and relaxed to C5 (`relax_iters` 6: 3 iterations in C1 over 60 copies, 3 in C5 over 12) 1,537 s, of which
854 s were the relaxed iterations; the job warned that no axis stood out (score 1.00).

The subgroup must exist in the map's frame. In RELION's frames the $n$-fold of $C_n$ and $D_n$, the 3-fold of T, a
4-fold of O, the 2-folds of I1 and I2 and the 5-fold of I3 and I4 lie on $z$. For a $C_n$ whose axis is elsewhere
(the 5-fold of I or I1, the 3-fold of O or I), Refine3D picks the group's $n$-fold nearest $z$, turns the half maps
by the rotation $R$ that puts it on $z$ and the poses from $A$ to $A R^T$, and relaxes in that frame; the relaxed map
is then in the $C_n$ frame, and the job's summary records the axis and $R$.

Each half set breaks the symmetry on its own, and the copy it settles in is arbitrary. Halves in different copies
would average two placements of the odd part. After every relaxed iteration half 2 is therefore turned into half 1's
frame by the copy under which the two agree best, compared only on the shells coarser than the resolution their
common start was low-passed to (`res_start`): information the halves already shared. Whether the halves found the
same asymmetry is measured afterwards from their asymmetric parts, each half map minus its average over the copies:
their correlation in the same copy less their correlation through the other copies (half 2's part turned by each
other copy). What the averaging's resampling leaves alike in both halves correlates both ways and cancels; an
asymmetry both halves placed in the same copy correlates only in it. The difference is near 0 for a particle without
the asymmetry and well above 0 when the halves found it.

## A worked example

{{figure symrelax-pseudo-c4 "A particle with a protein bound to one of its four subunits, seen from the top. Left: the particle, which a relaxed refinement reconstructs when every particle takes the copy that puts the bound protein in its place. Right: its C4 average, which a refinement with C4 imposed makes. Numbers: the bound protein's density at each of the four binding sites over that at its own site: 1.00 at one site and 0.00 at the others before averaging, 0.25 at every site after."}}

Particles simulated from HCN1 (PDB 5U6O, C4, docked) with one subunit's C-terminal domain deleted (16,000 particles,
2.08 Å per pixel, defocus 0.8 - 2.5 µm; the start poses the truth, each turned by a random C4 copy and by 1.5°, as a C4
refinement leaves them) give these results (RTX A5000):

| Refinement | Poses in the right copy | Density at the deleted domain | Map-model FSC 12 - 8 Å | Time |
|---|---|---|---|---|
| C4 | 0.26 | 1.00 | 0.989 | 43 s |
| C4, then relaxed to C1 (6 iterations) | 1.00 | 0.13 | 0.997 | 95 s |
| RELION 4, `--sym C1 --relax_sym C4`, the same particles and start | 1.00 | 0.13 | 0.979 | 706 s on two GPUs |
| cryoSPARC 4, Homogeneous Refinement C4 with symmetry relaxation (marginalization, 6 final iterations) | 0.89 | 0.23 | 0.993 | 117 s (another GPU) |
| ... relaxation by maximization | 0.82 | 0.29 | 0.992 | 111 s |

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

The density at the deleted domain is relative to the same domain in the other subunits: 1.00 in a C4 map, where every
site is alike. The map-model FSC is against the truncated model in its mask.

## When to use which

**Relaxation** (Refine3D `sym_relax`): the particle is symmetric apart from a part that breaks the symmetry, and the
part is large enough to be seen in single images: a pseudo-symmetric assembly of related subunits, a symmetry mismatch
such as a unique vertex or a portal, a ligand or a binding partner on some sites only. The relaxed map has $|G| / |H|$
times fewer copies averaged than the symmetric one, so it is noisier everywhere the symmetry did hold; keep the
symmetric map for those parts. A particle that is truly symmetric gains nothing: on beta-galactosidase (EMPIAR-10204,
D2, 4,452 particles, 1.24 Å per pixel) the relaxed map scored 0.295 in map-model FSC against PDB 6CVM (3.5 - 2.8 Å) against 0.283 for a plain C1 refinement
from the same poses and 0.528 with D2 imposed, and the halves' asymmetric parts correlated 0.001; the job warns when
that correlation is below 0.1.

**Relaxed classification** (Class3D `relax_sym`, [[class3d]]): the asymmetric state is present in some particles
only (one partner bound, one subunit changed) and the poses put it at an arbitrary copy, as a refinement with the
symmetry imposed or a C1 refinement that cannot tell the copies apart leaves them. Each particle is compared with
every class at each of its symmetry-related poses, and the copy is marginalised: the class's likelihood is the mean of
its copies' likelihoods, each copy equally likely before the data. The class maps are reconstructed in C1, each
particle at its most likely copy of its class. The result is one class per particle (which state the particle is in),
where expansion and focused classification give one class per copy (which subunits are in which state). On simulated
beta-galactosidase particles (D2, 50,000 particles at the poses of a C1 refinement, an asymmetric state, focus mask and
subtraction, three seeds) it raised the adjusted Rand index of every case over the plain focused classification, for
example from 0.64 to 0.75 with 10 % of a subunit absent; [[class3d]] gives every case. Its half-set check is not run,
because each half set can place a state at another copy. HeteroRefine's focused mode takes `relax_sym` too: each
local search also covers every copy of the pose, so a class can move a particle to another copy.

**Expansion and local refinement** ([[symexpand]], then [[localrefine]] with a mask of one subunit and `sym` C1): one
subunit moves relative to the rest, so that a consensus pose cannot fit it in every particle. On rigid particles it
does not beat the symmetric consensus. One subunit of each of four assemblies, map-model FSC in that subunit's model
mask (RTX A5000):

| Assembly | Consensus with the group | Expansion reconstructed at the consensus poses | LocalRefine, priors 1° / 1 Å | LocalRefine, priors 0.5° / 0.5 Å (the default for expanded copies) |
|---|---|---|---|---|
| HCN1 (EMPIAR-10081, C4), 39,352 particles, PDB 5U6O, 4.5 - 3.6 Å | 0.577 | 0.572 | 0.511 | 0.555 |
| beta-galactosidase (EMPIAR-10204, D2), 4,452 particles, PDB 6CVM, 3.5 - 2.8 Å | 0.533 | 0.524 | 0.502 | 0.523 |
| T20S proteasome (EMPIAR-10025, D7), 10,113 particles, PDB 6BDF, one α / β pair, 3.5 - 3.0 Å | 0.647 | 0.634 | 0.580 | 0.629 |
| INX-6 (EMPIAR-10291, C8), 100,639 particles, PDB 6KFH, 4.5 - 3.6 Å | 0.675 | 0.669 | 0.628 | 0.672 |

Re-aligning each copy on one subunit's signal moves the poses of a rigid subunit away from the consensus, which was
aligned on the whole particle; the tighter priors keep them near it, at the level of the fixed-pose reconstruction.
RELION 4 behaves the same way: its masked local refinement of the expanded beta-galactosidase scored 0.317 (`--sigma_ang 1`,
HEALPix order 4) and 0.404 (`--sigma_ang 0.5`, order 5), of the expanded HCN1 0.537, of the expanded T20S 0.272, while the expanded beta-galactosidase
particles reconstructed at their input poses scored 0.521. cryoSPARC 4's local refinement of the expanded copies (fulcrum
at the mask centre) scored 0.427 for beta-galactosidase and 0.325 for HCN1 on its defaults, 0.516 and 0.551 with its
alignment prior (3°, 2 Å).

**Expansion and focused classification** (the workflow *Symmetry expansion and focused classification*): some
copies of the subunit are poor or different - a bound protein missing, a domain disordered - and should not go
into its map. The copies of one subunit are refined locally, classified in the subunit's mask without alignment
([[class3d]]), and the copies of the good classes are refined again, from the symmetric refinement's poses, with the
High resolution preset. The map then comes from fewer copies than particles times the group's order. A known
answer: HCN1 (EMPIAR-10081, 39,352 particles, C4) with the cyclic-nucleotide-binding domain of subunit A (residues
470 - 586, PDB 5U6O) removed from a random 30 % of the 157,392 copies (its projection subtracted from each image, with
the particle's CTF and shift). Map-model FSC in that domain (6 - 4.5 Å) and its density relative to the rest of the
chain (1.10 - 1.16 without the damage):

| Refinement | Domain map-model FSC | Domain density |
|---|---|---|
| C4 refinement | 0.641 | 0.78 |
| Local refinement of every copy, High resolution | 0.674 | 0.89 |
| Local refinement of the copies of the classes with the domain, High resolution (version 0.4.1) | 0.706 | 1.14 |

Classified in the subunit's mask into four classes (version 0.4.1), the 157,376 locally refined copies of this set
give one class of 40,573
copies, 76 % of them damaged and 65 % of all damaged copies, whose map lacks the domain (density -0.09 of the rest of
the chain, 0.98 - 1.22 in the other three classes); the undamaged copies give four classes that all hold the domain
(1.04 - 1.15) and whose differences the half sets do not reproduce. The classes' resolutions here lie within 0.1 Å of each other (4.11 - 4.21 Å), so the class to leave out is chosen on the class maps (the domain's density), not on the classes'
resolutions. Without that class (116,803 copies, 14 % of them damaged), the local refinement with the High resolution
preset gives the domain a map-model FSC (6 - 4.5 Å) of 0.706 and a density of 1.14, against 0.674 and 0.89 for every
copy; over the whole subunit its half-map FSC (4.5 - 3.6 Å) is 0.475, against 0.507 for every copy.

The workflow runs one round of classification. A local refinement started from another one's poses keeps the first one's
priors (`prior_centre` origin in [[localrefine]]): with the priors about each job's own input, local refinements of all
157,392 copies run four times in a row wandered a little further every time (the subunit's half-map FSC 4.5 - 3.6 Å
0.480, 0.462, 0.444, 0.430; 0.480 every time about the origin). Over the whole subunit of undamaged HCN1 the gain is
the local refinement with the High resolution preset (half-map FSC in the subunit 0.512 for the C4 refinement, 0.543
for every copy).

**One partner per particle near the axis** (a ligand or a bound protein at one of the $n$ sites): classify the
particles in a mask over all $n$ sites with $n$ classes ([[class3d]]); each class then holds the
partner at one site, and the classes turned onto one site (each class's poses times the operator that moves its site
there) make one map. The turn is Reconstruct's `align_classes` (the group), which chooses each class's operator on the
class maps to 10 Å, each half set from its own half maps (so the half-map FSC past 10 Å is not shaped by the choice).
Next offers it after a focused C1 classification of a symmetric refinement's particles, and offers the particles'
classification over all sites when the copies' classes drain into one. For symmetry copies Class3D holds the class
priors equal (`class_priors`). The symmetry copies can also be classified in one site's mask: the class with the partner at that site is then
already in that site's frame, and a copy class can hold several copies of one particle. TRPV5 with one calmodulin per
tetramer (EMPIAR-10256, 65,922 particles at the authors' poses, which smear calmodulin
over the four sites; PDB 6O20) is such a case: the calmodulin's map-model FSC (6 - 4.5 Å) is 0.476 at the deposited
poses and 0.551 with C4 imposed, and symmetry relaxation does not find calmodulin (about 5 % of the mass). Classified in
a mask over the four sites (four classes, version 0.4.1), the particles fall into classes of 11 - 41 % that each hold
calmodulin at a different site (0.82 - 1.08 of the channel's density there, 0.23 - 0.51 at the others); turned onto one
site by `align_classes` (both half sets chose the same operators), they give calmodulin at 0.91 of the channel's density
at that site and 0.38 - 0.41 at the others, a calmodulin map-model FSC (6 - 4.5 Å) of 0.742 and 3.39 Å. The symmetry
copies classified in one site's mask with equal class priors give one class of 27 % of the copies with calmodulin at
0.96 of the channel's density at the masked site and 0.43 - 0.45 at the others; 12,047 particles have two of their
copies in that class, which a classification of whole particles into one site each cannot express. cryoSPARC 5.0.6's
3D classification of the copies (four classes, 4 Å target) gives one class of 26 % of the copies with calmodulin at 0.92
of the channel's density at the masked site; its classification of the particles over the four sites gives calmodulin
at 0.91 - 0.92 of the channel's density at each class's own site and 0.35 - 0.39 at the others. With the classes'
populations as priors, the copies' classification gives a small class (3.6 % of the copies) holding calmodulin beside
one of 96 %. On simulated particles of the same model at higher signal (30,000 particles), the particle classification
is pure and the best class of the copies holds 99.4 % true copies at full recall (four classes).

**Localized reconstruction** ([[subparticles]]): the part sits at symmetry-related sites and has a symmetry or a
variability of its own: the capsomers or a vertex of a virus, the spikes of an envelope. The sub-particles are
particles of their own in a small box, so they can be classified and refined with their local symmetry.

**Helical sub-symmetry** (Refine3D `helical_relax_k`): a helix whose subunits alternate along it (two conformations
in turn, a seam, a register of a lattice) has the screw of every $k$-th subunit only, (k rise, k twist). A refinement
with the full screw averages the alternation away (Figure 3); relaxed to the $k$-multiple, each segment is placed at
whichever of its $k$ registers (the screw moves by 0 to $k - 1$ subunits) fits it. The segments of one filament are
tied: their spacing along the filament fixes how their registers follow each other, so a filament takes one
register pattern (`helical_relax_vote` filament), and each segment is scored against maps made without its
filament's share of the data (`relax_folds`), which keeps a segment's own noise from holding it in its first
register. Each half set keeps its own fitted screw through the relaxed iterations (never the mean of the two), and
half 2 is moved to half 1's register on the shells coarser than `res_start`.

{{figure symrelax-helical-k2 "A helix whose every second subunit carries an extra feature, seen from the side (a projection across the axis), with its full screw imposed (rise 6 Å, twist 40°: the feature at half its density on every subunit) and with the screw of every second subunit (rise 12 Å, twist 80°: the alternation kept); celeris.helical.symmetrize_helical."}}

Simulated segments (800 on 40 filaments, rise 22 Å, twist 60°, every second subunit with an extra blob, 4 Å per
pixel), relaxed to $k = 2$ from the full-screw refinement; alternation kept is the difference of the extra blob's
density on even and odd subunits over their sum (1 in the truth, 0.01 in the full-screw map):

| Extra blob amplitude, image noise | Filament vote | Per segment | Filament vote, no held-out scoring |
|---|---|---|---|
| 2.5, 0.8 | 0.989 | 0.990 | 0.983 |
| 2.5, 1.2 | 0.986 | 0.956 | 0.755 |
| 1.0, 1.2 | 0.28 | 0.12 | 0.24 |

A feature too weak to be seen in single segments does not grow from the symmetric start: the last row. A helical
3D classification with the full screw is then the tool ([[class3d]]).

## The algorithm

Refine3D with `sym` set and `sym_relax` on:

1. Refine with `sym` imposed for `n_iter` iterations, as without relaxation.
2. Find the copies: one operator of `sym` per coset of `relax_to`. For a $C_n$ of a group with several $n$-fold
   axes, first relax to C1 for `relax_iters` / 2 iterations and keep the $n$-fold that holds the asymmetric part;
   when the kept axis is not on $z$, turn the half maps (each copy alike) and the poses so that it is.
3. For `relax_iters` iterations, starting from the symmetric half maps: search every particle's local neighbourhood
   at each copy of its pose, reconstruct with `relax_to` only, and turn half 2 into half 1's frame by the copy under
   which they agree best on the shells coarser than `res_start`.
4. Measure the halves' agreement on their asymmetric parts and write the relaxed maps, poses and the record.

## In the code

The copies, one per coset:

{{code celeris.jobs_refine3d.relax_copies}}

The frame for a kept axis off $z$:

{{code celeris.jobs_refine3d.relax_frame}}

The halves' agreement on what breaks the symmetry:

{{code celeris.abinitio.asymmetric_agreement}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `sym` (Refine3D) | C1 | The group the particle nearly has; refined with it first. |
| `sym_relax` (Refine3D) | off | Relax `sym` after the symmetric refinement, in the same job. |
| `relax_iters` (Refine3D) | 6 | Relaxed iterations. On a simulated pseudo-C4 particle (2,400 particles) 3 left 63 % of the poses in the right copy and 6 put 84 - 100 % there (five runs). |
| `helical_relax_k`, `helical_relax_vote` (Refine3D) | 0, filament | Relax a helix to the screw of every $k$-th subunit after the helical refinement; one register pattern per filament, or per segment. |
| `relax_folds` (Refine3D) | -1 (auto) | Choose copies (registers) against maps without the particle's share of the data: 4 folds for helical relaxation, off for point groups (no gain measured there). |
| `relax_to` (Refine3D) | C1 | The subgroup kept in the relaxed maps: C1, or a $C_n$ / $D_n$ of `sym` (e.g. C5 of I for a unique vertex). |
| `relax_sym` (Class3D) | (none) | Classify with each particle's copy marginalised; class maps in C1 (`sym` C1), one class per particle ([[class3d]]). Not with `sym_expand` or symmetry copies as input. |
| `relax_sym` (HeteroRefine) | (none) | Every local search also covers each symmetry copy of the pose (focused multi-model refinement, [[class3d]]); the search costs the group's order times as much. |
| `sym` (SymExpand) | (none) | The group the poses are expanded by ([[symexpand]]). |
| `align_classes` (Reconstruct) | (none) | The group whose operators turn each class's poses onto the largest class's map (a partner at one of the sites, classified over all of them) before one map is made. |
| `vectors`, `group`, `local_sym` (SubParticles) | | The parts cut out, the group they are copies under, the symmetry imposed on their map ([[subparticles]]). |

## Reading the results

- The summary's `sym_relax` record: the group relaxed from and to, the number of copies, the resolution of the
  symmetric refinement before the relaxation, the time of the relaxed iterations, the frame (`axis`, `rotation`) when
  the maps were turned, and `asymmetry`: the halves' asymmetric parts correlated over all shells (`r`) and over the
  shells finer than the registration compared (`r_finer`).
- `r` near 0, with the warning (below 0.1): the halves share no asymmetry and the particle looks symmetric at this
  resolution; use the symmetric refinement. Measured: beta-galactosidase (EMPIAR-10204, D2 to C1) 0.001; TMV (EMPIAR-13339, 13,186
  segments, a helix whose subunits are all alike) relaxed to every second subunit 0.06: 0.45 in register and 0.40 one
  subunit apart, the resampling both halves share.
  `r` well above 0 (1.16 on the pseudo-C4 simulation, 1.18 on the alternating helix): the halves broke the symmetry
  the same way.
- Helical relaxation's record (`helical_relax`): both screws, the registers' last moves (`moved`, and `overruled` by
  the filament vote) and the same `asymmetry` with the control one subunit apart. On that TMV set the 6 relaxed iterations took
  24 s, against 72 s for the 4-iteration helical refinement before them (RTX A5000); both maps 3.70 Å.
- `independent` false: the refinement stopped at or above the resolution the halves were registered on, so every
  shell measured is one on which half 2 was turned to the copy agreeing best, and `r` cannot show that the halves
  found the asymmetry on their own. On the adenovirus run above (registered on and refined to 8 Å) `r` read 0.96
  with that note; refine finer than the registration resolution to measure it.
- The relaxed map's resolution is lower than the symmetric map's (fewer copies averaged): on the pseudo-C4 simulation
  4.82 Å against 4.44 Å.

## Pitfalls

- **Too few relaxed iterations**: the odd part grows over the iterations, from a symmetric start in which it is
  smeared over every copy. Three iterations left a third of the simulated particles in a wrong copy.
- **A part too small to see in single images**: relaxation then has nothing to decide by, the copies stay random and
  `r` stays near 0. Classify the copies with a mask instead ([[class3d]], `sym_expand`), where a small difference adds
  up over many particles.
- **Expanding a rigid particle**: a local refinement of one subunit of a rigid symmetric particle scores below the
  consensus it started from (table above). Use it when the subunit moves.
- **The cost**: each relaxed iteration searches $|G| / |H|$ copies of every pose: 2.2 - 2.7 times the job's time with C4 (the HCN1
  simulation; HCN1, EMPIAR-10081), 5 times with D7 (T20S, EMPIAR-10025; 14 copies).

## References

{{refs scheres2016 ilca2015}}

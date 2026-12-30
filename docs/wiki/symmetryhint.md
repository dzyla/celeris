# Suggest symmetry: which point group a map supports

## In plain words

Many proteins are built from several identical parts, for example in a ring of seven. If the program knows this, it
can average the parts and the map becomes clearer. If it is told something wrong, the map gets blurred.

This step helps you find out. It turns your map and checks whether it looks the same afterwards. A round blob looks
the same after any turn, so the match is also compared with turns that should not fit. You get a ranked list with the
evidence. It gives a suggestion the user may confirm; symmetry is never applied unless the user states it, and no other step uses the
suggestion by itself.

## The problem

*Suggest symmetry* ranks the point groups a map may have (Cn for n up to 20, Dn for the most likely n, the tetrahedral group T, the
octahedral group O and the icosahedral group I) by how well the map matches its own copy turned by each rotation of
the group, and shows that evidence. It only suggests: the symmetry used in a refinement is the user's statement
([[symmetry]]), and no job takes a group from this one.

Imposing a point group in a refinement averages the copies of the asymmetric unit, which raises the resolution when
the particle has that symmetry and blurs the map when it does not. The group is usually known from the biochemistry,
but not always: a new complex can be a dimer or a tetramer, a ring can hold seven or eight subunits, and a map
refined without symmetry shows the answer only to an eye that looks along the right axis. The question is which
groups the density of a C1 map supports, and how strongly.

## The idea in simple terms

Turn the map about an axis and lay the turned copy over the original. If the map has an n-fold axis there, the copy
matches the original after a turn by 360°/n, and after every multiple of it. A blob that is nearly round about the
axis matches itself after any turn, so a high match alone proves little. The comparison is therefore made twice: at
the group's angles, and at a control angle that belongs to no group. A symmetric map matches much better at the
group's angles than at the control; a map without the symmetry matches about equally at both.

This picture leaves out the search: the axes are not known, so all directions are tried first, and the groups with
several axes (Dn, T, O, I) are built from the best axes found.

## The model

For a map $V$ (low-passed and centred on its density) inside a soft sphere, the correlation with its copy under a
rotation $R$ is

$$c(R) = \frac{\sum_{\mathbf{r}} \tilde V(\mathbf{r})\, \tilde V(R\, \mathbf{r})}{\sqrt{\sum \tilde V^2} \sqrt{\sum \tilde V_R^2}}$$

with $\tilde V$ the map minus its mean inside the sphere. About an axis $\mathbf{a}$, write $V$ in cylinder coordinates
$(\rho, \phi, z)$ and expand it in azimuthal orders $m$; with $w_m$ the power of order $m$ (summed over $\rho$ and $z$,
weighted by $\rho$), the correlation after a turn by $t$ is

$$C_{\mathbf{a}}(t) = \frac{\sum_m w_m \cos(m t)}{\sum_m w_m}$$

so one Fourier transform per axis gives every angle at once. An n-fold axis has power only at multiples of $n$, and
$C(2 \pi k / n) = 1$ for every $k$. The control of an axis of order $n$ is the turn by $\frac{5}{12} \cdot 2\pi / n$,
which is not a multiple of $2\pi / n$ nor of $2\pi / 2n$, $2\pi / 3n$, $2\pi / 4n$ or $2\pi / 6n$, so a true higher
symmetry about the same axis does not lift it. For each axis of a group, with $\bar c$ the mean correlation of its
rotations and $c_0$ its control,

$$\mathrm{margin} = \frac{\bar c - c_0}{1 - c_0}$$

is 1 for an exact symmetry and 0 when the rotations match no better than the control. The margin of a group is the
smallest over its axes, so a Cn map with a nearly symmetric perpendicular axis is not taken for Dn on the strength of
its n-fold. A group holds when its margin is at least 0.5 and the margin of each single rotation is at least 0.25.
A group that holds implies its subgroups, which are then listed as holding (*implied*) even when their own test
fails: a subgroup's control angle can be a rotation of the larger group (the 2-fold's control, 75°, is one of C24's).

A helix matches itself after a turn by $t$ combined with a shift $\Delta z$ along its axis, for any $t$. The helical
check compares, about the long axis of the density and the most cylindrical axes, the best correlation over shifts
with the unshifted one: when the median over $t$ of the former is at least 0.5 and above the latter by 0.2 or more,
the map is reported as helical and no point group is suggested. At low resolution a helix looks like a continuous
helical ribbon, which has 2-fold axes perpendicular to the helix axis; those may hold and are listed, but a helical
map gets no suggestion.

## A worked example

Sixteen EMDB maps at the default 8 Å, each as deposited and after three random turns with shifts of up to 4 voxels
(64 trials, all right; scripts/symhint_eval.py,
[record](https://github.com/dzyla/celeris/blob/main/records/data/symhint-eval-2026-11.json)). Every map with a point group had it ranked first and suggested in all four trials, with
margins of 0.89 to 1.00: β-galactosidase EMD-2984 (D2), the T20S proteasome EMD-5623 (D7), HCN1 EMD-8511 and TRPV1
EMD-5778 (C4), the glycine receptor EMD-6344 (C5), the INX-6 hemichannel EMD-9570 (C8), the INX-6 channel EMD-9571
(D8) and the adeno-associated virus 2 capsid EMD-8099 (I); their subgroups held too. Apoferritin refined without
symmetry from tomograms (EMD-43286, a C1 reconstruction of an O particle) was suggested O at margins 0.78 to 0.80.
Maps without symmetry got no suggestion: the *Plasmodium falciparum* 80S ribosome EMD-2660 (largest margin 0.17),
PRC2 EMD-7335 (0.39), a DNA polymerase complex EMD-4141 (0.24), and three pseudo-symmetric heteropentameric
receptors refined without symmetry, the α4β2 nicotinic receptor EMD-7535 (0.33, C2), the α1β3γ2 GABA-A receptor
EMD-4411 (0.18, C5) and the α1β1γ2 GABA-A receptor EMD-8922 (0.11). The tobacco mosaic virus helix EMD-2842 was
reported helical in all four trials (median screw correlation 0.57 to 0.71 against 0.16 to 0.18 without the shift;
the other maps differ by 0.04 at most), with no point group held (largest margin 0.28).

## The algorithm

1. Read the map (a box of 256 voxels or more is first averaged in blocks on the CPU), bin it to 64³ voxels by
   Fourier cropping, low-pass it with a Gaussian at `res_a`, and centre it on its density: the centroid of what lies
   more than 1.5 standard deviations above the mean inside a sphere of 0.45 times the box, repeated up to four times
   and moved at most 0.15 times the box.
2. Scan 2,000 axis directions over a hemisphere: sample the map on a cylinder grid about each, transform along the
   azimuth, and compute $S_n$, the mean of $C(2\pi k/n)$ over $k = 1 \dots n-1$, for $n = 2 \dots$ `n_max`.
3. For each n, refine the best axes in real space. Dn is built only for the n whose Cn holds and for the two Cn
   with the largest margins, held or not; for these, find the best 2-fold perpendicular to the n-fold. For T,
   O and I, find a second 3-, 4- or 5-fold axis at the group's angle to the best one and place the group's rotations
   on the two axes.
4. For every candidate group, correlate the map with its copy under each rotation and each axis's control, and
   compute the margins.
5. Rank: the groups that hold, the largest order first, then the rest by margin. The suggestion is the first.
6. Run the helical check and write the table, the figure and the summary.

## In the code

The correlation after a turn about each axis, from the azimuthal power:

{{code celeris.symhint.rotation_curve}}

The evidence for one group: each rotation's correlation, each axis's control, the margins.

{{code celeris.symhint.group_evidence}}

## Settings

| Setting | Default | What it changes |
|---|---|---|
| `res_a` | 8 | The resolution (Å) the map is compared at. Finer values separate subunits of small particles; coarser values ignore noise and anisotropy. The binned map (64³) limits it to 2 × box / 64 Å (its Nyquist resolution). |
| `n_max` | 20 | Cn is tried for n = 2 up to this value, Dn only for the n named in step 3; T, O and I are always tried, whatever its value. |
| `cls` | 0 | For a map input with classes: the class (1-based); 0 takes the class with most particles. |

## Reading the results

- **symmetry.png**: left, the margin of the best-ranked groups (filled bars hold; the dashed line is 0.5); right, the
  correlation of the map with its copy turned about the main axis of the suggested group, the group's angles dotted.
  A true n-fold gives peaks of nearly 1 at every multiple of 360°/n.
- **symmetry_candidates.csv**: every group tried, with its rank, margin, smallest rotation margin, mean correlation,
  mean control and the axes found (direction, correlation, control).
- Each group's evidence is labelled strong (it holds with a margin of 0.8 or more), moderate (it holds below 0.8),
  implied (a subgroup of a group that holds), weak (it does not hold, margin 0.25 or more) or none.
- The summary names the suggestion, the groups that hold, and whether the map was found helical.

## Pitfalls

- **A map made with symmetry.** A map refined or reconstructed with a group imposed has that group exactly; the
  suggestion then only repeats it. Judge a C1 map.
- **Pseudo-symmetry.** A complex of similar but different subunits can hold a group at a margin between 0.5 and 0.8
  ("moderate"); refining with it averages the differences away. Compare a refinement with and without it.
- **Low resolution.** At 20 Å or coarser, a ring of subunits looks round and every n about its axis scores alike; the
  margins of the wrong n and the right one come close. Use the finest `res_a` the map supports.
- **Off-centre maps.** The map is centred on its density before the comparison; a map whose density holds strong
  detergent or a membrane belt can be centred off the protein's axes. Mask such a map first.
